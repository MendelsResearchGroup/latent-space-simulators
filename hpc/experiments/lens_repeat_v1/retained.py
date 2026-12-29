"""Audit and summarize retained mixed prediction and direct geometry records."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "notebooks/results/lens_repeat_v1"
OUT = STUDY / "retained"
FAMILIES = ("node_mixed", "stiffness_mixed")
LAWS = ("uniform", "inverse_length")
MODELS = ("AE", "LENS", "GNN")
SEEDS = (123, 456, 1024, 786, 2048)
RANDOM = (123, 456, 1024)
N_BOOT = 10000
BOOT_SEED = 20261230


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean_sd(values):
    require(len(values) > 1, "Need at least two retained fits")
    return dict(mean=statistics.mean(values), sd=statistics.stdev(values))


def interval(values):
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def mixed(path: Path, strains_path: Path):
    rows = list(csv.DictReader(path.open(newline="")))
    selected = [r for r in rows if r["regime"] == "mixed" and
                r["source"] in FAMILIES and r["model"] in MODELS and
                r["horizon"] == "199" and r["estimator"] == "side10"]
    keys = [(r["source"], int(r["index"]), int(r["seed"]), r["model"]) for r in selected]
    expected = [(f, i, seed, model) for f in FAMILIES for i in range(100, 200)
                for seed in SEEDS for model in MODELS]
    require(len(keys) == len(set(keys)) == len(expected) and set(keys) == set(expected),
            "Mixed network table has missing or duplicate source/ID/seed/model rows")
    with np.load(strains_path, allow_pickle=False) as strains:
        require(set(strains.files) == {f"{f}_{i}" for f in FAMILIES
                                       for i in range(100, 200)},
                "Thermal mean strain archive lacks an original network")
        require(all(strains[k].shape == (200, 2) and np.isfinite(strains[k]).all()
                    for k in strains.files), "Invalid three-run mean strain path")
    out = []
    for r in selected:
        truth = float(r["reference"])
        pred = float(r["predicted"]) if r["predicted"] else math.nan
        valid = r["valid"] == "True" and math.isfinite(truth) and math.isfinite(pred)
        out.append(dict(source=r["source"], index=int(r["index"]), seed=int(r["seed"]),
                        model=r["model"], reference=truth,
                        predicted=pred if math.isfinite(pred) else None,
                        valid=valid, absolute_error=abs(truth-pred) if valid else None))
    lookup = {(r["source"], r["index"], r["seed"], r["model"]): r for r in out}
    summary = {}
    rng = np.random.default_rng(BOOT_SEED)
    for family in FAMILIES:
        per_seed = []
        for seed in SEEDS:
            model_scores = {}
            for model in MODELS:
                group = [lookup[(family, i, seed, model)] for i in range(100, 200)]
                valid = [r for r in group if r["valid"]]
                y = np.array([r["reference"] for r in valid])
                p = np.array([r["predicted"] for r in valid])
                r2 = 1-float(np.square(y-p).sum()/np.square(y-y.mean()).sum()) if len(valid)>1 else None
                model_scores[model] = dict(r2=r2, mae=float(np.mean(np.abs(y-p))) if len(valid) else None,
                                           valid=len(valid), total=100)
            per_seed.append(dict(seed=seed, models=model_scores))
        aggregates = {}
        for model in MODELS:
            records = [r["models"][model] for r in per_seed]
            aggregates[model] = dict(r2=mean_sd([r["r2"] for r in records]),
                                     mae=mean_sd([r["mae"] for r in records]),
                                     valid=sum(r["valid"] for r in records), total=500)
        # Resample whole original networks. Each draw retains all five seeds.
        paired = []
        for i in range(100, 200):
            differences = []
            for seed in SEEDS:
                lens = lookup[(family, i, seed, "LENS")]
                gnn = lookup[(family, i, seed, "GNN")]
                if lens["valid"] and gnn["valid"]:
                    differences.append(lens["absolute_error"]-gnn["absolute_error"])
            paired.append(dict(index=i, mean_difference=statistics.mean(differences) if differences else None,
                               valid=len(differences), total=5))
        complete = [r["mean_difference"] for r in paired if r["valid"] == 5]
        require(len(complete) == 100, "Mixed paired comparison requires all five seeds per network")
        draws = rng.choice(np.array(complete), size=(N_BOOT, 100), replace=True).mean(axis=1)
        summary[family] = dict(seeds=per_seed, aggregate=aggregates,
                               lens_minus_gnn_mae=dict(mean=float(np.mean(complete)),
                                                       ci95=interval(draws), valid=500, total=500,
                                                       networks_valid=100, networks_total=100))
    return out, summary


def geometry(fresh_path: Path, mechanics_path: Path):
    fresh = read(fresh_path)["rows"]
    mechanical = [r for r in read(mechanics_path) if r["source"] in LAWS and
                  r["arm"] in ("original", "gap", "random")]
    require(len(fresh) == 40 and len(mechanical) == 200,
            "Expected 20 packings, two laws, and five mechanical records per packing")
    m = {(r["source"], int(r["index"]), r["arm"], int(r["seed"])): r
         for r in mechanical}
    require(len(m) == 200, "Duplicate mechanical geometry identity")
    keys = {(r["family"], int(r["id"])) for r in fresh}
    require(keys == {(law, i) for law in LAWS for i in range(300, 320)},
            "Geometry packings or laws are missing")
    rows = []
    for r in fresh:
        law, index = r["family"], int(r["id"])
        require(r["baseline_valid"] and r["valid"], f"Invalid packing {law}/{index}")
        arms = {"original": ("original", 0, r["original"]),
                "directed": ("gap", 0, r["arms"]["gap"]["edited"]),
                **{f"random{seed}": ("random", seed, r["arms"][f"random{seed}"]["edited"])
                   for seed in RANDOM}}
        result = dict(law=law, index=index, original_p=float(r["original"]),
                      topology_sha256=r["topology"], arms={})
        for name, (mechanical_arm, seed, value) in arms.items():
            record = m[(law, index, mechanical_arm, seed)]
            fresh_arm = "gap" if name == "directed" else name
            require(record["valid"] == r["arms"][fresh_arm]["valid"] if name != "original"
                    else record["valid"] == r["baseline_valid"],
                    f"Validity disagrees for {law}/{index}/{name}")
            require(math.isclose(float(record["p"]), float(value), rel_tol=0, abs_tol=1e-12),
                    f"Direct and mechanics p differ for {law}/{index}/{name}")
            result["arms"][name] = dict(p=float(value), valid=bool(record["valid"]),
                                        converted=bool(r["original"] > 0 and value < 0),
                                        response_sha256=record.get("response"),
                                        seal_sha256=record.get("seal"))
        random_values = [result["arms"][f"random{seed}"]["p"] for seed in RANDOM]
        result["random_mean_p"] = statistics.mean(random_values)
        result["random_minus_directed_p"] = result["random_mean_p"]-result["arms"]["directed"]["p"]
        rows.append(result)
    rows.sort(key=lambda r: (r["law"], r["index"]))
    rng = np.random.default_rng(BOOT_SEED)
    ids = list(range(300, 320))
    by_key = {(r["law"], r["index"]): r for r in rows}
    sampled = rng.integers(0, 20, size=(N_BOOT, 20))
    summary = {}
    for law in LAWS:
        group = [by_key[(law, i)] for i in ids]
        gain = np.array([r["random_minus_directed_p"] for r in group])
        summary[law] = dict(original_p=float(np.mean([r["original_p"] for r in group])),
                            directed_p=float(np.mean([r["arms"]["directed"]["p"] for r in group])),
                            random_p=float(np.mean([r["random_mean_p"] for r in group])),
                            conversions=dict(directed=sum(r["arms"]["directed"]["converted"] for r in group),
                                             random=sum(r["arms"][f"random{seed}"]["converted"]
                                                        for r in group for seed in RANDOM)),
                            valid=dict(original=20, directed=20, random=60, total_original=20,
                                       total_directed=20, total_random=60),
                            random_minus_directed_p=dict(mean=float(gain.mean()),
                                                          ci95=interval(gain[sampled].mean(axis=1))))
    both = np.array([statistics.mean(by_key[(law, i)]["random_minus_directed_p"]
                                    for law in LAWS) for i in ids])
    summary["paired_laws"] = dict(random_minus_directed_p=dict(mean=float(both.mean()),
                             ci95=interval(both[sampled].mean(axis=1))), packings=20, laws=2)
    return rows, summary


def main():
    require(not OUT.exists(), f"Refusing to overwrite retained results: {OUT}")
    protocol_path, lock_path = STUDY / "protocol.json", STUDY / "lock.json"
    protocol, lock = read(protocol_path), read(lock_path)
    require(lock["sha256"] == sha(protocol_path), "Protocol lock mismatch")
    inputs = {ROOT / name: digest for name, digest in protocol["inputs"].items()}
    source = ROOT / "notebooks/results/lens_sergey_ost_v1/tables/network_metrics.csv"
    strains = ROOT / "notebooks/results/lens_thermal_mean_v1/mean_strains.npz"
    thermal_protocol = ROOT / "notebooks/results/lens_thermal_mean_v1/protocol.json"
    fresh = ROOT / "notebooks/results/lens_gap_fresh_v1/summary.json"
    mechanics = ROOT / "notebooks/results/lens_gap_mechanics_v1/mechanics/results.json"
    table_receipt = ROOT / "notebooks/results/lens_sergey_ost_v1/tables/completed.json"
    mechanics_receipt = ROOT / "notebooks/results/lens_gap_mechanics_v1/mechanics/completed.json"
    for path, digest in inputs.items():
        require(sha(path) == digest, f"Locked input changed: {path}")
    require(read(table_receipt)["hashes"][source.name] == sha(source),
            "Mixed network table differs from its completion seal")
    require(read(mechanics_receipt)["hashes"][mechanics.name] == sha(mechanics),
            "Mechanical records differ from their completion seal")
    require(read(thermal_protocol)["bases"] == [904298, 104730, 224738],
            "Expected three original thermal realizations")
    mixed_rows, mixed_summary = mixed(source, strains)
    geometry_rows, geometry_summary = geometry(fresh, mechanics)
    evidence = [protocol_path, lock_path, source, strains, thermal_protocol, fresh,
                mechanics, table_receipt, mechanics_receipt, *inputs]
    provenance = dict(host=platform.node(), python=sys.executable, pid=os.getpid(),
                      time=time.time(), code={str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
                      inputs={str(p.relative_to(ROOT)): sha(p) for p in evidence},
                      mixed=dict(families=FAMILIES, ids=list(range(100, 200)), seeds=SEEDS,
                                 thermal_repeat_bases=[904298, 104730, 224738],
                                 horizon=199, estimator="side10", models=MODELS),
                      geometry=dict(laws=LAWS, ids=list(range(300, 320)),
                                    random_seeds=RANDOM),
                      bootstrap=dict(seed=BOOT_SEED, draws=N_BOOT,
                                     unit="original network or shared parent packing"))
    OUT.mkdir(parents=True)
    for name, value in (("mixed_rows.json", mixed_rows), ("geometry_rows.json", geometry_rows),
                        ("summary.json", dict(mixed=mixed_summary, geometry=geometry_summary)),
                        ("provenance.json", provenance)):
        (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(f"retained summary: {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
