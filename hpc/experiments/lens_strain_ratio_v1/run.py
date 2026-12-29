"""CPU re-score of frozen low-temperature LENS endpoints with ordinary strain p.

Run on the PC:
  python -m hpc.experiments.lens_strain_ratio_v1.run --group historical --check
  python -m hpc.experiments.lens_strain_ratio_v1.run --group historical
  python -m hpc.experiments.lens_strain_ratio_v1.run --group new
"""
from __future__ import annotations

import argparse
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
import torch
from graph_utils import directional_side_indices_from_box

from hpc.experiments.lens_invariant_paper_v1 import run as paper
from hpc.experiments.lens_invariant_paper_v1 import score
from hpc.experiments.lens_invariant_v1 import model as I
from hpc.experiments.paper_jepa_lowt_v1.one import frozen_evaluator


PROJECT = I.J.ROOT
RESULTS = PROJECT / "notebooks/results"
OUT = RESULTS / "lens_strain_ratio_v1"
SOURCES = ("node_low", "stiffness_low")
SEEDS = (123, 456, 1024)
IDS = tuple(range(40, 120))
FOLDED_TOLERANCE = 2e-6
ZERO = 1e-12
RULE = (
    "Frozen AE and propagator outputs only; no checkpoint selection or fitting. "
    "Compare historical folded endpoint -dw*db/max(dw²,db²) with ordinary "
    "endpoint strain p=-(db/b0)/(dw/w0), using fixed initial side10 sets with "
    "ties, physical frame 0 and frame 199, original physical frame zero and "
    "each saved latent endpoint decoded by its frozen AE. Both source families "
    "and all IDs 40..119 are predeclared. Folded parity is checked against the "
    "archived per-network values with explicit CPU tolerance 2e-6. Audit all "
    "prediction discrepancies above that threshold without truncating the cohort. All values "
    "and failures are reported; no new scores alter frozen checkpoints."
)
NETWORK_COLUMNS = (
    "group arm n_per_family fit seed measure source index w0 b0 "
    "true_dw true_db predicted_dw predicted_db "
    "true_folded predicted_folded true_strain predicted_strain "
    "true_folded_valid predicted_folded_valid folded_valid "
    "true_strain_valid predicted_strain_valid strain_valid "
    "true_fold_branch predicted_fold_branch true_compressing predicted_compressing "
    "true_transverse_contracting predicted_transverse_contracting "
    "folded_error strain_error folded_sign_change strain_sign_change "
    "folded_truth_parity folded_prediction_parity archived_prediction parity_flag failure"
).split()
FIT_COLUMNS = (
    "group arm n_per_family fit seed measure estimator source status valid total "
    "r2 mae initial_cv1_abs_r folded_parity_max true_fold_branches "
    "predicted_fold_branches true_compressing predicted_compressing "
    "sign_changes source_path source_sha256 failure"
).split()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def checked(path: Path, expected: str) -> None:
    if sha(path) != expected:
        raise ValueError(f"Frozen hash mismatch: {path}")


def _spec(group: str) -> list[dict]:
    fits = []
    if group == "historical":
        for regime, n in (("one", 1), ("twenty", 20)):
            for seed in SEEDS:
                folder = RESULTS / "lens_invariant_paper_v1" / f"{regime}_s{seed}"
                fits.append(dict(group=group, arm="paired", n_per_family=n, seed=seed,
                                 fit=folder.name, folder=folder,
                                 ae=folder / "ae.pt", measures=("reconstruction", "rollout"),
                                 initial=folder / "paths.pt"))
        for n in (2, 3, 5, 10):
            for seed in SEEDS:
                folder = RESULTS / "lens_sample_curve_v1" / f"paired_n{n}_s{seed}"
                fits.append(dict(group=group, arm="paired", n_per_family=n, seed=seed,
                                 fit=folder.name, folder=folder,
                                 ae=folder / "ae.pt", measures=("reconstruction", "rollout"),
                                 initial=folder / "paths.pt"))
        for n in (1, 2, 3, 5, 10):
            for seed in SEEDS:
                folder = RESULTS / "lens_sample_curve_v1" / f"fixed_n{n}_s{seed}"
                ae = RESULTS / "lens_invariant_paper_v1" / f"twenty_s{seed}" / "ae.pt"
                initial = ae.parent / "paths.pt"
                fits.append(dict(group=group, arm="fixed", n_per_family=n, seed=seed,
                                 fit=folder.name, folder=folder, ae=ae,
                                 measures=("rollout",), initial=initial))
        if len(fits) != 33 or sum(len(f["measures"]) for f in fits) != 51:
            raise ValueError("Historical fit matrix changed")
    elif group == "new":
        for split in (*(f"p{i}" for i in range(1, 6)),
                      *(f"t{i}" for i in range(1, 4))):
            for seed in SEEDS:
                folder = RESULTS / "lens_repeat_v1/fits" / f"{split}_s{seed}"
                fits.append(dict(group=group, arm=split,
                                 n_per_family=1 if split[0] == "p" else 10,
                                 seed=seed, fit=folder.name, folder=folder,
                                 ae=folder / "ae.pt",
                                 measures=("reconstruction", "rollout"),
                                 initial=folder / "paths.pt"))
        if len(fits) != 24 or sum(len(f["measures"]) for f in fits) != 48:
            raise ValueError("New fit matrix changed")
    else:
        raise ValueError(group)
    return fits


def preflight(group: str) -> tuple[list[dict], dict]:
    fits = _spec(group)
    files = {}
    source_plan = RESULTS / "lens_invariant_paper_v1/plan.json"
    files[str(source_plan)] = sha(source_plan)
    sample_plan = RESULTS / "lens_sample_curve_v1/plan.json"
    files[str(sample_plan)] = sha(sample_plan)
    if group == "new":
        protocol = RESULTS / "lens_repeat_v1/protocol.json"
        lock = RESULTS / "lens_repeat_v1/lock.json"
        checked(protocol, read(lock)["sha256"])
        files[str(protocol)] = sha(protocol)
        files[str(lock)] = sha(lock)
    for fit in fits:
        folder = fit["folder"]
        frozen = read(folder / "frozen.json")
        recipe = read(folder / "recipe.json")
        if recipe["seed"] != fit["seed"]:
            raise ValueError(f"Seed differs: {folder}")
        if group == "new":
            if recipe["split"] != fit["fit"].split("_s")[0]:
                raise ValueError(f"New fit split differs: {folder}")
        elif fit["arm"] == "fixed":
            if Path(recipe["encoder"]).resolve() != fit["ae"].resolve():
                raise ValueError(f"Fixed AE source differs: {folder}")
        checked(fit["ae"], frozen["ae"])
        for name in ("frozen.json", "recipe.json", "paths.pt", "summary.json",
                     *(f"{measure}.json" for measure in fit["measures"])):
            path = folder / name
            files[str(path)] = sha(path)
        files[str(fit["ae"])] = sha(fit["ae"])
        files[str(fit["initial"])] = sha(fit["initial"])
        if (folder / "completed.json").exists():
            receipt = read(folder / "completed.json")
            for name in ("paths.pt", *(f"{m}.json" for m in fit["measures"])):
                checked(folder / name, receipt["hashes"][name])
            files[str(folder / "completed.json")] = sha(folder / "completed.json")
        for measure in fit["measures"]:
            archived = read(folder / f"{measure}.json")
            keys = {(r["source"], int(r["index"])) for r in archived["rows"]}
            expected = {(source, index) for source in SOURCES for index in IDS}
            if keys != expected or len(archived["rows"]) != 160:
                raise ValueError(f"Stored response cohort differs: {folder}/{measure}")
    code = {str(path): sha(path) for path in (
        Path(__file__).resolve(), Path(score.__file__).resolve(),
        Path(I.__file__).resolve(), Path(paper.__file__).resolve(),
        Path(frozen_evaluator()._PATH).resolve(),
        Path(sys.modules[directional_side_indices_from_box.__module__].__file__).resolve(),
    )}
    record = dict(rule=RULE, group=group, host=platform.node(),
                  python=sys.executable, python_version=sys.version,
                  torch=torch.__version__, numpy=np.__version__,
                  cpu_threads=2, code=code, inputs=files,
                  fit_count=len(fits), measure_count=sum(len(f["measures"]) for f in fits),
                  planned_network_rows=160 * sum(len(f["measures"]) for f in fits),
                  folded_tolerance=FOLDED_TOLERANCE, zero_threshold=ZERO,
                  fits=[dict(group=f["group"], arm=f["arm"],
                             n_per_family=f["n_per_family"], seed=f["seed"],
                             fit=f["fit"], folder=str(f["folder"]),
                             ae=str(f["ae"]), measures=f["measures"],
                             initial=str(f["initial"])) for f in fits])
    return fits, record


@torch.no_grad()
def physical_inputs() -> list[dict]:
    sims = paper.load("twenty", "evaluation")
    if len(sims) != 160:
        raise ValueError("Expected 160 original analysis networks")
    evaluator = frozen_evaluator()
    prepared = []
    for sim in sims:
        ref = sim[0]
        key = (str(ref.source_name), int(ref.source_sim_id))
        orig, _ = evaluator.pref(ref)
        sides = directional_side_indices_from_box(orig, quantile=.1)
        half = ref.reference_box_half_extent[:2].double().numpy()
        center = ref.reference_box_center[:2].double().numpy()
        x0 = sim[0].x[:, :2].float()
        scale = (x0.amax(0) - x0.amin(0)).clamp_min(1.e-6)
        actual0 = orig.x[:, :2].numpy()
        final = sim[199].x[:, :2].float().double().numpy() * half + center
        w0, b0, true_dw, true_db = changes(actual0, final, sides)
        if w0 <= ZERO or b0 <= ZERO:
            raise ValueError(f"Invalid initial side span: {key}")
        prepared.append(dict(key=key, sides=sides, half=half, center=center,
                             x0=x0, actual0=actual0, scale=scale,
                             true_dw=true_dw, true_db=true_db,
                             w0=w0, b0=b0,
                             r=I.A.reference_positions_for_model(ref, pos_dim=2, device="cpu"),
                             u=I.A.compact_reference_edge_features(ref, pos_dim=2, device="cpu"),
                             edges=ref.edge_index.long()))
    expected = [(source, index) for source in SOURCES for index in IDS]
    if [item["key"] for item in prepared] != expected:
        raise ValueError("Physical network order changed")
    return prepared


def changes(initial: np.ndarray, final: np.ndarray, sides: dict) -> tuple[float, ...]:
    def span(xy: np.ndarray, upper: str, lower: str, axis: int) -> float:
        return float(xy[sides[upper], axis].mean() - xy[sides[lower], axis].mean())
    w0, b0 = span(initial, "right", "left", 0), span(initial, "top", "bottom", 1)
    dw = span(final, "right", "left", 0) - w0
    db = span(final, "top", "bottom", 1) - b0
    return w0, b0, dw, db


def measures(dw: float, db: float, w0: float, b0: float) -> dict:
    finite = bool(np.isfinite([dw, db, w0, b0]).all())
    folded_valid = finite and max(abs(dw), abs(db)) > ZERO
    strain_valid = finite and abs(dw) > ZERO and w0 > ZERO and b0 > ZERO
    folded = -dw * db / max(dw * dw, db * db) if folded_valid else None
    strain = -(db / b0) / (dw / w0) if strain_valid else None
    return dict(folded=folded, strain=strain,
                folded_valid=folded_valid, strain_valid=strain_valid,
                fold_branch=bool(finite and abs(db) > abs(dw)),
                compressing=bool(finite and dw < 0),
                transverse_contracting=bool(finite and db < 0))


@torch.no_grad()
def _model(path: Path, seed: int):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["seed"] != seed or checkpoint["params"] != I.PARAMS:
        raise ValueError(f"AE checkpoint recipe mismatch: {path}")
    norm = checkpoint["stats"]
    model = I.build(norm)
    model.load_state_dict(checkpoint["ae_state_dict"], strict=True)
    return model.eval().requires_grad_(False), norm


@torch.no_grad()
def _decode(model, norm, physical: dict, z: torch.Tensor) -> np.ndarray:
    r = physical["r"]
    edge = (physical["u"] - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h = model.encode_reference_graph(r, edge, physical["edges"])
    dec = model.decoder_context(h, r)
    batch = torch.zeros(len(dec), dtype=torch.long)
    y = model.decode(z.reshape(1, 2).float(), dec, batch)
    y = y * norm["target_std"] + norm["target_mean"]
    scaled = physical["x0"] + y.reshape(len(dec), 2) * physical["scale"]
    return scaled.numpy() * physical["half"] + physical["center"]


def _metric(truth: list[float], prediction: list[float]) -> tuple[float | None, float | None]:
    if not truth:
        return None, None
    true = np.asarray(truth, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    spread = float(np.square(true - true.mean()).sum())
    return (float(1 - np.square(pred - true).sum() / spread) if spread > 0 else None,
            float(np.abs(pred - true).mean()))


def _pearson_abs(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or np.std(x) <= 0 or np.std(y) <= 0:
        return None
    return float(abs(np.corrcoef(x, y)[0, 1]))


def _row(fit: dict, measure: str, physical: dict, predicted: np.ndarray,
         stored: dict) -> dict:
    source, index = physical["key"]
    w0, b0, dw, db = physical["w0"], physical["b0"], physical["true_dw"], physical["true_db"]
    pred_w0, pred_b0, pdw, pdb = changes(physical["actual0"], predicted, physical["sides"])
    if pred_w0 != w0 or pred_b0 != b0:
        raise ValueError(f"Predicted original span mismatch: {source}/{index}")
    true = measures(dw, db, w0, b0)
    guess = measures(pdw, pdb, w0, b0)
    true_parity = abs(true["folded"] - stored["true_p"]) if true["folded_valid"] else None
    guess_parity = (abs(guess["folded"] - stored["predicted_p"])
                    if guess["folded_valid"] and stored["valid"] else None)
    if not stored["valid"] and guess["folded_valid"]:
        raise ValueError(f"Stored fold validity differs: {fit['fit']}/{measure}/{source}/{index}")
    if (true_parity is None or true_parity > FOLDED_TOLERANCE
            or (stored["valid"] and guess_parity is None)):
        raise ValueError(f"CPU folded parity failure: {fit['fit']}/{measure}/{source}/{index}: "
                         f"{true_parity}, {guess_parity}")
    prefix = dict(group=fit["group"], arm=fit["arm"], n_per_family=fit["n_per_family"],
                  fit=fit["fit"], seed=fit["seed"], measure=measure,
                  source=source, index=index, w0=w0, b0=b0,
                  true_dw=dw, true_db=db, predicted_dw=pdw, predicted_db=pdb)
    row = dict(prefix, true_folded=true["folded"], predicted_folded=guess["folded"],
               true_strain=true["strain"], predicted_strain=guess["strain"],
               true_folded_valid=true["folded_valid"],
               predicted_folded_valid=guess["folded_valid"],
               folded_valid=true["folded_valid"] and guess["folded_valid"],
               true_strain_valid=true["strain_valid"],
               predicted_strain_valid=guess["strain_valid"],
               strain_valid=true["strain_valid"] and guess["strain_valid"],
               true_fold_branch=true["fold_branch"],
               predicted_fold_branch=guess["fold_branch"],
               true_compressing=true["compressing"],
               predicted_compressing=guess["compressing"],
               true_transverse_contracting=true["transverse_contracting"],
               predicted_transverse_contracting=guess["transverse_contracting"],
               folded_error=(guess["folded"] - true["folded"]
                             if true["folded_valid"] and guess["folded_valid"] else None),
               strain_error=(guess["strain"] - true["strain"]
                             if true["strain_valid"] and guess["strain_valid"] else None),
               folded_sign_change=(bool(np.sign(true["folded"]) != np.sign(guess["folded"]))
                                   if true["folded_valid"] and guess["folded_valid"] else None),
               strain_sign_change=(bool(np.sign(true["strain"]) != np.sign(guess["strain"]))
                                   if true["strain_valid"] and guess["strain_valid"] else None),
               folded_truth_parity=true_parity, folded_prediction_parity=guess_parity,
               archived_prediction=stored["predicted_p"],
               parity_flag=guess_parity is not None and guess_parity > FOLDED_TOLERANCE,
               failure="" if true["strain_valid"] and guess["strain_valid"] else
               "abs(dw)<=1e-12 or nonfinite")
    return row


@torch.no_grad()
def score_fit(fit: dict, physical: list[dict]) -> tuple[list[dict], list[dict]]:
    folder = fit["folder"]
    model, norm = _model(fit["ae"], fit["seed"])
    paths = torch.load(folder / "paths.pt", map_location="cpu", weights_only=False)
    initial = torch.load(fit["initial"], map_location="cpu", weights_only=False)
    expected = [item["key"] for item in physical]
    if [tuple(key) for key in paths["identity"]] != expected:
        raise ValueError(f"Saved latent order differs: {folder}")
    if [tuple(key) for key in initial["identity"]] != expected:
        raise ValueError(f"Initial latent order differs: {fit['initial']}")
    z0 = initial["z"][:, 0, 0].numpy()
    if fit["arm"] != "fixed" and not torch.equal(paths["z"][:, 0, 0], initial["z"][:, 0, 0]):
        raise ValueError(f"Initial latent values differ: {folder}")
    records = []
    for measure in fit["measures"]:
        stored_path = folder / f"{measure}.json"
        stored = {(r["source"], int(r["index"])): r
                  for r in read(stored_path)["rows"]}
        latent = paths["z"] if measure == "reconstruction" else paths["rollout"]
        if tuple(latent.shape) != (160, 200, 2):
            raise ValueError(f"Saved latent shape differs: {folder}/{measure}")
        for index, item in enumerate(physical):
            predicted = _decode(model, norm, item, latent[index, 199])
            records.append(_row(fit, measure, item, predicted, stored[item["key"]]))
    fit_rows = []
    for measure in fit["measures"]:
        stored_path = folder / f"{measure}.json"
        for source in SOURCES:
            group = [r for r in records if r["measure"] == measure and r["source"] == source]
            positions = [i for i, item in enumerate(physical) if item["key"][0] == source]
            for estimator in ("folded", "strain"):
                valid = [r for r in group if r[f"{estimator}_valid"]]
                true = [r[f"true_{estimator}"] for r in valid]
                predicted = [r[f"predicted_{estimator}"] for r in valid]
                r2, mae = _metric(true, predicted)
                all_truth = [r[f"true_{estimator}"] for r in group
                             if r[f"true_{estimator}_valid"]]
                all_z = [z0[pos] for pos, r in zip(positions, group)
                         if r[f"true_{estimator}_valid"]]
                fit_rows.append(dict(
                    group=fit["group"], arm=fit["arm"], n_per_family=fit["n_per_family"],
                    fit=fit["fit"], seed=fit["seed"], measure=measure,
                    estimator=estimator, source=source, status="scored",
                    valid=len(valid), total=len(group), r2=r2, mae=mae,
                    initial_cv1_abs_r=_pearson_abs(all_z, all_truth),
                    folded_parity_max=max(max(r["folded_truth_parity"] or 0,
                                              r["folded_prediction_parity"] or 0)
                                          for r in group),
                    true_fold_branches=sum(r["true_fold_branch"] for r in group),
                    predicted_fold_branches=sum(r["predicted_fold_branch"] for r in group),
                    true_compressing=sum(r["true_compressing"] for r in group),
                    predicted_compressing=sum(r["predicted_compressing"] for r in group),
                    sign_changes=sum(r[f"{estimator}_sign_change"] is True for r in group),
                    source_path=str(stored_path), source_sha256=sha(stored_path),
                    failure=""))
    return records, fit_rows


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(fits: list[dict], fit_rows: list[dict]) -> dict:
    result = {}
    arms = sorted({(f["arm"], f["n_per_family"]) for f in fits})
    for arm, n in arms:
        for measure in ("reconstruction", "rollout"):
            if not any(measure in f["measures"] for f in fits
                       if f["arm"] == arm and f["n_per_family"] == n):
                continue
            for estimator in ("folded", "strain"):
                for source in SOURCES:
                    rows = [r for r in fit_rows if
                            (r["arm"], r["n_per_family"], r["measure"],
                             r["estimator"], r["source"]) ==
                            (arm, n, measure, estimator, source)]
                    if len(rows) != 3:
                        raise ValueError(f"Missing seed in aggregate: {arm}/{n}/{measure}/{source}")
                    entry = dict(fits=3, valid=sum(r["valid"] for r in rows),
                                 total=sum(r["total"] for r in rows),
                                 seeds=[r["seed"] for r in rows],
                                 failures=[r["fit"] for r in rows if r["valid"] != r["total"]])
                    for metric in ("r2", "mae", "initial_cv1_abs_r"):
                        values = [r[metric] for r in rows if r[metric] is not None]
                        entry[metric + "_mean"] = statistics.mean(values) if values else None
                        entry[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
                    result[f"{arm}_n{n}_{measure}_{estimator}_{source}"] = entry
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=("historical", "new"))
    parser.add_argument("--check", action="store_true", help="Read-only input preflight")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    fits, plan = preflight(args.group)
    print(f"{args.group}: {len(fits)} fits, {plan['measure_count']} measure streams, "
          f"{plan['planned_network_rows']} network rows", flush=True)
    if args.check:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / args.group
    if args.group == "new":
        folder = folder / "audit"
    folder.mkdir(parents=True, exist_ok=False)
    plan["started"] = time.time()
    plan["pid"] = os.getpid()
    (folder / "run_frozen.py").write_bytes(Path(__file__).read_bytes())
    write_json(folder / "plan.json", plan)
    plan_sha = sha(folder / "plan.json")
    write_json(folder / "lock.json", dict(sha256=plan_sha, time=time.time()))
    physical = physical_inputs()
    network_rows, fit_rows = [], []
    for number, fit in enumerate(fits, start=1):
        started = time.time()
        one_network, one_fit = score_fit(fit, physical)
        network_rows.extend(one_network)
        fit_rows.extend(one_fit)
        print(time.ctime(), args.group, number, "/", len(fits), fit["fit"],
              f"{time.time() - started:.1f}s", flush=True)
    if (len(network_rows) != plan["planned_network_rows"]
            or len(fit_rows) != 4 * plan["measure_count"]):
        raise ValueError("Incomplete scoring matrix")
    write_csv(folder / "per_network.csv", NETWORK_COLUMNS, network_rows)
    write_csv(folder / "per_fit.csv", FIT_COLUMNS, fit_rows)
    aggregates = aggregate(fits, fit_rows)
    write_json(folder / "aggregate.json", aggregates)
    unscored = [dict(fit=f["fit"], measure="reconstruction",
                     reason="fixed arm reuses the twenty AE and freezes rollout only")
                for f in fits if f["arm"] == "fixed"]
    summary = dict(group=args.group, fits=len(fits),
                   measure_streams=plan["measure_count"],
                   network_rows=len(network_rows),
                   valid_folded=sum(r["folded_valid"] for r in network_rows),
                   valid_strain=sum(r["strain_valid"] for r in network_rows),
                   maximum_folded_parity=max(r["folded_parity_max"] for r in fit_rows),
                   parity_flags=sum(r["parity_flag"] for r in network_rows),
                   changed_prediction_signs=sum(
                       r["folded_valid"] and
                       bool(np.sign(r["archived_prediction"]) != np.sign(r["predicted_folded"]))
                       for r in network_rows),
                   truth_fold_branches=sum(r["true_fold_branch"] for r in network_rows),
                   predicted_fold_branches=sum(r["predicted_fold_branch"] for r in network_rows),
                   unscored=unscored,
                   failures=[dict(fit=r["fit"], measure=r["measure"],
                                  source=r["source"], index=r["index"], reason=r["failure"])
                             for r in network_rows if r["failure"]])
    write_json(folder / "summary.json", summary)
    write_json(folder / "completed.json", dict(
        plan=plan_sha, host=platform.node(), python=sys.executable,
        time=time.time(), files={name: sha(folder / name) for name in
                                  ("per_network.csv", "per_fit.csv",
                                   "aggregate.json", "summary.json")}))


if __name__ == "__main__":
    main()
