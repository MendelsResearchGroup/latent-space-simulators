"""Summarize sealed evaluation responses; never train or select on these data."""
from __future__ import annotations

import csv
import datetime
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from hpc.experiments.lens_repeat_v1.plan import ROOT, OUT, RESULTS, FAMILIES, SEEDS, read, sha, write

GROUPS = {"historical_one": ["p0"], "new_one": [f"p{i}" for i in range(1, 6)],
          "historical_ten": ["t0"], "new_ten": [f"t{i}" for i in range(1, 4)]}
MEASURES = ("reconstruction", "rollout")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def check(path, digest):
    require(sha(path) == digest, f"SHA-256 mismatch: {path}")


def path_for(draw, seed):
    if draw == "p0":
        return RESULTS / "lens_invariant_paper_v1" / f"one_s{seed}"
    if draw == "t0":
        return RESULTS / "lens_sample_curve_v1" / f"paired_n10_s{seed}"
    return OUT / "fits" / f"{draw}_s{seed}"


def validation_audit(path):
    selection = read(path / "selected.json")
    for key, name in [("history", "history.json"), ("ae_sha256", "ae.pt"), ("recipe_sha256", "recipe.json")]:
        check(path / name, selection[key])
    history = read(path / "history.json")
    best, best_value = -1, math.inf
    for epoch, row in enumerate(history):
        value = sum(row["validation"][s] for s in FAMILIES) / 2
        if best_value - value > 1e-8:
            best, best_value = epoch, value
        require(epoch == row["epoch"] and best == row["selected"], f"AE selection: {path}")
    require(selection["selected_epoch"] == best and (epoch == 60 or epoch - best == 12),
            f"AE stopping rule: {path}")
    prop = read(path / "prop_history.json")
    selected, high = -1, -math.inf
    for step, row in enumerate(prop["evaluations"]):
        data = [row["sources"][s] for s in FAMILIES]
        require(row["epoch"] == 2 * step and all(
            x["total"] == 20 and "one_step_standardized_mse" in x and
            "rollout_state_standardized_mse" in x for x in data), f"Validation record: {path}")
        eligible = all(x["valid"] == 20 and x["rollout_p_r2"] is not None for x in data)
        require(eligible == row["eligible"], f"Propagator eligibility: {path}")
        improved = False
        if eligible:
            value = sum(x["rollout_p_r2"] for x in data) / 2
            improved = value > high + 1e-4
            if improved:
                high, selected = value, 2 * step
        require(improved == row["selected"], f"Propagator selection: {path}")
    require(prop["best_epoch"] == selected and (2 * step == 200 or 2 * step - selected == 20),
            f"Propagator stopping rule: {path}")
    return best, selected


def checked_fit(draw, seed, protocol, protocol_sha):
    path = path_for(draw, seed)
    recipe, frozen = read(path/"recipe.json"), read(path/"frozen.json")
    require(recipe["seed"] == seed and frozen["response_informed"], f"Seed or selection: {path}")
    for name in ["ae", "prop"]:
        check(path / f"{name}.pt", frozen[name])
    if "recipe" in frozen:
        check(path/"recipe.json", frozen["recipe"])
    training = protocol["splits"][draw] if draw != "t0" else {k:list(range(10)) for k in FAMILIES}
    require(recipe["train"] == [[s, i] for s in FAMILIES for i in training[s]], f"Training: {path}")
    require(recipe["validation"] == [[s, i] for s in FAMILIES for i in protocol["validation"]],
            f"Validation: {path}")
    if draw not in ("p0", "t0"):
        require(recipe["protocol_sha256"] == protocol_sha, f"Root lock: {path}")
        record = read(path/"completed.json")
        require("fit" not in record and record["summary"] == read(path/"summary.json"), f"Receipt: {path}")
        for filename, digest in record["hashes"].items():
            check(path/filename, digest)
        for filename, digest in recipe["code"].items():
            saved = Path(filename).name
            if saved == "train.py" and path.name != "p1_s123":
                saved = "train_receipt_tag.py"
            check(OUT / "frozen_code" / saved, digest)
        if draw.startswith("p"):
            check(path/"initial.pt", frozen["initial"])
        require(frozen["validated"] < record["time"], f"Freeze time: {path}")
    return path, validation_audit(path)


def r2(y, pred):
    return float(1 - np.sum((pred-y)**2) / np.sum((y-y.mean())**2))


def stats(records):
    scores = np.asarray([r["r2"] for r in records])
    return {"mean": float(scores.mean()), "sd": float(scores.std(ddof=1)),
            "fits": len(records), "valid": sum(r["valid"] for r in records),
            "total": sum(r["total"] for r in records),
            "mean_abs_initial_r": float(np.mean([r["abs_r_z1"] for r in records])),
            "mean_mae": float(np.mean([r["mae"] for r in records]))}


def csv_write(path, rows):
    with path.open("x") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    dest = OUT / "prediction_summary"
    if dest.exists():
        raise FileExistsError(dest)
    protocol = read(OUT / "protocol.json")
    lock = read(OUT / "lock.json")["sha256"]
    check(OUT / "protocol.json", lock)
    stored = OUT / "frozen_code"
    for name, digest in read(stored/"sources.json")["files"].items():
        check(stored/name, digest)
    entries, eval_rows, metadata, signals, truth = [], [], {}, {}, {}
    for group, draws in GROUPS.items():
        for draw in draws:
            for seed in SEEDS:
                path, (ae_epoch, prop_epoch) = checked_fit(draw, seed, protocol, lock)
                fit = f"{draw}_s{seed}"
                result = read(path/"summary.json")
                metadata[fit] = dict(location=str(path.relative_to(ROOT)), hashes={
                    name:sha(path/name) for name in ("recipe.json","selected.json","prop_history.json",
                              "frozen.json","reconstruction.json","rollout.json","summary.json")})
                measured = {m:read(path/(m+".json"))["rows"] for m in MEASURES}
                for family in FAMILIES:
                    for m in MEASURES:
                        subset = sorted((row for row in measured[m] if row["source"] == family),
                                         key=lambda row:row["index"])
                        require([r["index"] for r in subset] == protocol["evaluation"],
                                f"Evaluation identity: {path} {family} {m}")
                        y = np.asarray([row["true_p"] for row in subset])
                        pred = np.asarray([row["predicted_p"] for row in subset],dtype=float)
                        valid = np.asarray([row["valid"] for row in subset])
                        require(np.array_equal(y, truth.setdefault(family,y)), f"Targets changed: {path}")
                        require(np.isfinite(y).all() and np.isfinite(pred[valid]).all(), f"Nonfinite: {path}")
                        score = r2(y[valid],pred[valid])
                        metrics = result[m][family]
                        require(metrics["total"] == len(y) and metrics["valid"] == valid.sum()
                                and abs(score - metrics["r2"]) < 1e-6, f"Response check: {path}/{m}")
                        entry = dict(group=group, draw=draw, seed=seed, family=family, measure=m,
                           last_frame=199, ae_epoch=ae_epoch, prop_epoch=prop_epoch,
                           valid=int(valid.sum()), total=len(y), r2=metrics["r2"], mae=metrics["mae"],
                           abs_r_z1=abs(result["initial"][family]["r"][0]),
                           negative=int((pred[valid]<0).sum()))
                        entries.append(entry)
                        for row in subset:
                            eval_rows.append(dict(draw=draw,seed=seed,measure=m,
                                **{k:row[k] for k in ("source","index","valid","true_p","predicted_p")}))
                        signals[(fit, family, m)] = np.where(valid, pred, np.nan)
    summary = {"protocol":lock, "start":0,"last_frame":199, "groups":{}}
    for family in FAMILIES:
        y = truth[family]
        rng = np.random.default_rng(protocol["uncertainty"]["seed"])
        ix = rng.integers(0,len(y),size=(protocol["uncertainty"]["draws"],len(y)))
        for group, draws in GROUPS.items():
            group_stats = summary["groups"].setdefault(group, {}).setdefault(family, {})
            for m in MEASURES:
                records = [r for r in entries if (r["family"],r["group"],r["measure"])==(family,group,m)]
                aggregate = stats(records)
                per_draw = {d:stats([r for r in records if r["draw"] == d]) for d in draws}
                aggregate["per_draw"]=per_draw
                if len(draws)>1:
                    aggregate["sd_draw_means"]=float(np.std([r["mean"] for r in per_draw.values()],ddof=1))
                aggregate["pooled_within_draw_sd"]=math.sqrt(np.mean([r["sd"]**2 for r in per_draw.values()]))
                # Same whole-network bootstrap draws for every model. Each fit's R2 is
                # recomputed before averaging. No pooling of individual prediction rows.
                replicate = np.zeros(len(ix))
                for d in draws:
                    for seed in SEEDS:
                        v = signals[(f"{d}_s{seed}",family,m)]
                        mask = np.isfinite(v[ix])
                        avg = np.sum(y[ix]*mask,axis=1)/mask.sum(axis=1)
                        err = np.where(mask, y[ix]-v[ix], 0)
                        denom = np.sum((y[ix]-avg[:,None])**2 * mask,axis=1)
                        replicate += (1-np.sum(err**2,axis=1)/denom)/(len(draws)*len(SEEDS))
                aggregate["network_bootstrap_95"]=np.quantile(replicate,[.025,.975]).tolist()
                group_stats[m]=aggregate
                print(group,family,m,round(aggregate["mean"],4),round(aggregate["sd"],4),
                      aggregate["valid"],aggregate["total"],flush=True)
    dest.mkdir()
    csv_write(dest/"fits.csv",entries)
    csv_write(dest/"responses.csv",eval_rows)
    write(dest/"summary.json",summary)
    write(dest/"provenance.json", dict(inputs=metadata,python=sys.executable,host=platform.node(),
          numpy=np.__version__,code=sha(Path(__file__)),protocol=lock,
          created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          outputs={p.name:sha(p) for p in dest.iterdir()}))


if __name__ == "__main__":
    main()
