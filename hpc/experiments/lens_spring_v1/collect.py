"""Collect sealed 20/40-step all-spring stiffness edits."""

from __future__ import annotations

import csv
import json
import math
import platform
import statistics
import sys
from collections import Counter
from pathlib import Path

from hpc.experiments.lens_dense_v1 import collect as parent


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/lens_spring_v1"
SOURCES = parent.SOURCES
ESTIMATORS = parent.ESTIMATORS
STEPS = (20, 40)
ARMS = tuple(f"k100_iter{n}" for n in STEPS)
require = parent.require
read = parent.read
sha = parent.sha
identity = parent.identity


def _stiffness(values, label):
    require(isinstance(values, list) and values
            and all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
                    for x in values), f"Invalid spring stiffnesses: {label}")
    return values


def collect_rows(baselines):
    digest = sha(OUT / "freeze.json")
    freeze = read(OUT / "freeze.json")
    verification = read(OUT / "verification.json")
    require(read(OUT / "seal.json")["sha256"] == digest
            and verification["freeze"] == digest, "Spring seal/verification mismatch")
    names = {name for name, arm in baselines if arm == "f100"}
    require(len(names) == 80 and set(freeze["networks"]) == names,
            "Spring network matrix mismatch")
    original_k = {name: _stiffness(freeze["networks"][name]["k"], name)
                  for name in names}
    designs = {}
    for design in freeze["designs"]:
        name = design["name"]
        identity(name)
        steps = design["steps"]
        arm = f"k100_iter{steps}"
        label = f"{name}_{arm}"
        require(name in names and steps in STEPS and design["arm"] == arm
                and design["label"] == label and label not in designs
                and design["status"] in {"frozen", "geometry_failed"},
                f"Unexpected spring design: {label}")
        k = _stiffness(design["k"], label)
        require(len(k) == len(original_k[name]) and design["eligible"] == len(k)
                and type(design["zero_count"]) is int
                and design["zero_count"] == sum(x == 0 for x in k)
                and all(math.isfinite(float(design[key]))
                        for key in ("score_initial", "score_final")),
                f"Spring design fields mismatch: {label}")
        completed = design["completed_steps"]
        require(type(completed) is int and 0 <= completed <= steps
                and (completed == steps) == (design["status"] == "frozen"),
                f"Invalid completed step: {label}")
        designs[label] = design
    expected = {f"{name}_{arm}" for name in names for arm in ARMS}
    require(len(designs) == 160 and set(designs) == expected,
            "Incomplete spring design matrix")
    results = {row["label"]: row for row in verification["rows"]}
    frozen = {label for label, design in designs.items() if design["status"] == "frozen"}
    require(len(results) == len(verification["rows"]) and set(results) == frozen
            and verification["total"] == len(frozen)
            and verification["valid"] == sum(row["valid"] is True for row in results.values())
            and verification["counts"] == dict(Counter(d["status"] for d in designs.values())),
            "Spring verification matrix/count mismatch")
    rows = []
    for name in sorted(names):
        source, index = identity(name)
        base = baselines[name, "f100"]
        for steps in STEPS:
            arm = f"k100_iter{steps}"
            label = f"{name}_{arm}"
            design = designs[label]
            result = results.get(label)
            valid = result is not None and result["valid"] is True
            trajectory_hash = None
            if result is not None:
                require(result["freeze"] == digest and result["label"] == label,
                        f"Result identity mismatch: {label}")
                if "source" in result or "index" in result:
                    require(result.get("source") == source and result.get("index") == index,
                            f"Result source mismatch: {label}")
                require(result["network_sha256"] == design["graph"]
                        and result["script_sha256"] == design["script"],
                        f"Frozen input hashes mismatch: {label}")
                folder = OUT / "physics" / label
                require(sha(folder / "network.lmp") == design["graph"]
                        and sha(folder / "in.compression") == design["script"],
                        f"Frozen inputs changed: {label}")
                trajectory = folder / "trajectory.lammpstrj"
                if trajectory.exists():
                    trajectory_hash = sha(trajectory)
                    if result.get("trajectory_sha256"):
                        require(trajectory_hash == result["trajectory_sha256"],
                                f"Trajectory hash mismatch: {label}")
                    else:
                        require(not valid, f"Valid trajectory lacks hash: {label}")
                else:
                    require(not valid and not result.get("trajectory_sha256"),
                            f"Missing valid trajectory: {label}")
            if valid:
                require(result["status"] == "completed" and result["geometry_valid"] is True
                        and result["geometry_frames_checked"] == 51
                        and result["frames_valid"] == result["frames_total"] == 51,
                        f"Invalid physical frames: {label}")
            elif result is not None:
                require(result["status"] != "completed" or not result.get("geometry_valid"),
                        f"Unexplained invalid result: {label}")
            row = dict(source=source, index=index, name=name, arm=arm, steps=steps,
                       label=label, status="completed" if valid else
                       "geometry_failed" if result is None else "physical_failed",
                       valid=valid, design_status=design["status"],
                       error="" if valid else design.get("failure", "geometry_failed")
                       if result is None else result.get("error", result.get("status", "physical_failed")),
                       completed_steps=design["completed_steps"], eligible=design["eligible"],
                       zero_count=design["zero_count"],
                       score_initial=design["score_initial"], score_final=design["score_final"],
                       graph_sha256=design.get("graph"), script_sha256=design.get("script"),
                       trajectory_sha256=trajectory_hash)
            for estimator in ESTIMATORS:
                original = base[f"{estimator}_original"]
                row.update({f"{estimator}_original": original,
                            f"{estimator}_edited": None,
                            f"{estimator}_delta": None,
                            f"{estimator}_crossing": False})
                if valid:
                    require(result[f"{estimator}_fit_valid_frames"]
                            == result[f"{estimator}_fit_total_frames"] == 41,
                            f"Invalid fit: {label}/{estimator}")
                    edited = float(result[f"p_{estimator}_fit_10_50"])
                    require(math.isfinite(edited), f"Nonfinite response: {label}/{estimator}")
                    row[f"{estimator}_edited"] = edited
                    row[f"{estimator}_delta"] = edited - original
                    row[f"{estimator}_crossing"] = original > 0 > edited
            rows.append(row)
    return rows, verification


def summarize(rows):
    lookup = {(row["name"], row["arm"]): row for row in rows}
    stats, pairs = [], []
    for source in (*SOURCES, "pooled"):
        names = [f"{family}_{index:05d}" for family in SOURCES
                 if source in (family, "pooled") for index in range(80, 120)]
        for estimator in ESTIMATORS:
            for arm in ARMS:
                subset = [lookup[name, arm] for name in names]
                good = [row for row in subset if row["valid"]]
                deltas = [row[f"{estimator}_delta"] for row in good]
                eligible = [row for row in good if row[f"{estimator}_original"] > 0]
                crossings = [row["name"] for row in eligible if row[f"{estimator}_crossing"]]
                stats.append(dict(source=source, estimator=estimator, arm=arm,
                                  planned=len(subset), valid=len(good),
                                  geometry_failed=sum(r["status"] == "geometry_failed" for r in subset),
                                  physical_failed=sum(r["status"] == "physical_failed" for r in subset),
                                  decreases=sum(x < 0 for x in deltas),
                                  decrease_at_least_0p01=sum(x <= -0.01 for x in deltas),
                                  decrease_at_least_0p05=sum(x <= -0.05 for x in deltas),
                                  decrease_at_least_0p10=sum(x <= -0.10 for x in deltas),
                                  median_delta=statistics.median(deltas) if deltas else None,
                                  zero_count_total=sum(r["zero_count"] for r in good),
                                  zero_count_median=statistics.median(r["zero_count"] for r in good)
                                  if good else None,
                                  networks_with_zero=sum(r["zero_count"] > 0 for r in good),
                                  positive_original_valid=len(eligible),
                                  crossings=len(crossings), crossing_ids=crossings))
            matched = [(lookup[name, ARMS[1]], lookup[name, ARMS[0]]) for name in names]
            matched = [(a, b) for a, b in matched if a["valid"] and b["valid"]]
            differences = [a[f"{estimator}_delta"] - b[f"{estimator}_delta"] for a, b in matched]
            pairs.append(dict(source=source, estimator=estimator, arm=ARMS[1],
                              reference=ARMS[0], paired_valid=len(matched),
                              paired_planned=len(names), improved=sum(x < 0 for x in differences),
                              median_delta_difference=statistics.median(differences)
                              if differences else None))
    return stats, pairs


def main():
    baselines = {key: value for key, value in parent.parent_rows().items()
                 if key[1] == "f100"}
    rows, verification = collect_rows(baselines)
    require(len(rows) == 160, "Incomplete spring output matrix")
    stats, pairs = summarize(rows)
    with (OUT / "changes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "question": "Can iterative ML-only edits to all spring stiffnesses lower physical p?",
        "estimator": "Fixed-side physical boundary (primary) and box fractional strains; separate-intercept OLS frames 10–50 inclusive, p=-slope_y/slope_x.",
        "split": "AE40 seed 123; node calibration 73→70; previously examined evaluation 80–119 per source; reserved final test untouched.",
        "design": "From each original network, update all spring K directly for 20 or 40 steps, projected to K>=0, at most 5% of original mean K per step. Positions, rest lengths and topology fixed. All 160 endpoints sealed before physical verification; no simulator feedback or response-based selection.",
        "counts": {"planned": len(rows), "valid": sum(r["valid"] for r in rows),
                   "geometry_failed": sum(r["status"] == "geometry_failed" for r in rows),
                   "physical_failed": sum(r["status"] == "physical_failed" for r in rows)},
        "stats": stats, "paired": pairs,
        "provenance": {"freeze_sha256": sha(OUT / "freeze.json"),
                       "seal_sha256": sha(OUT / "seal.json"),
                       "verification_sha256": sha(OUT / "verification.json"),
                       "parent_freeze_sha256": sha(parent.PARENT / "freeze.json"),
                       "parent_changes_sha256": sha(parent.PARENT / "changes.csv"),
                       "changes_csv_sha256": sha(OUT / "changes.csv"),
                       "code_sha256": sha(Path(__file__)),
                       "collection_host": platform.node(),
                       "collection_environment": sys.executable,
                       "verification_host": verification["host"],
                       "verification_environment": verification["python"]}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = ["# Iterative all-spring stiffness edits", "",
             "AE40 seed 123; node calibration 73→70; previously examined IDs 80–119 per source. "
             "Boundary OLS10–50 is primary; box is a check. All endpoints were sealed before verification.", "",
             "| Source | Estimator | Arm | Valid/planned | Δp<0 | Median Δp | ≤−.01/.05/.10 | Positive→negative | Zero K networks | Failed geometry/physics |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for source in SOURCES:
        for estimator in ESTIMATORS:
            for arm in ARMS:
                stat = next(s for s in stats if (s["source"], s["estimator"], s["arm"])
                            == (source, estimator, arm))
                median = "NA" if stat["median_delta"] is None else f"{stat['median_delta']:.6f}"
                lines.append(f"| {source} | {estimator} | {arm} | {stat['valid']}/{stat['planned']} "
                             f"| {stat['decreases']}/{stat['valid']} | {median} "
                             f"| {stat['decrease_at_least_0p01']}/{stat['decrease_at_least_0p05']}/{stat['decrease_at_least_0p10']} "
                             f"| {stat['crossings']}/{stat['positive_original_valid']} "
                             f"| {stat['networks_with_zero']}/{stat['valid']} "
                             f"| {stat['geometry_failed']}/{stat['physical_failed']} |")
    lines += ["", "Matched 40-versus-20 comparisons, crossing IDs and zero-K counts are in "
              "[summary.json](summary.json). Every endpoint and failure is in "
              "[changes.csv](changes.csv).", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    entry = ["### Iterative all-spring stiffness edits", "",
             "AE40 seed 123, node calibration 73→70, previously examined IDs 80–119 per source. "
             "All original springs, frozen 20- and 40-step K endpoints; no simulator feedback or reserved final test."]
    for source in SOURCES:
        for arm in ARMS:
            stat = next(s for s in stats if (s["source"], s["arm"], s["estimator"])
                        == (source, arm, "boundary"))
            median = "NA" if stat["median_delta"] is None else f"{stat['median_delta']:.6f}"
            entry += ["", f"{source} {arm}: {stat['valid']}/{stat['planned']} valid, "
                      f"{stat['decreases']}/{stat['valid']} lower boundary p, median Δp {median}, "
                      f"{stat['crossings']}/{stat['positive_original_valid']} positive→negative; "
                      f"zero-K networks {stat['networks_with_zero']}/{stat['valid']}; "
                      f"geometry/physical failures {stat['geometry_failed']}/{stat['physical_failed']}."]
    entry += ["", "[Per-design changes](../results/lens_spring_v1/changes.csv) · "
              "[Counts and provenance](../results/lens_spring_v1/summary.json) · "
              "[Readable report](../results/lens_spring_v1/report.md).", ""]
    (OUT / "index_entry.md").write_text("\n".join(entry))
    print(json.dumps(summary["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
