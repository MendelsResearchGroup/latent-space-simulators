"""Paired single-AE final-design report against the frozen four-AE ensemble."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


METHODS = ("positions", "springs", "joint")
SOURCES = ("node_low", "stiffness_low")
BASE = Path(__file__).resolve().parents[3] / "notebooks/results/lens_high_goal_v1"
FIELDS = (
    "source", "method", "seed", "index", "status", "error", "label", "path",
    "iteration", "freeze_sha256", "boundary_original", "boundary_edited",
    "reduction", "ensemble_boundary_edited", "ensemble_reduction",
    "paired_extra_reduction", "box_original", "box_edited", "box_reduction",
    "ensemble_box_edited", "ensemble_box_reduction", "paired_extra_box_reduction",
)


def _baseline():
    matched = {}
    for method in METHODS:
        with (BASE / method / "per_network.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["source"], int(row["index"]), method
                if key in matched or row["status"] != "completed":
                    raise ValueError(f"duplicate or invalid ensemble baseline: {key!r}")
                matched[key] = row
    return matched


def write_report(out: Path, rows: list[dict]) -> dict:
    """Write paired.csv and summary.json; return the source/method summaries.

    Across-seed means and sample SD use per-seed means only after all ten
    sealed network results for that source/method/seed have been processed.
    Failed designs remain in paired.csv and contribute to failure counts.
    """
    baseline = _baseline()
    seen = set()
    paired = []
    for row in rows:
        source, method, index, seed = row["source"], row["method"], row["index"], row["seed"]
        if source not in SOURCES or method not in METHODS or not isinstance(seed, int):
            raise ValueError(f"invalid source, method, or seed: {(source, method, seed)!r}")
        key = source, index, method
        if key not in baseline:
            raise ValueError(f"no ensemble baseline: {key!r}")
        unique = seed, *key
        if unique in seen:
            raise ValueError(f"duplicate single design: {unique!r}")
        seen.add(unique)
        ref = baseline[key]
        for part in ("boundary", "box"):
            if not math.isclose(float(row[f"{part}_original"]), float(ref[f"{part}_original"]),
                                rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"original response differs from ensemble: {unique!r} {part}")
        valid, status = row["valid"], row["status"]
        if status not in ("completed", "geometry_failed", "physical_failed") or valid != (status == "completed"):
            raise ValueError(f"inconsistent verification status: {unique!r}")
        if any((row[f"{part}_edited"] is None) != (not valid) for part in ("boundary", "box")):
            raise ValueError(f"inconsistent edited response: {unique!r}")
        reduction = row["boundary_original"] - row["boundary_edited"] if valid else None
        box_reduction = row["box_original"] - row["box_edited"] if valid else None
        ensemble_reduction = float(ref["boundary_original"]) - float(ref["boundary_edited"])
        ensemble_box_reduction = float(ref["box_original"]) - float(ref["box_edited"])
        paired.append({
            "source": source, "method": method, "seed": seed, "index": index,
            "status": status, "error": row["error"], "label": row["label"],
            "path": row["path"], "iteration": row["iteration"],
            "freeze_sha256": row["freeze_sha256"],
            "boundary_original": row["boundary_original"],
            "boundary_edited": row["boundary_edited"] if valid else None,
            "reduction": reduction,
            "ensemble_boundary_edited": float(ref["boundary_edited"]),
            "ensemble_reduction": ensemble_reduction,
            "paired_extra_reduction": reduction - ensemble_reduction if valid else None,
            "box_original": row["box_original"],
            "box_edited": row["box_edited"] if valid else None,
            "box_reduction": box_reduction,
            "ensemble_box_edited": float(ref["box_edited"]),
            "ensemble_box_reduction": ensemble_box_reduction,
            "paired_extra_box_reduction": box_reduction - ensemble_box_reduction if valid else None,
        })
    paired.sort(key=lambda r: (SOURCES.index(r["source"]), METHODS.index(r["method"]),
                               r["seed"], r["index"]))

    summary = {}
    for source in SOURCES:
        summary[source] = {}
        for method in METHODS:
            group = [r for r in paired if (r["source"], r["method"]) == (source, method)]
            good = [r for r in group if r["status"] == "completed"]
            seeds = {}
            for seed in sorted({r["seed"] for r in group}):
                subset = [r for r in group if r["seed"] == seed]
                valid_subset = [r for r in subset if r["status"] == "completed"]
                if len(subset) > 10:
                    raise ValueError(f"more than ten designs for {(source, method, seed)!r}")
                seeds[str(seed)] = {
                    "processed": len(subset), "valid": len(valid_subset),
                    "complete": len(subset) == 10,
                    "mean_reduction": mean(r["reduction"] for r in valid_subset) if valid_subset else None,
                    "mean_paired_extra_reduction": mean(r["paired_extra_reduction"] for r in valid_subset)
                    if valid_subset else None,
                }
            completed = [v["mean_reduction"] for v in seeds.values()
                         if v["complete"] and v["mean_reduction"] is not None]
            summary[source][method] = {
                "processed": len(group), "matched_valid": len(good),
                "geometry_failed": sum(r["status"] == "geometry_failed" for r in group),
                "physical_failed": sum(r["status"] == "physical_failed" for r in group),
                "lowered": sum(r["reduction"] > 0 for r in good),
                "reduced_ge_0_15": sum(r["reduction"] >= .15 for r in good),
                "mean_reduction": mean(r["reduction"] for r in good) if good else None,
                "mean_paired_extra_reduction": mean(r["paired_extra_reduction"] for r in good)
                if good else None,
                "mean_box_reduction": mean(r["box_reduction"] for r in good) if good else None,
                "mean_paired_extra_box_reduction": mean(r["paired_extra_box_reduction"] for r in good)
                if good else None,
                "box_lowered": sum(r["box_reduction"] > 0 for r in good),
                "completed_seeds": len(completed),
                "completed_seed_mean_reduction": mean(completed) if completed else None,
                "completed_seed_sd_reduction": stdev(completed) if len(completed) > 1 else None,
                "seeds": seeds,
            }

    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(paired)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
