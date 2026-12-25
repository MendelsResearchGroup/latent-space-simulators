"""Collect sealed node-fraction edits against the original 5% pair result."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/lens_fraction_v1"
PAIR = ROOT / "notebooks/results/lens_pair_v1"
SOURCES = ("node_low", "stiffness_low")
ARMS = ("f05", "f10", "f20", "f50", "f100")
NEW_ARMS = ARMS[1:]
ESTIMATORS = ("boundary", "box")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def identity(name):
    source, raw = name.rsplit("_", 1)
    require(source in SOURCES and raw.isdigit(), f"Invalid subject: {name}")
    index = int(raw)
    require(80 <= index <= 119 and name == f"{source}_{index:05d}", f"Invalid evaluation ID: {name}")
    return source, index


def pair_baseline():
    summary = read(PAIR / "summary.json")
    for field, filename in (("freeze", "freeze.json"), ("measurements", "verification.json"),
                            ("table", "changes.csv")):
        require(summary[field] == sha(PAIR / filename), f"5% {filename} hash mismatch")
    freeze = read(PAIR / "freeze.json")
    verification = read(PAIR / "verification.json")
    require(read(PAIR / "seal.json")["sha256"] == summary["freeze"]
            and verification["freeze"] == summary["freeze"], "5% seal mismatch")
    designs = {d["name"]: d for d in freeze["designs"]}
    measurements = {r["label"]: r for r in verification["rows"]}
    with (PAIR / "changes.csv").open(newline="") as stream:
        changes = list(csv.DictReader(stream))
    expected = {f"{source}_{index:05d}" for source in SOURCES for index in range(80, 120)}
    require(len(changes) == len(designs) == len(measurements) == len(expected), "Incomplete 5% baseline")
    baseline = {}
    for change in changes:
        source, index = change["source"], int(change["index"])
        name = f"{source}_{index:05d}"
        identity(name)
        require(name not in baseline and name in designs and name in measurements,
                f"Invalid 5% identity: {name}")
        design, measured = designs[name], measurements[name]
        require(design["status"] == "frozen" and change["status"] == "completed"
                and change["valid"] == "True" and measured["status"] == "completed"
                and measured["valid"] is True and measured["freeze"] == summary["freeze"],
                f"Invalid 5% result: {name}")
        require(measured["source"] == source and measured["index"] == index
                and measured["network_sha256"] == design["graph"]
                and measured["script_sha256"] == design["script"]
                and measured["frames_valid"] == measured["frames_total"] == 51
                and measured["geometry_valid"] is True,
                f"5% provenance mismatch: {name}")
        row = dict(source=source, index=index, name=name, arm="f05", label=name,
                   status="completed", valid=True, design_status="prior_reuse", error="",
                   selected_count=len(design["sites"]), free_count=len(freeze["networks"][name]["free"]),
                   fraction=len(design["sites"]) / len(freeze["networks"][name]["free"]),
                   max_scale=design["scale"], reduced=design["scale"] < 1.0,
                   sites=json.dumps(design["sites"], separators=(",", ":")),
                   graph_sha256=design["graph"], script_sha256=design["script"],
                   trajectory_sha256=measured["trajectory_sha256"],
                   boundary_original=None, boundary_edited=None, boundary_delta=None,
                   box_original=None, box_edited=None, box_delta=None,
                   boundary_crossing=False, box_crossing=False)
        for estimator in ESTIMATORS:
            require(measured[f"{estimator}_fit_valid_frames"] == measured[f"{estimator}_fit_total_frames"] == 41,
                    f"5% fit invalid: {name}/{estimator}")
            original = float(change[f"{estimator}_original"])
            edited = float(measured[f"p_{estimator}_fit_10_50"])
            require(math.isfinite(original) and math.isfinite(edited)
                    and abs(edited - float(change[f"{estimator}_edited"])) < 1e-9
                    and abs((edited - original) - float(change[f"{estimator}_delta"])) < 1e-9,
                    f"5% change mismatch: {name}/{estimator}")
            row[f"{estimator}_original"] = original
            row[f"{estimator}_edited"] = edited
            row[f"{estimator}_delta"] = edited - original
            row[f"{estimator}_crossing"] = original > 0 > edited
        baseline[name] = row
    require(set(baseline) == expected, "Missing 5% networks")
    return baseline


def new_rows(baseline):
    freeze_hash = sha(OUT / "freeze.json")
    freeze = read(OUT / "freeze.json")
    verification = read(OUT / "verification.json")
    require(read(OUT / "seal.json")["sha256"] == freeze_hash
            and verification["freeze"] == freeze_hash, "Fraction seal/verification mismatch")
    require(set(freeze["networks"]) == set(baseline), "Fraction network matrix mismatch")
    designs = {}
    for design in freeze["designs"]:
        source, index = identity(design["name"])
        arm, label = design["arm"], design["label"]
        require(arm in NEW_ARMS and label == f"{design['name']}_{arm}" and label not in designs,
                f"Unexpected fraction design: {label}")
        require(design["status"] in {"frozen", "geometry_failed"}, f"Invalid design status: {label}")
        designs[label] = design
    expected = {f"{name}_{arm}" for name in baseline for arm in NEW_ARMS}
    require(set(designs) == expected, "Incomplete fraction design matrix")
    results = {row["label"]: row for row in verification["rows"]}
    frozen = {label for label, design in designs.items() if design["status"] == "frozen"}
    require(len(results) == len(verification["rows"]) and set(results) == frozen
            and verification["total"] == len(frozen)
            and verification["valid"] == sum(row["valid"] is True for row in results.values())
            and verification["counts"] == dict(Counter(d["status"] for d in designs.values())),
            "Fraction verification matrix/count mismatch")
    rows = []
    for name, base in baseline.items():
        source, index = identity(name)
        free = freeze["networks"][name]["free"]
        require(len(free) > 0 and len(set(free)) == len(free), f"Invalid free nodes: {name}")
        require(len(free) == base["free_count"], f"5% free-count mismatch: {name}")
        for arm in NEW_ARMS:
            label = f"{name}_{arm}"
            design, result = designs[label], results.get(label)
            require(set(design["sites"]) <= set(free) and len(set(design["sites"])) == len(design["sites"]),
                    f"Selected nodes invalid: {label}")
            valid = design["status"] == "frozen" and result["valid"] is True
            trajectory_hash = None
            if result is not None:
                require(result["freeze"] == freeze_hash, f"Row freeze mismatch: {label}")
                if "source" in result or "index" in result:
                    require(result.get("source") == source and result.get("index") == index,
                            f"Result identity mismatch: {label}")
                require(result["network_sha256"] == design["graph"]
                        and result["script_sha256"] == design["script"],
                        f"Input hashes mismatch: {label}")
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
                        require(not valid, f"Valid trajectory has no stored hash: {label}")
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
            row = dict(source=source, index=index, name=name, arm=arm, label=label,
                       status="completed" if valid else "geometry_failed" if result is None else "physical_failed",
                       valid=valid, design_status=design["status"],
                       error="" if valid else design.get("failure", "geometry_failed") if result is None
                       else result.get("error", result.get("status", "physical_failed")),
                       selected_count=len(design["sites"]), free_count=len(free),
                       fraction=len(design["sites"]) / len(free), max_scale=design.get("scale"),
                       reduced=bool(design.get("reduced", design.get("scale", 1.0) < 1.0)),
                       sites=json.dumps(design["sites"], separators=(",", ":")),
                       graph_sha256=design.get("graph"), script_sha256=design.get("script"),
                       trajectory_sha256=trajectory_hash,
                       boundary_original=base["boundary_original"], boundary_edited=None, boundary_delta=None,
                       box_original=base["box_original"], box_edited=None, box_delta=None,
                       boundary_crossing=False, box_crossing=False)
            if valid:
                for estimator in ESTIMATORS:
                    require(result[f"{estimator}_fit_valid_frames"] == result[f"{estimator}_fit_total_frames"] == 41,
                            f"Invalid response fit: {label}/{estimator}")
                    edited = float(result[f"p_{estimator}_fit_10_50"])
                    require(math.isfinite(edited), f"Nonfinite response: {label}/{estimator}")
                    original = row[f"{estimator}_original"]
                    row[f"{estimator}_edited"] = edited
                    row[f"{estimator}_delta"] = edited - original
                    row[f"{estimator}_crossing"] = original > 0 > edited
            rows.append(row)
    return rows, verification


def summarize(rows, baseline):
    stats, paired = [], []
    for source in (*SOURCES, "pooled"):
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm and (source == "pooled" or r["source"] == source)]
            for estimator in ESTIMATORS:
                good = [r for r in subset if r["valid"]]
                deltas = [r[f"{estimator}_delta"] for r in good]
                eligible = [r for r in good if r[f"{estimator}_original"] > 0]
                crossing_ids = [r["name"] for r in eligible if r[f"{estimator}_crossing"]]
                stats.append(dict(source=source, arm=arm, estimator=estimator,
                                  planned=len(subset), valid=len(good), reduced=sum(r["reduced"] for r in subset),
                                  geometry_failed=sum(r["status"] == "geometry_failed" for r in subset),
                                  physical_failed=sum(r["status"] == "physical_failed" for r in subset),
                                  decreased=sum(x < 0 for x in deltas),
                                  decrease_at_least_0p01=sum(x <= -0.01 for x in deltas),
                                  median_delta=statistics.median(deltas) if deltas else None,
                                  positive_original_valid=len(eligible), crossings=len(crossing_ids),
                                  crossing_ids=crossing_ids))
                if arm != "f05":
                    differences = [r[f"{estimator}_delta"] - baseline[r["name"]][f"{estimator}_delta"]
                                   for r in good]
                    paired.append(dict(source=source, arm=arm, reference="f05", estimator=estimator,
                                       paired_valid=len(good), paired_planned=len(subset),
                                       improved=sum(x < 0 for x in differences),
                                       median_delta_difference=statistics.median(differences) if differences else None))
    return stats, paired


def main():
    baseline = pair_baseline()
    fresh, verification = new_rows(baseline)
    rows = [baseline[name] for name in sorted(baseline)] + fresh
    require(len(rows) == 400 and len(fresh) == 320, "Incomplete output")
    stats, paired = summarize(rows, baseline)
    with (OUT / "changes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"question": "Does spreading the same frame-zero direction across more free nodes improve physical p?",
               "estimator": "Fixed-side physical boundary (primary) and box fractional strains; separate-intercept OLS frames 10–50 inclusive, p=-slope_y/slope_x.",
               "split": "AE40 seed 123; calibration 60–79, previously examined evaluation 80–119 per source; no reserved final test.",
               "arms": {"f05": "Prior 5% lens_pair_v1 baseline", "f10": "10%", "f20": "20%", "f50": "50%", "f100": "100%"},
               "counts": {"planned": len(rows), "valid": sum(r["valid"] for r in rows),
                          "prior_reused": len(baseline), "fresh_planned": len(fresh),
                          "fresh_valid": sum(r["valid"] for r in fresh),
                          "geometry_failed": sum(r["status"] == "geometry_failed" for r in rows),
                          "physical_failed": sum(r["status"] == "physical_failed" for r in rows)},
               "stats": stats, "paired_vs_f05": paired,
               "provenance": {"freeze_sha256": sha(OUT / "freeze.json"), "seal_sha256": sha(OUT / "seal.json"),
                              "verification_sha256": sha(OUT / "verification.json"),
                              "prior_freeze_sha256": sha(PAIR / "freeze.json"),
                              "prior_verification_sha256": sha(PAIR / "verification.json"),
                              "prior_changes_sha256": sha(PAIR / "changes.csv"),
                              "prior_summary_sha256": sha(PAIR / "summary.json"),
                              "changes_csv_sha256": sha(OUT / "changes.csv"),
                              "code_sha256": sha(Path(__file__)),
                              "collection_host": platform.node(), "collection_environment": sys.executable,
                              "verification_host": verification["host"],
                              "verification_environment": verification["python"]}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    header = ["# Frame-zero edit fraction", "",
              "AE40 seed 123; previously examined IDs 80–119 per source. The 5% arm reuses sealed lens_pair_v1 results. "
              "New designs were frozen before physical verification. Physical boundary OLS10–50 is primary; box is a robustness check.", "",
              "| Source | Fraction arm | Boundary valid/planned | Lower p | Median Δp | Δp ≤ −0.01 | Positive→negative | Box valid/planned | Box lower p |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for source in SOURCES:
        for arm in ARMS:
            b = next(r for r in stats if (r["source"], r["arm"], r["estimator"]) == (source, arm, "boundary"))
            x = next(r for r in stats if (r["source"], r["arm"], r["estimator"]) == (source, arm, "box"))
            median = "NA" if b["median_delta"] is None else f"{b['median_delta']:.6f}"
            header.append(f"| {source} | {arm} | {b['valid']}/{b['planned']} | {b['decreased']}/{b['valid']} "
                          f"| {median} | {b['decrease_at_least_0p01']}/{b['valid']} "
                          f"| {b['crossings']}/{b['positive_original_valid']} "
                          f"| {x['valid']}/{x['planned']} | {x['decreased']}/{x['valid']} |")
    header += ["", "Paired differences from the 5% arm, box medians, exact crossing IDs, failures, and hashes are in "
               "[summary.json](summary.json) and [changes.csv](changes.csv).", ""]
    (OUT / "report.md").write_text("\n".join(header))
    entry = ["### Frame-zero edit fraction", "",
             "AE40 seed 123, calibration 60–79, previously examined evaluation IDs 80–119 per source. "
             "Four new predeclared fractions (10/20/50/100%) versus the frozen 5% pair edit; "
             "no simulator feedback or reserved final test."]
    for source in SOURCES:
        parts = []
        for arm in ARMS:
            r = next(s for s in stats if (s["source"], s["arm"], s["estimator"]) == (source, arm, "boundary"))
            median = "NA" if r["median_delta"] is None else f"{r['median_delta']:.6f}"
            parts.append(f"{arm} {r['valid']}/{r['planned']} valid, {r['decreased']}/{r['valid']} lower, "
                         f"median Δp {median}, crossings {r['crossings']}/{r['positive_original_valid']}")
        entry += ["", f"{source}: " + "; ".join(parts) + "."]
    entry += ["", "[Per-design changes](../results/lens_fraction_v1/changes.csv) · "
              "[Counts and provenance](../results/lens_fraction_v1/summary.json) · "
              "[Readable report](../results/lens_fraction_v1/report.md).", ""]
    (OUT / "index_entry.md").write_text("\n".join(entry))
    print(json.dumps(summary["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
