"""Collect sealed dense multi-step edits without selecting from physical results."""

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
OUT = ROOT / "notebooks/results/lens_dense_v1"
PARENT = ROOT / "notebooks/results/lens_fraction_v1"
SOURCES = ("node_low", "stiffness_low")
FRACTIONS = ("f50", "f100")
MODES = ("iter", "single")
STEPS = (3, 6, 10)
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
    require(source in SOURCES and raw.isdigit(), f"Invalid network: {name}")
    index = int(raw)
    require(80 <= index <= 119 and name == f"{source}_{index:05d}", f"Invalid evaluation ID: {name}")
    return source, index


def displacement(design):
    vectors = design["delta"]
    require(len(vectors) == len(design["sites"]), f"Delta/site mismatch: {design['label']}")
    require(all(len(vector) == 2 and all(math.isfinite(float(x)) for x in vector) for vector in vectors),
            f"Invalid displacement: {design['label']}")
    return max((math.hypot(*vector) for vector in vectors), default=0.0)


def parent_rows():
    summary = read(PARENT / "summary.json")
    provenance = summary["provenance"]
    for key, filename in (("freeze_sha256", "freeze.json"), ("seal_sha256", "seal.json"),
                          ("verification_sha256", "verification.json"), ("changes_csv_sha256", "changes.csv")):
        require(provenance[key] == sha(PARENT / filename), f"Parent {filename} hash mismatch")
    freeze = read(PARENT / "freeze.json")
    verification = read(PARENT / "verification.json")
    require(read(PARENT / "seal.json")["sha256"] == provenance["freeze_sha256"]
            and verification["freeze"] == provenance["freeze_sha256"], "Parent seal mismatch")
    designs = {d["label"]: d for d in freeze["designs"] if d["arm"] in FRACTIONS}
    results = {r["label"]: r for r in verification["rows"] if r["label"] in designs}
    with (PARENT / "changes.csv").open(newline="") as stream:
        changes = [row for row in csv.DictReader(stream) if row["arm"] in FRACTIONS]
    expected = {(f"{source}_{index:05d}", fraction)
                for source in SOURCES for index in range(80, 120) for fraction in FRACTIONS}
    require(len(changes) == len(designs) == len(results) == len(expected), "Incomplete parent matrix")
    rows = {}
    for old in changes:
        name, fraction = old["name"], old["arm"]
        source, index = identity(name)
        label = f"{name}_{fraction}"
        require((name, fraction) in expected and (name, fraction) not in rows
                and old["label"] == label and label in designs and label in results,
                f"Parent identity mismatch: {label}")
        design, result = designs[label], results[label]
        require(old["valid"] == "True" and old["status"] == "completed"
                and design["status"] == "frozen" and result["valid"] is True
                and result["status"] == "completed" and result["freeze"] == provenance["freeze_sha256"],
                f"Invalid parent result: {label}")
        require(result["network_sha256"] == design["graph"] == old["graph_sha256"]
                and result["script_sha256"] == design["script"] == old["script_sha256"]
                and result["trajectory_sha256"] == old["trajectory_sha256"]
                and result["frames_valid"] == result["frames_total"] == 51
                and result["geometry_valid"] is True,
                f"Parent provenance mismatch: {label}")
        row = dict(source=source, index=index, name=name, arm=fraction, fraction=fraction,
                   percent=int(fraction[1:]), mode="baseline", steps=1, label=label,
                   status="completed", valid=True, design_status="parent_reuse", error="", stalled=False,
                   completed_steps=1, local_repairs=0,
                   selected_count=len(design["sites"]), free_count=int(old["free_count"]),
                   selected_fraction=float(old["fraction"]), scale=float(design["scale"]),
                   reduced=old["reduced"] == "True", max_displacement=displacement(design),
                   max_displacement_fraction=0.05 * float(design["scale"]),
                   sites=old["sites"], graph_sha256=design["graph"], script_sha256=design["script"],
                   trajectory_sha256=result["trajectory_sha256"],
                   boundary_original=None, boundary_edited=None, boundary_delta=None,
                   box_original=None, box_edited=None, box_delta=None,
                   boundary_crossing=False, box_crossing=False)
        for estimator in ESTIMATORS:
            require(result[f"{estimator}_fit_valid_frames"] == result[f"{estimator}_fit_total_frames"] == 41,
                    f"Invalid parent fit: {label}/{estimator}")
            original = float(old[f"{estimator}_original"])
            edited = float(result[f"p_{estimator}_fit_10_50"])
            require(math.isfinite(original) and math.isfinite(edited)
                    and abs(edited - float(old[f"{estimator}_edited"])) < 1e-9
                    and abs(edited - original - float(old[f"{estimator}_delta"])) < 1e-9,
                    f"Parent response mismatch: {label}/{estimator}")
            row[f"{estimator}_original"] = original
            row[f"{estimator}_edited"] = edited
            row[f"{estimator}_delta"] = edited - original
            row[f"{estimator}_crossing"] = original > 0 > edited
        rows[name, fraction] = row
    require(set(rows) == expected, "Missing parent baselines")
    return rows


def fresh_rows(baselines):
    digest = sha(OUT / "freeze.json")
    freeze = read(OUT / "freeze.json")
    verification = read(OUT / "verification.json")
    require(read(OUT / "seal.json")["sha256"] == digest
            and verification["freeze"] == digest, "Dense seal/verification mismatch")
    names = {name for name, _ in baselines}
    require(set(freeze["networks"]) == names, "Dense network matrix mismatch")
    designs = {}
    for design in freeze["designs"]:
        name = design["name"]
        identity(name)
        fraction = f"f{design['percent']}"
        mode, steps = design["mode"], design["steps"]
        arm = f"{fraction}_{mode}{steps}"
        label = f"{name}_{arm}"
        require(fraction in FRACTIONS and mode in MODES and steps in STEPS
                and design["arm"] == arm and design["label"] == label and label not in designs,
                f"Unexpected design: {label}")
        require(design["status"] in {"frozen", "geometry_failed"}, f"Invalid design status: {label}")
        designs[label] = design
    expected = {f"{name}_{fraction}_{mode}{steps}" for name in names for fraction in FRACTIONS
                for mode in MODES for steps in STEPS}
    require(set(designs) == expected and len(designs) == 960, "Incomplete dense design matrix")
    results = {row["label"]: row for row in verification["rows"]}
    frozen = {label for label, design in designs.items() if design["status"] == "frozen"}
    require(len(results) == len(verification["rows"]) and set(results) == frozen
            and verification["total"] == len(frozen)
            and verification["valid"] == sum(row["valid"] is True for row in results.values())
            and verification["counts"] == dict(Counter(d["status"] for d in designs.values())),
            "Dense verification matrix/count mismatch")
    rows = []
    for name in sorted(names):
        source, index = identity(name)
        free = freeze["networks"][name]["free"]
        require(len(free) > 0 and len(set(free)) == len(free), f"Invalid free nodes: {name}")
        for fraction in FRACTIONS:
            base = baselines[name, fraction]
            require(len(free) == base["free_count"], f"Parent free-count mismatch: {name}")
            for mode in MODES:
                for steps in STEPS:
                    arm = f"{fraction}_{mode}{steps}"
                    label = f"{name}_{arm}"
                    design, result = designs[label], results.get(label)
                    sites = design["sites"]
                    require(len(set(sites)) == len(sites) and set(sites) <= set(free),
                            f"Invalid selected sites: {label}")
                    require(len(sites) == base["selected_count"] and set(sites) == set(json.loads(base["sites"])),
                            f"Sites changed from parent baseline: {label}")
                    valid = design["status"] == "frozen" and result["valid"] is True
                    trajectory_hash = None
                    if result is not None:
                        require(result["freeze"] == digest, f"Row freeze mismatch: {label}")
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
                                require(not valid, f"Valid trajectory has no hash: {label}")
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
                    row = dict(source=source, index=index, name=name, arm=arm, fraction=fraction,
                               percent=design["percent"], mode=mode, steps=steps, label=label,
                               status="completed" if valid else "geometry_failed" if result is None else "physical_failed",
                               valid=valid, design_status=design["status"],
                               error="" if valid else design.get("failure", "geometry_failed") if result is None
                               else result.get("error", result.get("status", "physical_failed")),
                               stalled=mode == "iter" and design["completed_steps"] < steps,
                               completed_steps=design["completed_steps"], local_repairs=design["local_repairs"],
                               selected_count=len(sites), free_count=len(free),
                               selected_fraction=len(sites) / len(free), scale=design.get("scale"),
                               reduced=bool(design.get("reduced", design.get("scale", 1.0) < 1.0)),
                               max_displacement=displacement(design),
                               max_displacement_fraction=design["max_displacement_fraction"],
                               sites=json.dumps(sites, separators=(",", ":")),
                               graph_sha256=design.get("graph"), script_sha256=design.get("script"),
                               trajectory_sha256=trajectory_hash,
                               boundary_original=base["boundary_original"], boundary_edited=None, boundary_delta=None,
                               box_original=base["box_original"], box_edited=None, box_delta=None,
                               boundary_crossing=False, box_crossing=False)
                    if valid:
                        for estimator in ESTIMATORS:
                            require(result[f"{estimator}_fit_valid_frames"] == result[f"{estimator}_fit_total_frames"] == 41,
                                    f"Invalid fit: {label}/{estimator}")
                            edited = float(result[f"p_{estimator}_fit_10_50"])
                            require(math.isfinite(edited), f"Nonfinite response: {label}/{estimator}")
                            original = row[f"{estimator}_original"]
                            row[f"{estimator}_edited"] = edited
                            row[f"{estimator}_delta"] = edited - original
                            row[f"{estimator}_crossing"] = original > 0 > edited
                    rows.append(row)
    return rows, verification


def summarize(rows):
    lookup = {(r["name"], r["arm"]): r for r in rows}
    stats, pairs = [], []
    for source in (*SOURCES, "pooled"):
        names = [f"{family}_{index:05d}" for family in SOURCES if source in (family, "pooled")
                 for index in range(80, 120)]
        for fraction in FRACTIONS:
            arms = [fraction] + [f"{fraction}_{mode}{steps}" for mode in MODES for steps in STEPS]
            for arm in arms:
                subset = [lookup[name, arm] for name in names]
                for estimator in ESTIMATORS:
                    good = [r for r in subset if r["valid"]]
                    delta = [r[f"{estimator}_delta"] for r in good]
                    eligible = [r for r in good if r[f"{estimator}_original"] > 0]
                    positive = [r for r in eligible if r[f"{estimator}_edited"] > 0]
                    crossing = [r["name"] for r in eligible if r[f"{estimator}_crossing"]]
                    stats.append(dict(source=source, fraction=fraction, arm=arm, estimator=estimator,
                                      planned=len(subset), valid=len(good), reduced=sum(r["reduced"] for r in subset),
                                      stalled=sum(r["stalled"] for r in subset),
                                      geometry_failed=sum(r["status"] == "geometry_failed" for r in subset),
                                      physical_failed=sum(r["status"] == "physical_failed" for r in subset),
                                      decreases=sum(x < 0 for x in delta),
                                      decrease_at_least_0p01=sum(x <= -0.01 for x in delta),
                                      decrease_at_least_0p05=sum(x <= -0.05 for x in delta),
                                      decrease_at_least_0p10=sum(x <= -0.10 for x in delta),
                                      median_delta=statistics.median(delta) if delta else None,
                                      median_max_displacement=statistics.median(r["max_displacement"] for r in good) if good else None,
                                      median_max_displacement_fraction=statistics.median(r["max_displacement_fraction"] for r in good) if good else None,
                                      positive_original_valid=len(eligible),
                                      positive_outcomes=len(positive), positive_outcome_ids=[r["name"] for r in positive],
                                      crossings=len(crossing), crossing_ids=crossing))
                    if arm == fraction:
                        continue
                    mode = arm.split("_")[1].rstrip("0123456789")
                    steps = int(arm.split("_")[1][len(mode):])
                    references = [(fraction, "same_sites_5pct")]
                    if mode == "iter":
                        references.append((f"{fraction}_single{steps}", "matched_single"))
                    else:
                        references.append((f"{fraction}_iter{steps}", "matched_iter"))
                    for reference, kind in references:
                        matched = [(lookup[name, arm], lookup[name, reference]) for name in names]
                        matched = [(a, b) for a, b in matched if a["valid"] and b["valid"]]
                        difference = [a[f"{estimator}_delta"] - b[f"{estimator}_delta"] for a, b in matched]
                        pairs.append(dict(source=source, fraction=fraction, arm=arm, reference=reference,
                                          comparison=kind, estimator=estimator,
                                          paired_valid=len(matched), paired_planned=len(names),
                                          improved=sum(x < 0 for x in difference),
                                          median_delta_difference=statistics.median(difference) if difference else None))
    return stats, pairs


def main():
    baselines = parent_rows()
    fresh, verification = fresh_rows(baselines)
    rows = [baselines[key] for key in sorted(baselines)] + fresh
    require(len(rows) == 1120 and len(fresh) == 960, "Incomplete output matrix")
    stats, pairs = summarize(rows)
    with (OUT / "changes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"question": "Can larger dense edits from the same frozen direction produce stronger negative physical p?",
               "estimator": "Fixed-side physical boundary (primary) and box fractional strains; separate-intercept OLS frames 10–50 inclusive, p=-slope_y/slope_x.",
               "split": "AE40 seed 123; node calibration 73→70, previously examined evaluation 80–119 per source; reserved final test untouched.",
               "design": "f50/f100 selected sites from parent 5% step; iterative and single, 3/6/10 steps, nominal max total displacement 0.05×steps mean rest length. All arms predeclared and frozen before physical verification.",
               "counts": {"planned": len(rows), "valid": sum(r["valid"] for r in rows),
                          "parent_reused": len(baselines), "fresh_planned": len(fresh),
                          "fresh_valid": sum(r["valid"] for r in fresh),
                          "stalled": sum(r["stalled"] for r in rows),
                          "geometry_failed": sum(r["status"] == "geometry_failed" for r in rows),
                          "physical_failed": sum(r["status"] == "physical_failed" for r in rows)},
               "stats": stats, "paired": pairs,
               "provenance": {"freeze_sha256": sha(OUT / "freeze.json"), "seal_sha256": sha(OUT / "seal.json"),
                              "verification_sha256": sha(OUT / "verification.json"),
                              "parent_freeze_sha256": sha(PARENT / "freeze.json"),
                              "parent_verification_sha256": sha(PARENT / "verification.json"),
                              "parent_changes_sha256": sha(PARENT / "changes.csv"),
                              "parent_summary_sha256": sha(PARENT / "summary.json"),
                              "changes_csv_sha256": sha(OUT / "changes.csv"),
                              "code_sha256": sha(Path(__file__)),
                              "collection_host": platform.node(), "collection_environment": sys.executable,
                              "verification_host": verification["host"],
                              "verification_environment": verification["python"]}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = ["# Dense frame-zero edits", "",
             "AE40 seed 123; previously examined IDs 80–119 per source. f50/f100 five-percent steps reuse lens_fraction_v1. "
             "All new arms were frozen before verification. Physical boundary OLS10–50 is primary; box is a check.", "",
             "| Source | Arm | Valid/planned | Δp<0 | Median Δp | Median max displacement | ≤−.01/.05/.10 | Positive→negative | Failed geometry/physics |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for source in SOURCES:
        for fraction in FRACTIONS:
            for arm in [fraction] + [f"{fraction}_{mode}{steps}" for mode in MODES for steps in STEPS]:
                r = next(x for x in stats if (x["source"], x["arm"], x["estimator"]) == (source, arm, "boundary"))
                med = "NA" if r["median_delta"] is None else f"{r['median_delta']:.6f}"
                disp = "NA" if r["median_max_displacement"] is None else f"{r['median_max_displacement']:.6f}"
                lines.append(f"| {source} | {arm} | {r['valid']}/{r['planned']} | {r['decreases']}/{r['valid']} "
                             f"| {med} | {disp} | {r['decrease_at_least_0p01']}/{r['decrease_at_least_0p05']}/{r['decrease_at_least_0p10']} "
                             f"| {r['crossings']}/{r['positive_original_valid']} "
                             f"| {r['geometry_failed']}/{r['physical_failed']} |")
    lines += ["", "Pooled descriptive counts, box checks, crossing IDs and paired comparisons against "
              "the same-sites 5% arm and direct iter/single match are in [summary.json](summary.json). "
              "Every design and failure is in [changes.csv](changes.csv).", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    entry = ["### Dense frame-zero edit matrix", "",
             "AE40 seed 123, node calibration 73→70, previously examined IDs 80–119 per source. "
             "f50/f100 fixed sites; three, six and ten iterative or single steps, with frozen parent 5% steps. "
             "No simulator feedback or reserved final test."]
    for source in SOURCES:
        group = [r for r in fresh if r["source"] == source]
        valid = sum(r["valid"] for r in group)
        boundary = [r for r in group if r["valid"]]
        entry += ["", f"{source}: {valid}/{len(group)} new valid, "
                  f"{sum(r['boundary_delta'] < 0 for r in boundary)}/{valid} lower p, "
                  f"{sum(r['boundary_crossing'] for r in boundary)}/"
                  f"{sum(r['boundary_original'] > 0 for r in boundary)} positive→negative."]
    entry += ["", "[Per-design changes](../results/lens_dense_v1/changes.csv) · "
              "[Counts and provenance](../results/lens_dense_v1/summary.json) · "
              "[Readable report](../results/lens_dense_v1/report.md).", ""]
    (OUT / "index_entry.md").write_text("\n".join(entry))
    print(json.dumps(summary["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
