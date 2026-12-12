"""Independent completed-batch audit of broad and optional whitened physical results.

Run only after broad summary.json exists. Uses NumPy/stdlib, and never imports
physical scoring or collector code. It does not launch or rerun simulations.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BROAD = ROOT / "notebooks/results/mini_temperature200_weak_restoration/latent_broad_followup"
WHITE = ROOT / "notebooks/results/mini_temperature200_weak_restoration/latent_whitened_followup"
OUTPUT = BROAD / "independent_result_audit.json"
PRIMARY = "p_boundary_fit_30_499"
STEPS = np.arange(0, 100000, 200)
FIT = np.arange(30, 500, dtype=float)


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same(actual, expected, label: str, atol=1e-10) -> None:
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(actual, bool) or isinstance(expected, bool):
        if actual is not expected:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=atol):
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def centered_slope(y: np.ndarray) -> float:
    values = np.asarray(y[30:500], dtype=np.float64)
    t = FIT - FIT.mean()
    return float(np.dot(t, values - values.mean()) / np.dot(t, t))


def trajectory_fit(path: Path, sides: dict) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        positions = np.asarray(saved["positions"], dtype=np.float64)
        boxes = np.asarray(saved["boxes"], dtype=np.float64)
        steps = np.asarray(saved["steps"])
    if positions.ndim != 3 or positions.shape[0] != 500 or positions.shape[2] < 2 or \
       boxes.shape != (500, 4) or not np.array_equal(steps, STEPS):
        raise ValueError(f"Trajectory shape or cadence invalid: {path}")
    if not np.isfinite(positions).all() or not np.isfinite(boxes).all():
        raise ValueError(f"Nonfinite trajectory: {path}")
    n = positions.shape[1]
    groups = {}
    for side in ("left", "right", "bottom", "top"):
        ids = np.asarray(sides[side], dtype=int)
        if ids.ndim != 1 or len(ids) == 0 or np.any(ids < 0) or np.any(ids >= n):
            raise ValueError(f"Invalid fixed side IDs: {path}/{side}")
        groups[side] = ids
    width = positions[:, groups["right"], 0].mean(axis=1) - positions[:, groups["left"], 0].mean(axis=1)
    height = positions[:, groups["top"], 1].mean(axis=1) - positions[:, groups["bottom"], 1].mean(axis=1)
    if min(abs(width[0]), abs(height[0])) <= 1e-12:
        raise ValueError(f"Degenerate original-frame dimensions: {path}")
    strain_x = (width - width[0]) / width[0]
    strain_y = (height - height[0]) / height[0]
    slope_x, slope_y = centered_slope(strain_x), centered_slope(strain_y)
    if abs(slope_x) <= 1e-12:
        raise ValueError(f"Undefined axial strain slope: {path}")
    return {PRIMARY: -slope_y / slope_x, "boundary_fit_slope_x": slope_x,
            "boundary_fit_slope_y": slope_y, "frames_valid": 500, "frames_total": 500,
            "boundary_fit_valid_frames": 470, "boundary_fit_total_frames": 470,
            "nodes": n}


def rows_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def complete_gate() -> tuple[bool, dict, dict | None]:
    # Do not open a single result.json/trajectory until a whole-batch summary exists.
    broad_summary_path = BROAD / "summary.json"
    if not broad_summary_path.is_file():
        raise FileNotFoundError("Broad batch is not collected; no physical result was read")
    broad_summary = read(broad_summary_path)
    if broad_summary["status"] != "collected" or broad_summary["designs_total"] != 389 or \
       broad_summary["conditions_total"] != 402:
        raise ValueError("Broad batch is not completely collected")
    white_summary_path = WHITE / "summary.json"
    white_summary = read(white_summary_path) if white_summary_path.is_file() else None
    if white_summary is not None and (white_summary["status"] != "collected" or
                                      white_summary["conditions_total"] != 352):
        raise ValueError("Whitened batch summary exists but is incomplete")
    return white_summary is not None, broad_summary, white_summary


def audit_designs(out: Path, designs: list[dict], sides: dict,
                  expected_total: int, input_hashes: dict[str, str]) -> tuple[dict, list[dict]]:
    if len(designs) != expected_total or len({row["design_id"] for row in designs}) != expected_total:
        raise ValueError(f"Frozen design count/identity changed: {out}")
    scores, reports = {}, []
    for design in designs:
        did, index = design["design_id"], int(design["trajectory_id"])
        if design["source"] != "stiffness_low":
            raise ValueError(f"Unexpected source: {did}")
        for kind in ("network", "script"):
            path = out / design[f"{kind}_path"]
            digest = sha(path)
            if digest != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen {kind} changed: {did}")
            input_hashes[str(path.relative_to(ROOT))] = digest
        result_path = out / "runs" / did / "result.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Completed batch result missing: {did}")
        result = read(result_path)
        if result["design_id"] != did or result["trajectory_id"] != index:
            raise ValueError(f"Result/design ID changed: {did}")
        input_hashes[str(result_path.relative_to(ROOT))] = sha(result_path)
        npz = out / "runs" / did / "trajectory_0_499.npz"
        report = {"design_id": did, "trajectory_id": index, "valid": bool(result.get("valid")),
                  "result_sha256": input_hashes[str(result_path.relative_to(ROOT))]}
        if npz.is_file():
            digest = sha(npz)
            input_hashes[str(npz.relative_to(ROOT))] = digest
            if result.get("trajectory_npz_sha256") != digest:
                raise ValueError(f"Saved trajectory hash differs from result: {did}")
            fit = trajectory_fit(npz, sides[str(index)])
            for field in (PRIMARY, "boundary_fit_slope_x", "boundary_fit_slope_y",
                          "frames_valid", "frames_total", "boundary_fit_valid_frames",
                          "boundary_fit_total_frames"):
                same(fit[field], result.get(field), f"{did}/{field}")
            report.update({"trajectory_npz_sha256": digest, "recomputed_p": fit[PRIMARY],
                           "absolute_p_error": abs(fit[PRIMARY]-result[PRIMARY]),
                           "frames_checked": 500, "nodes": fit["nodes"]})
            scores[did] = fit[PRIMARY]
        elif result.get("valid") or result.get("trajectory_npz_sha256"):
            raise FileNotFoundError(f"Valid or hashed design lacks trajectory: {did}")
        else:
            report["missing_trajectory_for_failed_design"] = True
        reports.append(report)
    return scores, reports


def stats(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a)>1 else None, float(np.median(a))


def aggregate(arm: str, comparisons: list[dict], cohort: list[int]) -> dict:
    valid = [row for row in comparisons if row["arm"] == arm and row["comparison_complete"]]
    if len(valid) > len(cohort):
        raise ValueError(f"Duplicate completed network/arm: {arm}")
    advantage = np.asarray([row["target_minus_random_mean"] for row in valid], dtype=float)
    n = len(advantage)
    mean = float(advantage.mean()) if n else None
    sd = float(advantage.std(ddof=1)) if n > 1 else None
    if n:
        random = np.random.default_rng(20261005)
        draw = random.integers(0, n, size=(10000, n))
        lo, hi = np.percentile(advantage[draw].mean(axis=1), [2.5, 97.5])
        ci = [float(lo), float(hi)]
    else:
        ci = [None, None]
    wins = sum(row["target_minus_random_mean"] > 0 for row in valid)
    positive = sum(row["target_delta_p"] > 0 for row in valid)
    full = n == len(cohort) and len([row for row in comparisons if row["arm"] == arm]) == len(cohort)
    p = float(sum(math.comb(n, k) for k in range(wins, n+1)) / 2**n) if n else None
    return {"arm": arm, "networks_valid": n, "networks_total": len(cohort),
            "aggregate_scope": "full_declared_cohort" if full else "valid_only_descriptive_if_incomplete",
            "mean_target_minus_random_mean": mean, "sd_target_minus_random_mean": sd,
            "bootstrap_seed": 20261005, "bootstrap_replicates": 10000,
            "bootstrap_ci95": ci, "wins_over_random_mean": wins,
            "positive_physical_deltas": positive, "exact_one_sided_sign_p": p,
            "declared_criterion_met": bool(full and mean is not None and mean > .01 and
                ci[0] is not None and ci[0] > 0 and wins >= 12 and positive >= 13)}


def check_aggregate(actual: dict, expected: dict) -> None:
    for key, value in expected.items():
        if key == "bootstrap_ci95":
            for j in range(2):
                same(actual[key][j], value[j], f"{expected['arm']}/{key}/{j}")
        else:
            same(actual[key], value, f"{expected['arm']}/{key}")


def check_comparisons(actual_rows: list[dict], expected_rows: list[dict], label: str) -> None:
    actual = {(row["trajectory_id"], row["arm"]): row for row in actual_rows}
    expected = {(row["trajectory_id"], row["arm"]): row for row in expected_rows}
    if len(actual) != len(actual_rows) or set(actual) != set(expected):
        raise ValueError(f"Comparison identity mismatch: {label}")
    fields = ("target_design_id", "target_valid", "random_valid", "random_total",
              "comparison_complete", "target_delta_p", "random_mean", "random_sd",
              "random_median", "count_random_strictly_below", "count_random_greater_equal",
              "random_rank_tail_p", "target_minus_random_mean")
    for key, row in expected.items():
        for field in fields:
            same(actual[key].get(field), row.get(field), f"{label}/{key}/{field}")
        stored_random = actual[key]["random_deltas"]
        if len(stored_random) != len(row["random_deltas"]):
            raise ValueError(f"Random count mismatch: {label}/{key}")
        for j, value in enumerate(row["random_deltas"]):
            same(stored_random[j], value, f"{label}/{key}/random/{j}")


def comparisons_for(conditions: list[dict], scores: dict, design_valid: dict,
                    baseline_valid: dict, cohort: list[int], arms: list[str]) -> tuple[list[dict], int]:
    by_network = defaultdict(list)
    for row in conditions:
        by_network[int(row["trajectory_id"])].append(row)
    if set(cohort) - set(by_network):
        raise ValueError("Missing declared cohort network")
    comparisons = []
    conditions_valid = 0
    for index, rows in by_network.items():
        base = next(row for row in rows if row["arm"] == "baseline")
        base_id = base["design_id"]
        base_ok = bool(design_valid[base_id] and baseline_valid[index])
        for row in rows:
            conditions_valid += bool(design_valid[row["design_id"]] and baseline_valid[index])
        if index not in cohort:
            continue
        controls = sorted((row for row in rows if row["arm"] == "random"),
                          key=lambda row: row["trial"])
        if len(controls) != 20 or [row["trial"] for row in controls] != list(range(20)):
            raise ValueError(f"Random matrix changed: {index}")
        random_deltas = [scores[row["design_id"]]-scores[base_id] for row in controls
                         if bool(design_valid[row["design_id"]] and baseline_valid[index])]
        random_mean, random_sd, random_median = stats(random_deltas)
        for arm in arms:
            target = next(row for row in rows if row["arm"] == arm)
            did = target["design_id"]
            target_valid = bool(design_valid[did] and baseline_valid[index])
            delta = scores[did]-scores[base_id] if target_valid else None
            complete = bool(target_valid and len(random_deltas)==20)
            below = sum(x < delta for x in random_deltas) if delta is not None else None
            ge = sum(x >= delta for x in random_deltas) if delta is not None else None
            comparisons.append({"trajectory_id": index, "arm": arm,
                "target_design_id": did, "target_valid": target_valid,
                "random_valid": len(random_deltas), "random_total": 20,
                "comparison_complete": complete, "target_delta_p": delta,
                "random_mean": random_mean, "random_sd": random_sd,
                "random_median": random_median, "random_deltas": random_deltas,
                "count_random_strictly_below": below, "count_random_greater_equal": ge,
                "random_rank_tail_p": (1+ge)/21 if complete else None,
                "target_minus_random_mean": delta-random_mean if complete else None})
    return comparisons, conditions_valid


def check_condition_rows(path: Path, conditions: list[dict], scores: dict,
                         design_valid: dict, baseline_valid: dict) -> None:
    rows = rows_csv(path)
    if len(rows) != len(conditions):
        raise ValueError(f"Physical-result row count changed: {path}")
    for stored, frozen in zip(rows, conditions):
        for field in ("source", "trajectory_id", "arm", "trial", "design_id"):
            same(stored[field], str(frozen[field]), f"{path.name}/{field}")
        if ast.literal_eval(stored["pairs"]) != frozen["pairs"]:
            raise ValueError(f"{path.name}: stored pair set differs from frozen condition")
        index, did = int(frozen["trajectory_id"]), frozen["design_id"]
        valid = bool(design_valid[did] and baseline_valid[index])
        same(stored["valid"].lower()=="true", valid, f"{path.name}/{did}/valid")
        if valid:
            same(float(stored[PRIMARY]), scores[did], f"{path.name}/{did}/primary")
            base = next(row["design_id"] for row in conditions if row["trajectory_id"]==index
                        and row["arm"]=="baseline")
            same(float(stored[f"delta_{PRIMARY}"]), scores[did]-scores[base],
                 f"{path.name}/{did}/delta")


def main() -> None:
    white_ready, broad_summary, white_summary = complete_gate()
    if OUTPUT.exists():
        raise FileExistsError(f"Independent audit already exists: {OUTPUT}")
    broad_protocol, broad_frozen = read(BROAD/"protocol.json"), read(BROAD/"frozen_designs.json")
    broad_batch = read(BROAD/"run_batch.json")
    broad_complete = read(BROAD/"run_complete.json")
    if broad_complete["designs_total"] != 389 or \
       broad_complete["designs_valid"] != broad_summary["designs_valid"]:
        raise ValueError("Broad run-complete ledger differs from collected batch")
    if broad_summary["protocol_sha256"] != sha(BROAD/"protocol.json") or \
       broad_summary["frozen_designs_sha256"] != sha(BROAD/"frozen_designs.json") or \
       broad_batch["frozen_designs_sha256"] != sha(BROAD/"frozen_designs.json"):
        raise ValueError("Broad summary/frozen identity changed")
    audit_hashes = {}
    for path in (BROAD/"protocol.json", BROAD/"frozen_designs.json", BROAD/"run_batch.json",
                 BROAD/"run_complete.json",
                 BROAD/"summary.json", BROAD/"physical_results.csv", BROAD/"arm_comparisons.csv",
                 BROAD/"baseline_replay.json"):
        audit_hashes[str(path.relative_to(ROOT))] = sha(path)
    if broad_summary["physical_results_sha256"] != sha(BROAD/"physical_results.csv") or \
       broad_summary["arm_comparisons_sha256"] != sha(BROAD/"arm_comparisons.csv"):
        raise ValueError("Broad collected table hash changed")
    sides = broad_batch["fixed_side_indices"]
    if set(map(int,sides)) != set(broad_protocol["cohort_ids"]+broad_protocol["ancillary_ids"]):
        raise ValueError("Broad fixed side matrix changed")
    broad_scores, broad_reports = audit_designs(BROAD,broad_frozen["designs"],sides,389,audit_hashes)
    broad_design_map = {row["design_id"]:row for row in broad_frozen["designs"]}
    if len(broad_frozen["conditions"]) != 402:
        raise ValueError("Broad frozen condition count changed")
    for condition in broad_frozen["conditions"]:
        design = broad_design_map[condition["design_id"]]
        if condition["trajectory_id"] != design["trajectory_id"] or \
           sorted(tuple(pair) for pair in condition["pairs"]) != sorted(
               tuple(change["pair"]) for change in design["changes"]):
            raise ValueError(f"Broad condition/design mismatch: {condition['design_id']}")
    broad_results = {row["design_id"]:read(BROAD/"runs"/row["design_id"]/"result.json")
                     for row in broad_frozen["designs"]}
    broad_valid = {did:bool(row.get("valid")) for did,row in broad_results.items()}
    baseline = read(BROAD/"baseline_replay.json")
    baseline_valid = {int(row["trajectory_id"]):bool(row["valid"]) for row in baseline}
    if len(baseline_valid)!=17:
        raise ValueError("Baseline replay matrix changed")
    comparisons, condition_valid = comparisons_for(broad_frozen["conditions"],broad_scores,
        broad_valid,baseline_valid,broad_protocol["cohort_ids"],broad_protocol["arms"])
    if len(comparisons) != 16*4 or len(broad_summary["arms"]) != 4 or \
       [row["arm"] for row in broad_summary["arms"]] != broad_protocol["arms"]:
        raise ValueError("Broad arm comparison identity changed")
    check_comparisons(broad_summary["comparisons"],comparisons,"broad")
    arms = [aggregate(arm,comparisons,broad_protocol["cohort_ids"]) for arm in broad_protocol["arms"]]
    for arm,stored in zip(arms,broad_summary["arms"]):
        check_aggregate(stored,arm)
    same(broad_summary["designs_valid"],sum(broad_valid.values()),"broad/designs_valid")
    same(broad_summary["conditions_valid"],condition_valid,"broad/conditions_valid")
    check_condition_rows(BROAD/"physical_results.csv",broad_frozen["conditions"],
                         broad_scores,broad_valid,baseline_valid)
    outcome={"designs_total":389,"designs_with_saved_trajectory":len(broad_scores),
             "designs_valid":sum(broad_valid.values()),"conditions_total":402,
             "conditions_valid":condition_valid,"arms":arms,"design_audits":broad_reports}
    if white_ready:
        white_protocol,white_frozen,white_batch=(read(WHITE/name) for name in
            ("protocol.json","frozen_designs.json","run_batch.json"))
        white_complete=read(WHITE/"run_complete.json")
        if white_complete["designs_total"]!=8 or \
           white_complete["designs_valid"]!=white_summary["new_designs_valid"]:
            raise ValueError("Whitened run-complete ledger differs from collected batch")
        for path in (WHITE/"protocol.json",WHITE/"frozen_designs.json",WHITE/"run_batch.json",
                     WHITE/"run_complete.json",
                     WHITE/"summary.json",WHITE/"physical_results.csv",WHITE/"arm_comparisons.csv"):
            audit_hashes[str(path.relative_to(ROOT))]=sha(path)
        if white_summary["broad_summary_sha256"]!=sha(BROAD/"summary.json") or \
           white_summary["broad_physical_results_sha256"]!=sha(BROAD/"physical_results.csv") or \
           white_summary["physical_results_sha256"]!=sha(WHITE/"physical_results.csv") or \
           white_summary["arm_comparisons_sha256"]!=sha(WHITE/"arm_comparisons.csv") or \
           white_batch["frozen_designs_sha256"]!=sha(WHITE/"frozen_designs.json"):
            raise ValueError("Whitened collection/frozen identity changed")
        new_scores,new_reports=audit_designs(WHITE,white_frozen["designs"],sides,8,audit_hashes)
        new_design_map = {row["design_id"]:row for row in white_frozen["designs"]}
        for condition in white_frozen["conditions"]:
            mapping = broad_design_map if condition["origin"] == "broad" else new_design_map
            design = mapping[condition["design_id"]]
            if condition["trajectory_id"] != design["trajectory_id"] or \
               sorted(tuple(pair) for pair in condition["pairs"]) != sorted(
                   tuple(change["pair"]) for change in design["changes"]):
                raise ValueError(f"Whitened condition/design mismatch: {condition['design_id']}")
        white_results={row["design_id"]:read(WHITE/"runs"/row["design_id"]/"result.json")
                       for row in white_frozen["designs"]}
        all_scores={**broad_scores,**new_scores}
        all_valid={**broad_valid,**{did:bool(row.get("valid")) for did,row in white_results.items()}}
        controls=[row for row in broad_frozen["conditions"] if row["trajectory_id"] in
                  white_protocol["cohort_ids"] and row["arm"] in ("baseline","random")]
        targets=white_frozen["conditions"]
        if len(controls)!=336 or len(targets)!=16 or \
           any(row["arm"]!=white_protocol["primary_arm"] for row in targets):
            raise ValueError("Whitened condition identity changed")
        combined=controls+targets
        white_comparisons,white_valid=comparisons_for(combined,all_scores,all_valid,
            baseline_valid,white_protocol["cohort_ids"],white_protocol["arms"])
        check_comparisons(white_summary["comparisons"],white_comparisons,"whitened")
        white_arm=aggregate(white_protocol["primary_arm"],white_comparisons,white_protocol["cohort_ids"])
        if len(white_summary["arms"])!=1 or len(white_comparisons)!=16:
            raise ValueError("Whitened arm comparison identity changed")
        check_aggregate(white_summary["arms"][0],white_arm)
        same(white_summary["new_designs_valid"],sum(bool(r.get("valid")) for r in white_results.values()),
             "whitened/new_designs_valid")
        same(white_summary["conditions_valid"],white_valid,"whitened/conditions_valid")
        check_condition_rows(WHITE/"physical_results.csv",combined,all_scores,all_valid,baseline_valid)
        outcome["whitened"]={"new_designs_total":8,"new_designs_with_saved_trajectory":len(new_scores),
            "conditions_total":352,"conditions_valid":white_valid,"arm":white_arm,
            "design_audits":new_reports}
    output={"status":"independently_audited", "estimator":"centered OLS frames30..499; fixed original side IDs; each trajectory own frame0 boundary dimensions",
            "audited_input_sha256":audit_hashes,"broad":outcome}
    OUTPUT.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"audit_path":str(OUTPUT),"audit_sha256":sha(OUTPUT),
                      "broad_designs":len(broad_reports),"whitened_included":white_ready},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
