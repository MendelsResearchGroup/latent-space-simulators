"""Audit exhaustive designs and compare both geometry-audited parent studies."""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_matched_inter_exhaust_v1"
FIXED = ROOT / "notebooks/results/ae40_matched_inter_iterative_v1"
RERANK = ROOT / "notebooks/results/ae40_matched_inter_rerank10_v1"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
from common import sha, dump, load_module  # noqa: E402

geometry_module = load_module("exhaust_trajectory_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def read_parent(protocol, prefix, directory, effects_name, effects_key, protocol_effects_key, total):
    paths = {f"{prefix}_global_freeze_sha256": "global_freeze.json",
             f"{prefix}_frozen_designs_sha256": "frozen_designs.json",
             f"{prefix}_physical_completion_sha256": "physical_completion.json",
             protocol_effects_key: effects_name}
    for key, name in paths.items():
        if sha(directory / name) != protocol[key]:
            raise ValueError(f"Pinned {prefix} {name} changed")
    done = json.loads((directory / "physical_completion.json").read_text())
    if done["status"] != "collected_all_declared_conditions" or \
       done["global_freeze_sha256"] != sha(directory / "global_freeze.json") or \
       done["frozen_designs_sha256"] != sha(directory / "frozen_designs.json") or \
       done[effects_key] != sha(directory / effects_name) or done["conditions_total"] != total:
        raise ValueError(f"{prefix} completion/effects linkage invalid")
    with (directory / effects_name).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != total:
        raise ValueError(f"{prefix} effects matrix incomplete")
    return {(int(r["trajectory_id"]), int(r["step"]), r["kind"], int(r["trial"])): r for r in rows}


def outcome(c):
    if not c["feasible"]:
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": c["infeasible_reason"]}
    path = OUT / "runs" / c["condition_id"] / "result.json"
    if not path.exists():
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": "Missing physical result"}
    result = json.loads(path.read_text())
    if result["design_id"] != c["condition_id"]:
        raise ValueError(f"Wrong physical result ID: {c['condition_id']}")
    physical = bool(result["valid"])
    audit = geometry_module.geometry({**c, "design_id": c["condition_id"]}) if physical else {
        "geometry_valid": False, "geometry_frames_checked": 0, "geometry_failure": "Physical run failed"}
    return {"valid": bool(physical and audit["geometry_valid"]),
            "physical_valid": physical, "geometry_valid": bool(audit["geometry_valid"]),
            "geometry_frames_checked": audit["geometry_frames_checked"],
            "error": result.get("error") or audit.get("geometry_failure"),
            "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50"),
            "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
            "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
            "boundary_fit_total_frames": result.get("boundary_fit_total_frames")}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def med(values):
    values = list(values)
    return statistics.median(values) if values else None


def main():
    torch.set_num_threads(1)
    protocol = json.loads((CODE / "protocol.json").read_text())
    fixed = read_parent(protocol, "fixed_iterative", FIXED, "iterative_effects.csv",
                        "iterative_effects_sha256", "fixed_iterative_effects_sha256", 1320)
    rerank = read_parent(protocol, "rerank", RERANK, "rerank_effects.csv",
                         "rerank_effects_sha256", "rerank_effects_sha256", 880)
    if not (OUT / "global_freeze.json").exists():
        dump(OUT / "upstream_failure.json", {"status": "no_global_freeze", "conditions_planned": 880})
        return
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    conditions = frozen["conditions"]
    protocol_hash = sha(CODE / "protocol.json")
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != protocol_hash or frozen["protocol_sha256"] != protocol_hash or \
       len(conditions) != 880 or len({c["condition_id"] for c in conditions}) != 880:
        raise ValueError("Incomplete or changed exhaustive global freeze")
    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(outcome, conditions))
    rows = []
    for c, measured in zip(conditions, outcomes):
        index, endpoint = c["trajectory_id"], c["endpoint"]
        if index not in range(80, 120) or endpoint not in ("step40", "terminal"):
            raise ValueError("Unexpected source/endpoint")
        old = fixed[(index, 40, "top", -1)]
        prior = rerank[(index, 40, "top", -1)]
        base_p = float(old["baseline_p_boundary_fit_10_50"])
        compare = endpoint == "step40" and c["kind"] == "top"
        fixed_valid = compare and old["valid"] == "True"
        rerank_valid = compare and prior["valid"] == "True"
        fixed_p = float(old["p_boundary_fit_10_50"]) if fixed_valid else None
        rerank_p = float(prior["p_boundary_fit_10_50"]) if rerank_valid else None
        valid, p = measured["valid"], measured.get("p_boundary_fit_10_50")
        rows.append({"condition_id": c["condition_id"], "trajectory_id": index,
                     "endpoint": endpoint, "actual_step": c["actual_step"],
                     "attempt_count": c["attempt_count"], "kind": c["kind"], "trial": c["trial"],
                     "feasible": c["feasible"], "infeasible_reason": c["infeasible_reason"],
                     "valid": valid, "physical_valid": measured["physical_valid"],
                     "geometry_valid": measured["geometry_valid"],
                     "geometry_frames_checked": measured["geometry_frames_checked"], "error": measured["error"],
                     "p_boundary_fit_10_50": p, "baseline_p_boundary_fit_10_50": base_p,
                     "delta_p": p - base_p if valid else None,
                     "fixed_support_valid": fixed_valid, "fixed_support_p": fixed_p,
                     "delta_p_vs_fixed_support": p - fixed_p if valid and fixed_valid else None,
                     "rerank10_valid": rerank_valid, "rerank10_p": rerank_p,
                     "delta_p_vs_rerank10": p - rerank_p if valid and rerank_valid else None,
                     "distinct_moved_count": c["distinct_moved_count"],
                     "groups_retired": c["groups_retired"], "nodes_visited_count": c["nodes_visited_count"],
                     "path_budget_fraction_mean_rest": c["path_budget_fraction_mean_rest"],
                     "achieved_max_fraction_mean_rest": c["achieved_max_fraction_mean_rest"],
                     "achieved_l2_fraction_mean_rest": c["achieved_l2_fraction_mean_rest"],
                     "retirement_reason_counts": c["retirement_reason_counts"],
                     "termination": c["termination"], "terminal_before_40": c["terminal_before_40"],
                     "conditional_ae_q": c["conditional_ae_q"],
                     "frames_valid": measured.get("frames_valid"), "frames_total": measured.get("frames_total"),
                     "boundary_fit_valid_frames": measured.get("boundary_fit_valid_frames"),
                     "boundary_fit_total_frames": measured.get("boundary_fit_total_frames")})
    write_csv(OUT / "exhaust_effects.csv", rows)
    comparisons, summaries, adjacent = [], [], []
    for endpoint in ("step40", "terminal"):
        group = [r for r in rows if r["endpoint"] == endpoint]
        guided = [r for r in group if r["kind"] == "top"]
        if len(group) != 440 or len(guided) != 40:
            raise ValueError(f"Incomplete endpoint matrix: {endpoint}")
        for index in range(80, 120):
            top = next(r for r in guided if r["trajectory_id"] == index)
            controls = [r for r in group if r["trajectory_id"] == index and r["kind"] == "random"]
            if len(controls) != 10 or {r["trial"] for r in controls} != set(range(10)):
                raise ValueError("Incomplete ten-control matrix")
            complete = top["valid"] and all(r["valid"] for r in controls)
            control_median = med(r["delta_p"] for r in controls) if complete else None
            comparisons.append({"trajectory_id": index, "endpoint": endpoint,
                                "guided_valid": top["valid"], "controls_valid": sum(r["valid"] for r in controls),
                                "controls_total": 10, "comparison_valid": complete,
                                "guided_below_control_median": top["delta_p"] < control_median if complete else None,
                                "guided_delta_p": top["delta_p"], "control_median_delta_p": control_median})
        fixed_pairs = [r for r in guided if r["valid"] and r["fixed_support_valid"]]
        rerank_pairs = [r for r in guided if r["valid"] and r["rerank10_valid"]]
        summaries.append({"endpoint": endpoint, "guided_valid": sum(r["valid"] for r in guided),
                          "guided_total": 40, "guided_feasible": sum(r["feasible"] for r in guided),
                          "guided_reduces_p": sum(r["valid"] and r["delta_p"] < 0 for r in guided),
                          "guided_median_delta_p": med(r["delta_p"] for r in guided if r["valid"]),
                          "guided_new_negative": sum(r["valid"] and r["baseline_p_boundary_fit_10_50"] > 0 and
                                                      r["p_boundary_fit_10_50"] < 0 for r in guided),
                          "fixed_support_pairs_valid": len(fixed_pairs),
                          "better_than_fixed_support": sum(r["delta_p_vs_fixed_support"] < 0 for r in fixed_pairs),
                          "median_delta_p_vs_fixed_support": med(r["delta_p_vs_fixed_support"] for r in fixed_pairs),
                          "rerank10_pairs_valid": len(rerank_pairs),
                          "better_than_rerank10": sum(r["delta_p_vs_rerank10"] < 0 for r in rerank_pairs),
                          "median_delta_p_vs_rerank10": med(r["delta_p_vs_rerank10"] for r in rerank_pairs),
                          "controls_valid": sum(r["valid"] for r in group if r["kind"] == "random"),
                          "controls_total": 400,
                          "complete_ten_control_comparisons": sum(r["comparison_valid"] for r in comparisons
                                                                  if r["endpoint"] == endpoint),
                          "guided_beats_control_median": sum(r["guided_below_control_median"] is True
                                                              for r in comparisons if r["endpoint"] == endpoint),
                          "exhausted": sum(r["termination"] == "exhausted" for r in guided),
                          "budget_limited": sum(r["termination"] == "budget_limited" for r in guided),
                          "terminal_before_40": sum(r["terminal_before_40"] for r in guided),
                          "median_actual_step": med(r["actual_step"] for r in guided),
                          "median_attempt_count": med(r["attempt_count"] for r in guided),
                          "median_groups_retired": med(r["groups_retired"] for r in guided),
                          "median_nodes_visited_count": med(r["nodes_visited_count"] for r in guided),
                          "median_distinct_moved_count": med(r["distinct_moved_count"] for r in guided),
                          "median_path_budget_fraction_mean_rest": med(
                              r["path_budget_fraction_mean_rest"] for r in guided),
                          "median_achieved_max_fraction_mean_rest": med(
                              r["achieved_max_fraction_mean_rest"] for r in guided),
                          "median_achieved_l2_fraction_mean_rest": med(
                              r["achieved_l2_fraction_mean_rest"] for r in guided)})
    for index in range(80, 120):
        before = next(r for r in rows if r["trajectory_id"] == index and r["endpoint"] == "step40" and r["kind"] == "top")
        after = next(r for r in rows if r["trajectory_id"] == index and r["endpoint"] == "terminal" and r["kind"] == "top")
        valid = before["valid"] and after["valid"]
        adjacent.append({"trajectory_id": index, "pair_valid": valid,
                         "delta_p_terminal_minus_step40": after["p_boundary_fit_10_50"] - before["p_boundary_fit_10_50"]
                         if valid else None,
                         "p_decreased_terminal": after["p_boundary_fit_10_50"] < before["p_boundary_fit_10_50"]
                         if valid else None})
    write_csv(OUT / "ten_control_comparison.csv", comparisons)
    write_csv(OUT / "adjacent_terminal.csv", adjacent)
    for summary in summaries:
        terminal = summary["endpoint"] == "terminal"
        summary["adjacent_pairs_valid"] = sum(r["pair_valid"] for r in adjacent) if terminal else None
        summary["terminal_better_than_step40"] = sum(r["p_decreased_terminal"] is True for r in adjacent) if terminal else None
        summary["median_delta_p_terminal_minus_step40"] = med(r["delta_p_terminal_minus_step40"]
                                                            for r in adjacent if r["pair_valid"]) if terminal else None
    write_csv(OUT / "endpoint_summary.csv", summaries)
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    jobs = {}
    for index in range(80, 120):
        path = OUT / f"run_complete_{index:05d}.json"
        if path.exists():
            complete = json.loads(path.read_text())
            if complete["global_freeze_sha256"] != sha(OUT / "global_freeze.json") or \
               complete["job_id"] != ledger["jobs"][f"physical_{index}"]:
                raise ValueError(f"Physical job/freeze mismatch: {index}")
            jobs[str(index)] = complete["job_id"]
        else:
            jobs[str(index)] = None
    dump(OUT / "physical_completion.json", {"status": "collected_all_declared_conditions",
         "global_freeze_sha256": sha(OUT / "global_freeze.json"),
         "frozen_designs_sha256": sha(frozen_path),
         "fixed_iterative_physical_completion_sha256": sha(FIXED / "physical_completion.json"),
         "fixed_iterative_effects_sha256": sha(FIXED / "iterative_effects.csv"),
         "rerank_physical_completion_sha256": sha(RERANK / "physical_completion.json"),
         "rerank_effects_sha256": sha(RERANK / "rerank_effects.csv"),
         "conditions_total": 880, "conditions_feasible": sum(r["feasible"] for r in rows),
         "conditions_valid": sum(r["valid"] for r in rows),
         "exhaust_effects_sha256": sha(OUT / "exhaust_effects.csv"),
         "endpoint_summary_sha256": sha(OUT / "endpoint_summary.csv"),
         "adjacent_sha256": sha(OUT / "adjacent_terminal.csv"), "physical_job_ids": jobs})


if __name__ == "__main__":
    main()
