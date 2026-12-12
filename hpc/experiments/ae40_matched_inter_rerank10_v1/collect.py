"""Collect reranked endpoints with full geometry and frozen parent comparisons."""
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
OUT = ROOT / "notebooks/results/ae40_matched_inter_rerank10_v1"
PARENT = ROOT / "notebooks/results/ae40_matched_inter_iterative_v1"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
from common import sha, dump, load_module  # noqa: E402

geometry_module = load_module("rerank_full_trajectory_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def read_parent(protocol: dict, dependency: dict) -> dict:
    for key, name in (("parent_iterative_global_freeze_sha256", "global_freeze.json"),
                      ("parent_iterative_frozen_designs_sha256", "frozen_designs.json")):
        if dependency[key] != protocol[key] or sha(PARENT / name) != dependency[key]:
            raise ValueError(f"Pinned parent {name} changed")
    parent_ledger = json.loads((PARENT / "job_ledger.json").read_text())
    if parent_ledger["jobs"]["collector"] != dependency["parent_collector_job_id"]:
        raise ValueError("Expected parent collector job changed")
    completion = json.loads((PARENT / "physical_completion.json").read_text())
    if completion["status"] != "collected_all_declared_conditions" or \
       completion["global_freeze_sha256"] != sha(PARENT / "global_freeze.json") or \
       completion["frozen_designs_sha256"] != sha(PARENT / "frozen_designs.json") or \
       completion["iterative_effects_sha256"] != sha(PARENT / "iterative_effects.csv") or \
       completion["conditions_total"] != 1320:
        raise ValueError("Parent geometry-audited completion is not linked to its freeze/effects")
    with (PARENT / "iterative_effects.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1320:
        raise ValueError("Parent condition matrix incomplete")
    return {(int(r["trajectory_id"]), int(r["step"]), r["kind"], int(r["trial"])): r
            for r in rows}


def outcome(condition: dict) -> dict:
    if not condition["feasible"]:
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": condition["infeasible_reason"]}
    path = OUT / "runs" / condition["condition_id"] / "result.json"
    if not path.exists():
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": "Missing physical result"}
    result = json.loads(path.read_text())
    if result["design_id"] != condition["condition_id"]:
        raise ValueError(f"Wrong result identity: {condition['condition_id']}")
    physical = bool(result["valid"])
    audit = geometry_module.geometry({**condition, "design_id": condition["condition_id"]}) if physical else {
        "geometry_valid": False, "geometry_frames_checked": 0, "geometry_failure": "Physical run failed"}
    return {"valid": bool(physical and audit["geometry_valid"]),
            "physical_valid": physical, "geometry_valid": bool(audit["geometry_valid"]),
            "geometry_frames_checked": audit["geometry_frames_checked"],
            "error": result.get("error") or audit.get("geometry_failure"),
            "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50"),
            "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
            "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
            "boundary_fit_total_frames": result.get("boundary_fit_total_frames")}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.set_num_threads(1)
    protocol = json.loads((CODE / "protocol.json").read_text())
    dependency_path = OUT / "parent_dependency.json"
    parent = read_parent(protocol, json.loads(dependency_path.read_text()))
    if not (OUT / "global_freeze.json").exists():
        dump(OUT / "upstream_failure.json", {"status": "no_global_freeze", "conditions_planned": 880})
        return
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    conditions = frozen["conditions"]
    protocol_hash = sha(CODE / "protocol.json")
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != protocol_hash or \
       frozen["protocol_sha256"] != protocol_hash or len(conditions) != 880 or \
       len({c["condition_id"] for c in conditions}) != 880:
        raise ValueError("Incomplete or changed rerank global freeze")
    # Geometry audits use independent local arrays and read-only frozen paths.
    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(outcome, conditions))
    rows = []
    for condition, measured in zip(conditions, outcomes):
        index, step = condition["trajectory_id"], condition["step"]
        if index not in range(80, 120) or step not in (20, 40):
            raise ValueError("Unexpected condition source/step")
        old = parent[(index, step, condition["kind"], condition["trial"])]
        base_p = float(old["baseline_p_boundary_fit_10_50"])
        old_valid = old["valid"] == "True"
        old_p = float(old["p_boundary_fit_10_50"]) if old_valid else None
        valid = measured["valid"]
        p = measured.get("p_boundary_fit_10_50")
        rows.append({"condition_id": condition["condition_id"], "trajectory_id": index,
                     "step": step, "kind": condition["kind"], "trial": condition["trial"],
                     "feasible": condition["feasible"], "infeasible_reason": condition["infeasible_reason"],
                     "valid": valid, "physical_valid": measured["physical_valid"],
                     "geometry_valid": measured["geometry_valid"],
                     "geometry_frames_checked": measured["geometry_frames_checked"],
                     "error": measured["error"], "p_boundary_fit_10_50": p,
                     "baseline_p_boundary_fit_10_50": base_p,
                     "delta_p": p - base_p if valid else None,
                     "parent_valid": old_valid, "parent_p_boundary_fit_10_50": old_p,
                     "delta_p_vs_fixed_support": p - old_p if valid and old_valid else None,
                     "distinct_moved_count": condition["distinct_moved_count"],
                     "achieved_max_fraction_mean_rest": condition["achieved_max_fraction_mean_rest"],
                     "achieved_l2_fraction_mean_rest": condition["achieved_l2_fraction_mean_rest"],
                     "path_budget_fraction_mean_rest": condition["path_budget_fraction_mean_rest"],
                     "stall_by_block": condition["stall_by_block"],
                     "conditional_ae_q": condition["conditional_ae_q"],
                     "frames_valid": measured.get("frames_valid"), "frames_total": measured.get("frames_total"),
                     "boundary_fit_valid_frames": measured.get("boundary_fit_valid_frames"),
                     "boundary_fit_total_frames": measured.get("boundary_fit_total_frames")})
    write_csv(OUT / "rerank_effects.csv", rows)
    comparisons, summaries, adjacent = [], [], []
    for step in (20, 40):
        group = [r for r in rows if r["step"] == step]
        for index in range(80, 120):
            top = next(r for r in group if r["trajectory_id"] == index and r["kind"] == "top")
            controls = [r for r in group if r["trajectory_id"] == index and r["kind"] == "random"]
            if len(controls) != 10 or {r["trial"] for r in controls} != set(range(10)):
                raise ValueError("Incomplete ten-control matrix")
            complete = top["valid"] and all(c["valid"] for c in controls)
            median = statistics.median(c["delta_p"] for c in controls) if complete else None
            comparisons.append({"trajectory_id": index, "step": step,
                                "guided_valid": top["valid"], "controls_valid": sum(c["valid"] for c in controls),
                                "controls_total": 10, "comparison_valid": complete,
                                "guided_below_control_median": top["delta_p"] < median if complete else None,
                                "guided_delta_p": top["delta_p"], "control_median_delta_p": median})
        guided = [r for r in group if r["kind"] == "top"]
        paired = [r for r in guided if r["valid"] and r["parent_valid"]]
        summaries.append({"step": step, "guided_valid": sum(r["valid"] for r in guided), "guided_total": 40,
                          "guided_feasible": sum(r["feasible"] for r in guided),
                          "guided_reduces_p": sum(r["valid"] and r["delta_p"] < 0 for r in guided),
                          "guided_median_delta_p": statistics.median(r["delta_p"] for r in guided if r["valid"])
                          if any(r["valid"] for r in guided) else None,
                          "guided_new_negative": sum(r["valid"] and r["baseline_p_boundary_fit_10_50"] > 0 and
                                                      r["p_boundary_fit_10_50"] < 0 for r in guided),
                          "paired_fixed_support_valid": len(paired),
                          "rerank_better_than_fixed_support": sum(r["delta_p_vs_fixed_support"] < 0 for r in paired),
                          "paired_median_delta_p_vs_fixed_support": statistics.median(
                              r["delta_p_vs_fixed_support"] for r in paired) if paired else None,
                          "controls_valid": sum(r["valid"] for r in group if r["kind"] == "random"),
                          "controls_total": 400,
                          "complete_ten_control_comparisons": sum(c["comparison_valid"] for c in comparisons
                                                                  if c["step"] == step),
                          "guided_beats_control_median": sum(c["guided_below_control_median"] is True
                                                              for c in comparisons if c["step"] == step),
                          "median_distinct_moved_count": statistics.median(r["distinct_moved_count"] for r in guided),
                          "median_achieved_max_fraction_mean_rest": statistics.median(
                              r["achieved_max_fraction_mean_rest"] for r in guided),
                          "median_achieved_l2_fraction_mean_rest": statistics.median(
                              r["achieved_l2_fraction_mean_rest"] for r in guided),
                          "median_path_budget_fraction_mean_rest": statistics.median(
                              r["path_budget_fraction_mean_rest"] for r in guided)})
    for index in range(80, 120):
        first = next(r for r in rows if r["trajectory_id"] == index and r["step"] == 20 and r["kind"] == "top")
        last = next(r for r in rows if r["trajectory_id"] == index and r["step"] == 40 and r["kind"] == "top")
        valid = first["valid"] and last["valid"]
        adjacent.append({"trajectory_id": index, "pair_valid": valid,
                         "p_decreased_20_to_40": last["p_boundary_fit_10_50"] < first["p_boundary_fit_10_50"]
                         if valid else None})
    write_csv(OUT / "ten_control_comparison.csv", comparisons)
    write_csv(OUT / "adjacent_20_40.csv", adjacent)
    for summary in summaries:
        if summary["step"] == 40:
            summary["adjacent_pair_valid"] = sum(r["pair_valid"] for r in adjacent)
            summary["adjacent_p_decreased"] = sum(r["p_decreased_20_to_40"] is True for r in adjacent)
        else:
            summary["adjacent_pair_valid"] = None
            summary["adjacent_p_decreased"] = None
    write_csv(OUT / "milestone_summary.csv", summaries)
    stages = {str(i): sha(OUT / "stage" / f"network_{i:05d}.json") for i in range(80, 120)}
    support_rows = []
    for index in range(80, 120):
        history = frozen["networks"][str(index)]["support_history"]
        if len(history) != 4:
            raise ValueError(f"Incomplete support history: {index}")
        for event in history:
            support_rows.append({"trajectory_id": index, "start_step": event["start_step"],
                                 "support_count": len(event["support"]),
                                 "previous_overlap": event["previous_overlap"],
                                 "turnover": event["turnover"]})
    write_csv(OUT / "support_turnover.csv", support_rows)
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
         "parent_physical_completion_sha256": sha(PARENT / "physical_completion.json"),
         "parent_iterative_effects_sha256": sha(PARENT / "iterative_effects.csv"),
         "parent_dependency_sha256": sha(dependency_path),
         "conditions_total": 880, "conditions_feasible": sum(r["feasible"] for r in rows),
         "conditions_valid": sum(r["valid"] for r in rows),
         "rerank_effects_sha256": sha(OUT / "rerank_effects.csv"),
         "milestone_summary_sha256": sha(OUT / "milestone_summary.csv"),
         "adjacent_sha256": sha(OUT / "adjacent_20_40.csv"),
         "support_turnover_sha256": sha(OUT / "support_turnover.csv"),
         "stage_sha256": stages, "physical_job_ids": jobs})


if __name__ == "__main__":
    main()
