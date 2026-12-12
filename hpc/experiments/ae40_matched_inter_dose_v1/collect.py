"""Score every predeclared dose and report feasibility and physical denominators."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from common import ROOT, OUT, IDS, DOSES, sha, dump, load_module, check_inputs, verify_freeze, verify_snapshot

sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
prior = load_module("dose_prior_full_trajectory_geometry",
                    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
prior.OUT = OUT


def checked_outcome(condition):
    status = condition["status"]
    if status == "new_infeasible":
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": condition["infeasible_reason"],
                "p_boundary_fit_10_50": None}
    if status in ("reused_baseline", "reused_lambda1"):
        path = ROOT / condition["parent_result_path"]
        curve = ROOT / condition["parent_curve_path"]
        if sha(path) != condition["parent_result_sha256"] or \
           sha(curve) != condition["parent_curve_sha256"]:
            raise ValueError(f"Reused parent physical result changed: {condition['condition_id']}")
        result = json.loads(path.read_text())
        if result["design_id"] != condition["parent_design_id"] or \
           not result["valid"] or result["curve_sha256"] != condition["parent_curve_sha256"]:
            raise ValueError(f"Reused parent physical identity invalid: {condition['condition_id']}")
        return {"valid": True, "physical_valid": True, "geometry_valid": True,
                "geometry_frames_checked": 51, "error": None,
                "p_boundary_fit_10_50": result["p_boundary_fit_10_50"],
                "frames_valid": result["frames_valid"], "frames_total": result["frames_total"],
                "boundary_fit_valid_frames": result["boundary_fit_valid_frames"],
                "boundary_fit_total_frames": result["boundary_fit_total_frames"]}
    path = OUT / "runs" / condition["condition_id"] / "result.json"
    if not path.exists():
        return {"valid": False, "physical_valid": False, "geometry_valid": False,
                "geometry_frames_checked": 0, "error": "Missing new physical result",
                "p_boundary_fit_10_50": None}
    result = json.loads(path.read_text())
    if result["design_id"] != condition["condition_id"]:
        raise ValueError(f"Wrong physical result ID: {condition['condition_id']}")
    physical_valid = bool(result.get("valid"))
    audit = prior.geometry({**condition, "design_id": condition["condition_id"]}) if physical_valid else {
        "geometry_valid": False, "geometry_failure": "Physical run failed", "geometry_frames_checked": 0}
    return {"valid": bool(physical_valid and audit["geometry_valid"]),
            "physical_valid": physical_valid, "geometry_valid": audit["geometry_valid"],
            "geometry_frames_checked": audit["geometry_frames_checked"],
            "error": result.get("error") or audit.get("geometry_failure"),
            "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50"),
            "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
            "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
            "boundary_fit_total_frames": result.get("boundary_fit_total_frames")}


def main():
    torch.set_num_threads(1)
    check_inputs()
    verify_snapshot()
    if not (OUT / "global_freeze.json").exists():
        dump(OUT / "upstream_failure.json", {"status": "no_global_freeze",
             "planned_logical_conditions": 3560, "new_physics_authorized": False})
        return
    frozen, receipt = verify_freeze()
    rows = []
    baselines = {}
    lambda1 = {}
    for condition in frozen["conditions"]:
        if condition["status"] == "reused_baseline":
            baselines[condition["trajectory_id"]] = checked_outcome(condition)
        elif condition["status"] == "reused_lambda1" and condition["kind"] == "top":
            lambda1[condition["trajectory_id"]] = checked_outcome(condition)
    if set(baselines) != set(IDS) or set(lambda1) != set(IDS) or \
       not all(row["valid"] for row in baselines.values()) or \
       not all(row["valid"] for row in lambda1.values()):
        raise ValueError("Pinned parent baselines or guided λ=1 results incomplete")
    for condition in frozen["conditions"]:
        outcome = checked_outcome(condition)
        index = condition["trajectory_id"]
        baseline_p = baselines[index]["p_boundary_fit_10_50"]
        p = outcome["p_boundary_fit_10_50"]
        valid = bool(outcome["valid"] and baselines[index]["valid"])
        rows.append({"condition_id": condition["condition_id"], "trajectory_id": index,
                     "dose": condition["dose"], "kind": condition["kind"],
                     "trial": condition["trial"], "polarity": condition["polarity"],
                     "freeze_status": condition["status"], "feasible": condition["feasible"],
                     "infeasible_reason": condition["infeasible_reason"],
                     "valid": valid, "physical_valid": outcome["physical_valid"],
                     "geometry_valid": outcome["geometry_valid"],
                     "geometry_frames_checked": outcome["geometry_frames_checked"],
                     "error": outcome["error"], "p_boundary_fit_10_50": p,
                     "baseline_p_boundary_fit_10_50": baseline_p,
                     "delta_p": float(p - baseline_p) if valid else None,
                     "further_reduction_vs_lambda1":
                         bool(p < lambda1[index]["p_boundary_fit_10_50"]) if valid and
                         condition["kind"] == "top" and condition["dose"] != 0 else None,
                     "conditional_ae_delta_q": condition.get("conditional_ae_delta_q"),
                     "frames_valid": outcome.get("frames_valid"), "frames_total": outcome.get("frames_total"),
                     "boundary_fit_valid_frames": outcome.get("boundary_fit_valid_frames"),
                     "boundary_fit_total_frames": outcome.get("boundary_fit_total_frames")})
    table = pd.DataFrame(rows)
    if len(table) != 3560:
        raise ValueError("Collected condition matrix is incomplete")
    table.to_csv(OUT / "dose_effects.csv", index=False)
    comparisons, adjacent, summaries = [], [], []
    for dose in DOSES:
        group = table[table.dose.eq(dose)]
        guided = group[group.kind.eq("top")]
        controls = group[group.kind.eq("random")]
        if len(guided) != 40 or len(controls) != 400:
            raise ValueError(f"Wrong dose denominator {dose}")
        for index in IDS:
            top = guided[guided.trajectory_id.eq(index)].iloc[0]
            control = controls[controls.trajectory_id.eq(index)]
            all_controls_valid = bool(len(control) == 10 and control.valid.all())
            compare_valid = bool(top.valid and all_controls_valid)
            median = float(control.delta_p.median()) if all_controls_valid else None
            comparisons.append({"trajectory_id": index, "dose": dose,
                                "guided_valid": bool(top.valid),
                                "controls_valid": int(control.valid.sum()), "controls_total": 10,
                                "comparison_valid": compare_valid,
                                "guided_delta_p": float(top.delta_p) if top.valid else None,
                                "control_median_delta_p": median,
                                "guided_below_control_median": bool(top.delta_p < median)
                                if compare_valid else None})
        originally_positive = guided[guided.baseline_p_boundary_fit_10_50.gt(0)]
        paired = guided[guided.valid] if dose != 1 else guided.iloc[0:0]
        summaries.append({"dose": dose, "guided_feasible": int(guided.feasible.sum()),
                          "guided_total": 40, "controls_feasible": int(controls.feasible.sum()),
                          "controls_total": 400, "guided_valid": int(guided.valid.sum()),
                          "guided_reduces_p": int((guided.valid & guided.delta_p.lt(0)).sum()),
                          "guided_median_delta_p": float(guided.loc[guided.valid, "delta_p"].median())
                          if guided.valid.any() else None,
                          "further_vs_lambda1_valid": len(paired),
                          "further_vs_lambda1_success": int(paired.further_reduction_vs_lambda1.sum())
                          if len(paired) else 0,
                          "paired_median_delta_p_vs_lambda1": float(np.median([
                              row.p_boundary_fit_10_50 -
                              lambda1[int(row.trajectory_id)]["p_boundary_fit_10_50"]
                              for row in paired.itertuples()])) if len(paired) else None,
                          "paired_lambda1_median_delta_p": float(np.median([
                              lambda1[int(row.trajectory_id)]["p_boundary_fit_10_50"] -
                              row.baseline_p_boundary_fit_10_50
                              for row in paired.itertuples()])) if len(paired) else None,
                          "original_positive_total": len(originally_positive),
                          "original_positive_guided_valid": int(originally_positive.valid.sum()),
                          "new_negative_success": int((originally_positive.valid &
                                                       originally_positive.p_boundary_fit_10_50.lt(0)).sum()),
                          "controls_valid": int(controls.valid.sum()),
                          "full_control_comparisons_valid": sum(row["comparison_valid"] for row in comparisons
                                                                if row["dose"] == dose),
                          "guided_beats_full_control_median": sum(row["guided_below_control_median"] is True
                                                                  for row in comparisons if row["dose"] == dose)})
    for previous, current in zip(DOSES[:-1], DOSES[1:]):
        old = table[table.dose.eq(previous) & table.kind.eq("top")].set_index("trajectory_id")
        new = table[table.dose.eq(current) & table.kind.eq("top")].set_index("trajectory_id")
        for index in IDS:
            before = old.loc[index]
            after = new.loc[index]
            valid = bool(before.valid and after.valid)
            adjacent.append({"trajectory_id": index, "previous_dose": previous,
                             "current_dose": current, "pair_valid": valid,
                             "p_decreased": bool(after.p_boundary_fit_10_50 < before.p_boundary_fit_10_50)
                             if valid else None})
    for summary in summaries:
        previous = DOSES[DOSES.index(summary["dose"]) - 1] if summary["dose"] != DOSES[0] else None
        pairs = [row for row in adjacent if row["current_dose"] == summary["dose"]]
        summary["adjacent_previous_dose"] = previous
        summary["adjacent_pair_valid"] = sum(row["pair_valid"] for row in pairs)
        summary["adjacent_p_decreased"] = sum(row["p_decreased"] is True for row in pairs)
    pd.DataFrame(comparisons).to_csv(OUT / "equal_dose_control_comparison.csv", index=False)
    pd.DataFrame(adjacent).to_csv(OUT / "adjacent_dose_monotonicity.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "dose_summary.csv", index=False)
    jobs = {}
    for index in IDS:
        path = OUT / f"run_complete_{index:05d}.json"
        if path.exists():
            batch = json.loads(path.read_text())
            if batch["global_freeze_sha256"] != sha(OUT / "global_freeze.json"):
                raise ValueError(f"Physical batch used different global freeze {index}")
            jobs[str(index)] = batch["job_id"]
        else:
            jobs[str(index)] = None
    completion = {"status": "collected_all_planned_conditions",
                  "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
                  "global_freeze_sha256": sha(OUT / "global_freeze.json"),
                  "status_counts": receipt["status_counts"],
                  "logical_conditions_total": 3560,
                  "new_physics_valid": int(table[table.freeze_status.eq("new_feasible")].valid.sum()),
                  "new_physics_feasible": receipt["status_counts"]["new_feasible"],
                  "new_physics_planned": 3080,
                  "baselines_reused_valid": int(table[table.kind.eq("baseline")].valid.sum()),
                  "lambda1_reused_valid": int(table[table.freeze_status.eq("reused_lambda1")].valid.sum()),
                  "dose_summary_sha256": sha(OUT / "dose_summary.csv"),
                  "dose_effects_sha256": sha(OUT / "dose_effects.csv"),
                  "physical_job_ids": jobs}
    dump(OUT / "physical_completion.json", completion)
    print(json.dumps(completion, indent=2), flush=True)


if __name__ == "__main__":
    main()
