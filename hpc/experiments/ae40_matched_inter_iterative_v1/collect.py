"""Collect all declared milestones, full-trajectory geometry, and paired evidence."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_matched_inter_iterative_v1"
DOSE_OUT = ROOT / "notebooks/results/ae40_matched_inter_dose_v1"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
from common import sha, dump, load_module  # noqa: E402

geometry_module = load_module("iterative_full_trajectory_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def read_dose() -> dict:
    protocol = json.loads((CODE / "protocol.json").read_text())
    if sha(DOSE_OUT / "dose_effects.csv") != protocol["fixed_dose_effects_sha256"]:
        raise ValueError("Pinned fixed-dose effects changed")
    with (DOSE_OUT / "dose_effects.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3560:
        raise ValueError("Pinned fixed-dose comparison is incomplete")
    return {(int(r["trajectory_id"]), float(r["dose"]), r["kind"], int(r["trial"])): r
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
    if not (OUT / "global_freeze.json").exists():
        dump(OUT / "upstream_failure.json", {"status": "no_global_freeze", "conditions_planned": 1320})
        return
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    protocol_hash = sha(CODE / "protocol.json")
    conditions = frozen["conditions"]
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != protocol_hash or \
       frozen["protocol_sha256"] != protocol_hash or len(conditions) != 1320 or \
       len({c["condition_id"] for c in conditions}) != 1320:
        raise ValueError("Incomplete or changed global freeze")
    dose = read_dose()
    dose_frozen = json.loads((DOSE_OUT / "frozen_designs.json").read_text())
    fixed_designs = {(c["trajectory_id"], float(c["dose"]), c["kind"], c["trial"]): c
                     for c in dose_frozen["conditions"]}
    stages = {i: json.loads((OUT / "stage" / f"network_{i:05d}.json").read_text())
              for i in range(80, 120)}
    rows = []
    for condition in conditions:
        index, step = condition["trajectory_id"], condition["step"]
        if index not in stages or step not in (10, 20, 40):
            raise ValueError("Unexpected condition source/step")
        base = dose[(index, 0.0, "baseline", -1)]
        fixed = dose[(index, {10: 2., 20: 4., 40: 8.}[step], condition["kind"], condition["trial"])]
        fixed_design = fixed_designs[(index, {10: 2., 20: 4., 40: 8.}[step],
                                     condition["kind"], condition["trial"])]
        if base["valid"] != "True":
            raise ValueError(f"Pinned original baseline invalid: {index}")
        measured = outcome(condition)
        valid = measured["valid"]
        p = measured.get("p_boundary_fit_10_50")
        base_p = float(base["p_boundary_fit_10_50"])
        fixed_valid = fixed["valid"] == "True"
        fixed_p = float(fixed["p_boundary_fit_10_50"]) if fixed_valid else None
        rows.append({"condition_id": condition["condition_id"], "trajectory_id": index,
                     "step": step, "kind": condition["kind"], "trial": condition["trial"],
                     "feasible": condition["feasible"], "infeasible_reason": condition["infeasible_reason"],
                     "valid": valid, "physical_valid": measured["physical_valid"],
                     "geometry_valid": measured["geometry_valid"],
                     "geometry_frames_checked": measured["geometry_frames_checked"],
                     "error": measured["error"], "p_boundary_fit_10_50": p,
                     "baseline_p_boundary_fit_10_50": base_p,
                     "delta_p": p - base_p if valid else None,
                     "fixed_dose": {10: 2., 20: 4., 40: 8.}[step],
                     "fixed_valid": fixed_valid, "fixed_p_boundary_fit_10_50": fixed_p,
                     "delta_p_vs_fixed": p - fixed_p if valid and fixed_valid else None,
                     "achieved_max_fraction_mean_rest": condition["achieved_max_fraction_mean_rest"],
                     "fixed_requested_max_fraction_mean_rest": fixed_design["requested_max_fraction_mean_rest"],
                     "fixed_achieved_max_fraction_mean_rest": .05 * {10: 2., 20: 4., 40: 8.}[step]
                     if fixed_valid else None,
                     "stalled": condition["stalled"],
                     "conditional_ae_q": condition["conditional_ae_q"],
                     "frames_valid": measured.get("frames_valid"), "frames_total": measured.get("frames_total"),
                     "boundary_fit_valid_frames": measured.get("boundary_fit_valid_frames"),
                     "boundary_fit_total_frames": measured.get("boundary_fit_total_frames")})
    write_csv(OUT / "iterative_effects.csv", rows)
    comparisons, summaries = [], []
    for step in (10, 20, 40):
        group = [r for r in rows if r["step"] == step]
        for index in range(80, 120):
            top = next(r for r in group if r["trajectory_id"] == index and r["kind"] == "top")
            controls = [r for r in group if r["trajectory_id"] == index and r["kind"] == "random"]
            if len(controls) != 10:
                raise ValueError("Incomplete ten-control matrix")
            complete = top["valid"] and all(c["valid"] for c in controls)
            median = statistics.median(c["delta_p"] for c in controls) if complete else None
            comparisons.append({"trajectory_id": index, "step": step,
                                "guided_valid": top["valid"],
                                "controls_valid": sum(c["valid"] for c in controls),
                                "controls_total": 10, "comparison_valid": complete,
                                "guided_below_control_median": top["delta_p"] < median if complete else None,
                                "guided_delta_p": top["delta_p"], "control_median_delta_p": median})
        guided = [r for r in group if r["kind"] == "top"]
        paired = [r for r in guided if r["valid"] and r["fixed_valid"]]
        summary = {"step": step, "guided_valid": sum(r["valid"] for r in guided), "guided_total": 40,
                   "guided_feasible": sum(r["feasible"] for r in guided),
                   "guided_reduces_p": sum(r["valid"] and r["delta_p"] < 0 for r in guided),
                   "guided_median_delta_p": statistics.median(r["delta_p"] for r in guided if r["valid"])
                   if any(r["valid"] for r in guided) else None,
                   "guided_new_negative": sum(r["valid"] and r["baseline_p_boundary_fit_10_50"] > 0 and
                                               r["p_boundary_fit_10_50"] < 0 for r in guided),
                   "paired_fixed_valid": len(paired),
                   "guided_better_than_fixed": sum(r["delta_p_vs_fixed"] < 0 for r in paired),
                   "paired_median_delta_p_vs_fixed": statistics.median(r["delta_p_vs_fixed"] for r in paired)
                   if paired else None,
                   "controls_valid": sum(r["valid"] for r in group if r["kind"] == "random"),
                   "controls_total": 400,
                   "complete_ten_control_comparisons": sum(c["comparison_valid"] for c in comparisons if c["step"] == step),
                   "guided_beats_control_median": sum(c["guided_below_control_median"] is True
                                                      for c in comparisons if c["step"] == step),
                   "stalled_guided": sum(r["stalled"] for r in guided),
                   "median_achieved_max_fraction_mean_rest": statistics.median(
                       r["achieved_max_fraction_mean_rest"] for r in guided)}
        summaries.append(summary)
    write_csv(OUT / "ten_control_comparison.csv", comparisons)
    write_csv(OUT / "milestone_summary.csv", summaries)
    traces = []
    for index, stage in stages.items():
        for event in stage["trace"]:
            traces.append({"trajectory_id": index, "step": event["step"], "accepted": event["accepted"],
                           "stalled": event["stalled"], "gradient_cosine_initial": event.get("gradient_cosine_initial"),
                           "path_length": event.get("path_length"), "q": event["q"]})
    write_csv(OUT / "gradient_trace.csv", traces)
    jobs = {}
    ledger = json.loads((OUT / "job_ledger.json").read_text())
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
         "frozen_designs_sha256": sha(frozen_path), "dose_effects_sha256": sha(DOSE_OUT / "dose_effects.csv"),
         "conditions_total": 1320, "conditions_feasible": sum(r["feasible"] for r in rows),
         "conditions_valid": sum(r["valid"] for r in rows),
         "iterative_effects_sha256": sha(OUT / "iterative_effects.csv"),
         "milestone_summary_sha256": sha(OUT / "milestone_summary.csv"),
         "gradient_trace_sha256": sha(OUT / "gradient_trace.csv"), "physical_job_ids": jobs})


if __name__ == "__main__":
    main()
