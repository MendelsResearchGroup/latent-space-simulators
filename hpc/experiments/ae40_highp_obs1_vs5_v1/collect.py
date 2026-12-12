"""Audit every one-versus-five arm/endpoint and report paired physical response."""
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
OUT = ROOT / "notebooks/results/ae40_highp_obs1_vs5_v1"
PARENT = ROOT / "notebooks/results/ae40_matched_inter_exhaust_v1"
IDS = (85, 87, 89, 94, 95, 96, 102, 106, 107, 113, 115, 117)
ARMS = ("static1", "early5")
ENDPOINTS = ("sweep5", "terminal")
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
from common import sha, dump, load_module  # noqa: E402

geometry_module = load_module("obs1_vs5_trajectory_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def read_originals(protocol):
    if sha(ROOT / "hpc/experiments/ae40_matched_inter_exhaust_v1/protocol.json") != protocol["parent_protocol_sha256"]:
        raise ValueError("Pinned parent protocol changed")
    for key, name in (("parent_global_freeze_sha256", "global_freeze.json"),
                      ("parent_frozen_designs_sha256", "frozen_designs.json"),
                      ("parent_physical_completion_sha256", "physical_completion.json"),
                      ("parent_effects_sha256", "exhaust_effects.csv")):
        if sha(PARENT / name) != protocol[key]:
            raise ValueError(f"Pinned parent {name} changed")
    done = json.loads((PARENT / "physical_completion.json").read_text())
    if done["status"] != "collected_all_declared_conditions" or \
       done["global_freeze_sha256"] != sha(PARENT / "global_freeze.json") or \
       done["frozen_designs_sha256"] != sha(PARENT / "frozen_designs.json") or \
       done["exhaust_effects_sha256"] != sha(PARENT / "exhaust_effects.csv") or \
       done["conditions_total"] != 880:
        raise ValueError("Parent completion/effects/freeze linkage invalid")
    with (PARENT / "exhaust_effects.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 880:
        raise ValueError("Parent effects matrix incomplete")
    original = {int(r["trajectory_id"]): float(r["baseline_p_boundary_fit_10_50"])
                for r in rows if r["endpoint"] == "terminal" and r["kind"] == "top"}
    if set(IDS) - set(original):
        raise ValueError("Original high-p baselines missing")
    return original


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


def median(values):
    values = list(values)
    return statistics.median(values) if values else None


def main():
    torch.set_num_threads(1)
    protocol = json.loads((CODE / "protocol.json").read_text())
    originals = read_originals(protocol)
    if not (OUT / "global_freeze.json").exists():
        dump(OUT / "upstream_failure.json", {"status": "no_global_freeze", "conditions_planned": 48})
        return
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    conditions = frozen["conditions"]
    protocol_hash = sha(CODE / "protocol.json")
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != protocol_hash or frozen["protocol_sha256"] != protocol_hash or \
       len(conditions) != 48 or len({c["condition_id"] for c in conditions}) != 48:
        raise ValueError("Incomplete or changed one-versus-five freeze")
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(outcome, conditions))
    rows = []
    for c, result in zip(conditions, outcomes):
        index, arm, endpoint = c["trajectory_id"], c["arm"], c["endpoint"]
        if index not in IDS or arm not in ARMS or endpoint not in ENDPOINTS or \
           c["kind"] != "top" or c["trial"] != -1:
            raise ValueError("Unexpected one-versus-five condition")
        valid, p = result["valid"], result.get("p_boundary_fit_10_50")
        original_p = originals[index]
        rows.append({"condition_id": c["condition_id"], "trajectory_id": index,
                     "source": "node_low", "arm": arm, "endpoint": endpoint,
                     "feasible": c["feasible"], "infeasible_reason": c["infeasible_reason"],
                     "valid": valid, "physical_valid": result["physical_valid"],
                     "geometry_valid": result["geometry_valid"],
                     "geometry_frames_checked": result["geometry_frames_checked"], "error": result["error"],
                     "p_boundary_fit_10_50": p, "original_p": original_p,
                     "delta_p_vs_original": p - original_p if valid else None,
                     "q0": c["q0"], "q_gain": c["q_gain"], "node_attempts": c["node_attempts"],
                     "accepted_updates": c["accepted_updates"], "completed_sweeps": c["completed_sweeps"],
                     "termination": c["termination"], "accepted_routes": c["accepted_routes"],
                     "distinct_moved_count": c["distinct_moved_count"],
                     "carried_terminal_before_sweep5": c["carried_terminal_before_sweep5"],
                     "achieved_max_fraction_mean_rest": c["achieved_max_fraction_mean_rest"],
                     "achieved_l2_fraction_mean_rest": c["achieved_l2_fraction_mean_rest"],
                     "path_budget_fraction_mean_rest": c["path_budget_fraction_mean_rest"],
                     "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
                     "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
                     "boundary_fit_total_frames": result.get("boundary_fit_total_frames")})
    write_csv(OUT / "obs1_vs5_effects.csv", rows)
    summaries = []
    for arm in ARMS:
        for endpoint in ENDPOINTS:
            group = [r for r in rows if r["arm"] == arm and r["endpoint"] == endpoint]
            if len(group) != 12:
                raise ValueError("Incomplete arm/endpoint matrix")
            summaries.append({"arm": arm, "endpoint": endpoint,
                              "feasible": sum(r["feasible"] for r in group),
                              "valid": sum(r["valid"] for r in group), "total": 12,
                              "p_lower_than_original": sum(r["valid"] and r["delta_p_vs_original"] < 0 for r in group),
                              "median_delta_p_vs_original": median(r["delta_p_vs_original"] for r in group if r["valid"]),
                              "negative_p": sum(r["valid"] and r["p_boundary_fit_10_50"] < 0 for r in group),
                              "negative_crossings": sum(r["valid"] and r["original_p"] > 0 and
                                                        r["p_boundary_fit_10_50"] < 0 for r in group),
                              "median_node_attempts": median(r["node_attempts"] for r in group),
                              "median_accepted_updates": median(r["accepted_updates"] for r in group),
                              "median_distinct_moved_count": median(r["distinct_moved_count"] for r in group),
                              "median_path_budget_fraction_mean_rest": median(
                                  r["path_budget_fraction_mean_rest"] for r in group)})
    paired_arms, adjacent = [], []
    for index in IDS:
        for endpoint in ENDPOINTS:
            static = next(r for r in rows if r["trajectory_id"] == index and r["arm"] == "static1" and r["endpoint"] == endpoint)
            early = next(r for r in rows if r["trajectory_id"] == index and r["arm"] == "early5" and r["endpoint"] == endpoint)
            valid = static["valid"] and early["valid"]
            paired_arms.append({"trajectory_id": index, "endpoint": endpoint, "pair_valid": valid,
                                "delta_p_static1_minus_early5": static["p_boundary_fit_10_50"] - early["p_boundary_fit_10_50"]
                                if valid else None,
                                "static1_lower_p": static["p_boundary_fit_10_50"] < early["p_boundary_fit_10_50"]
                                if valid else None})
        for arm in ARMS:
            first = next(r for r in rows if r["trajectory_id"] == index and r["arm"] == arm and r["endpoint"] == "sweep5")
            final = next(r for r in rows if r["trajectory_id"] == index and r["arm"] == arm and r["endpoint"] == "terminal")
            valid = first["valid"] and final["valid"]
            adjacent.append({"trajectory_id": index, "arm": arm, "pair_valid": valid,
                             "delta_p_terminal_minus_sweep5": final["p_boundary_fit_10_50"] - first["p_boundary_fit_10_50"]
                             if valid else None,
                             "terminal_lower_p": final["p_boundary_fit_10_50"] < first["p_boundary_fit_10_50"]
                             if valid else None})
    write_csv(OUT / "arm_paired.csv", paired_arms)
    write_csv(OUT / "adjacent_endpoints.csv", adjacent)
    paired_summary = []
    for endpoint in ENDPOINTS:
        group = [r for r in paired_arms if r["endpoint"] == endpoint]
        paired_summary.append({"endpoint": endpoint, "pairs_valid": sum(r["pair_valid"] for r in group),
                               "pairs_total": 12,
                               "static1_lower_p": sum(r["static1_lower_p"] is True for r in group),
                               "median_delta_p_static1_minus_early5": median(
                                   r["delta_p_static1_minus_early5"] for r in group if r["pair_valid"])})
    write_csv(OUT / "arm_paired_summary.csv", paired_summary)
    write_csv(OUT / "obs1_vs5_summary.csv", summaries)
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    jobs = {}
    for index in IDS:
        path = OUT / f"run_complete_{index:05d}.json"
        if path.exists():
            done = json.loads(path.read_text())
            if done["global_freeze_sha256"] != sha(OUT / "global_freeze.json") or \
               done["job_id"] != ledger["jobs"][f"physical_{index}"]:
                raise ValueError(f"Physical job/freeze mismatch: {index}")
            jobs[str(index)] = done["job_id"]
        else:
            jobs[str(index)] = None
    dump(OUT / "physical_completion.json", {"status": "collected_all_declared_conditions",
         "global_freeze_sha256": sha(OUT / "global_freeze.json"),
         "frozen_designs_sha256": sha(frozen_path),
         "parent_physical_completion_sha256": sha(PARENT / "physical_completion.json"),
         "parent_effects_sha256": sha(PARENT / "exhaust_effects.csv"),
         "conditions_total": 48, "conditions_feasible": sum(r["feasible"] for r in rows),
         "conditions_valid": sum(r["valid"] for r in rows),
         "obs1_vs5_effects_sha256": sha(OUT / "obs1_vs5_effects.csv"),
         "obs1_vs5_summary_sha256": sha(OUT / "obs1_vs5_summary.csv"),
         "arm_paired_sha256": sha(OUT / "arm_paired.csv"),
         "arm_paired_summary_sha256": sha(OUT / "arm_paired_summary.csv"),
         "adjacent_endpoints_sha256": sha(OUT / "adjacent_endpoints.csv"),
         "physical_job_ids": jobs})


if __name__ == "__main__":
    main()
