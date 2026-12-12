"""Audit every frozen autonomous exhaust design and its paired physical response."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_exhaust_v1"
GT = ROOT / "notebooks/results/ae40_matched_inter_exhaust_v1/exhaust_effects.csv"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from common import sha, dump, load_module

geometry_module = load_module("autonomous_exhaust_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def main():
    protocol = json.loads((CODE / "protocol.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if (receipt["frozen_designs_sha256"] != sha(frozen_path) or
        receipt["protocol_sha256"] != sha(CODE / "protocol.json") or
        frozen["protocol_sha256"] != sha(CODE / "protocol.json") or
        len(frozen["conditions"]) != 9 or len(frozen["networks"]) != 3 or
        len({r["condition_id"] for r in frozen["conditions"]}) != 9):
        raise ValueError("Incomplete or changed global freeze")
    if sha(GT) != protocol["gt_effects_sha256"]:
        raise ValueError("Frozen descriptive GT comparison changed")
    with GT.open(newline="") as stream:
        references = {(int(r["trajectory_id"]), r["endpoint"]): r for r in csv.DictReader(stream)
                      if r["kind"] == "top"}
    rows = []
    for index in protocol["ids"]:
        complete_path = OUT / f"run_complete_{index:05d}.json"
        if complete_path.exists():
            complete = json.loads(complete_path.read_text())
            if (complete["job_id"] != ledger["jobs"][f"physical_{index}"] or
                complete["global_freeze_sha256"] != sha(OUT / "global_freeze.json") or
                complete["planned"] != 3):
                raise ValueError(f"Physical job receipt mismatch: {index}")
        conditions = [c for c in frozen["conditions"] if c["trajectory_id"] == index]
        if len(conditions) != 3 or {c.get("endpoint", "original") for c in conditions} != {*protocol["endpoints"], "original"}:
            raise ValueError(f"Incomplete endpoint matrix: {index}")
        for condition in conditions:
            design_id = condition["condition_id"]
            result_path = OUT / "runs" / design_id / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else \
                     {"valid": False, "error": "Missing result.json"}
            if result_path.exists() and result["design_id"] != design_id:
                raise ValueError(f"Physical result ID mismatch: {design_id}")
            audit = geometry_module.geometry({**condition, "design_id": design_id}) if result["valid"] else \
                    {"geometry_valid": False, "geometry_frames_checked": 0,
                     "geometry_failure": "Physical run failed"}
            valid = bool(condition["feasible"] and result["valid"] and audit["geometry_valid"] and
                         audit["geometry_frames_checked"] == 51 and
                         result.get("frames_valid") == 51 and result.get("frames_total") == 51 and
                         result.get("boundary_fit_valid_frames") == 41 and
                         result.get("boundary_fit_total_frames") == 41)
            endpoint = condition.get("endpoint", "original")
            row = {"trajectory_id": index, "condition_id": design_id, "endpoint": endpoint,
                   "feasible_before_physics": condition["feasible"],
                   "physical_valid": bool(result["valid"]), "geometry_valid": bool(audit["geometry_valid"]),
                   "valid": valid, "geometry_frames_checked": audit["geometry_frames_checked"],
                   "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
                   "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
                   "boundary_fit_total_frames": result.get("boundary_fit_total_frames"),
                   "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50") if valid else None,
                   "error": None if valid else condition.get("infeasible_reason") or result.get("error") or
                   audit.get("geometry_failure") or "Incomplete physical/geometry audit",
                   "actual_step": condition.get("actual_step"), "attempt_count": condition.get("attempt_count"),
                   "termination": condition.get("termination"), "groups_retired": condition.get("groups_retired"),
                   "distinct_moved_count": condition.get("distinct_moved_count"),
                   "path_budget_fraction_mean_rest": condition.get("path_budget_fraction_mean_rest"),
                   "achieved_max_fraction_mean_rest": condition.get("achieved_max_fraction_mean_rest"),
                   "achieved_l2_fraction_mean_rest": condition.get("achieved_l2_fraction_mean_rest"),
                   "q_final": condition.get("q_final", condition.get("conditional_ae_q"))}
            rows.append(row)
    for index in protocol["ids"]:
        original = next(r for r in rows if r["trajectory_id"] == index and r["endpoint"] == "original")
        for row in (r for r in rows if r["trajectory_id"] == index):
            row["original_p"] = original["p_boundary_fit_10_50"]
            row["delta_p_vs_original"] = (row["p_boundary_fit_10_50"] - original["p_boundary_fit_10_50"]
                if row["valid"] and original["valid"] else None)
            row["negative_conversion"] = (original["p_boundary_fit_10_50"] > 0 and
                row["p_boundary_fit_10_50"] < 0) if row["valid"] and original["valid"] else None
            if row["endpoint"] != "original":
                gt = references[(index, row["endpoint"])]
                gt_valid = gt["valid"] == "True"
                gt_p = float(gt["p_boundary_fit_10_50"]) if gt_valid else None
                row["gt_reference_valid"] = gt_valid
                row["gt_reference_p"] = gt_p
                row["delta_p_vs_gt_reference"] = (row["p_boundary_fit_10_50"] - gt_p
                    if row["valid"] and gt_valid else None)
            else:
                row.update(gt_reference_valid=None, gt_reference_p=None, delta_p_vs_gt_reference=None)
    path = OUT / "physical_effects.csv"
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    dump(OUT / "physical_completion.json", {"status": "collected_all_nine_declared_conditions",
        "frozen_designs_sha256": sha(frozen_path), "global_freeze_sha256": sha(OUT / "global_freeze.json"),
        "effects_sha256": sha(path), "gt_effects_sha256": sha(GT),
        "valid_by_endpoint": {endpoint: {"valid": sum(r["valid"] for r in rows if r["endpoint"] == endpoint),
                                        "total": 3} for endpoint in ("original", *protocol["endpoints"])}})


if __name__ == "__main__": main()
