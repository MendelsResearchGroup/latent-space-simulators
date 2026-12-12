"""Audit all 9 budget endpoints and 3 original physical responses."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_budget_v1"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from common import sha, dump, load_module

geometry_module = load_module("autonomous_budget_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
geometry_module.OUT = OUT


def main():
    protocol = json.loads((CODE / "protocol.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != sha(CODE / "protocol.json") or \
       len(frozen["conditions"]) != 12 or len(frozen["networks"]) != 3:
        raise ValueError("Incomplete/changed global freeze")
    rows = []; per_index = {}
    for index in protocol["ids"]:
        complete = json.loads((OUT / f"run_complete_{index:05d}.json").read_text())
        if complete["job_id"] != ledger["jobs"][f"physical_{index}"] or \
           complete["global_freeze_sha256"] != sha(OUT / "global_freeze.json"):
            raise ValueError(f"Physical job receipt mismatch: {index}")
        per_index[index] = {}
        for condition in (row for row in frozen["conditions"] if row["trajectory_id"] == index):
            design_id = condition["condition_id"]
            result_path = OUT / "runs" / design_id / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else \
                     {"valid": False, "error": "Missing result.json"}
            audit = geometry_module.geometry({**condition, "design_id": design_id}) if result["valid"] else \
                    {"geometry_valid": False, "geometry_frames_checked": 0,
                     "geometry_failure": "Physical run failed"}
            valid = bool(result["valid"] and audit["geometry_valid"])
            row = {"trajectory_id": index, "budget": condition["budget"],
                   "condition_id": design_id, "feasible_before_physics": condition["feasible"],
                   "physical_valid": bool(result["valid"]),
                   "geometry_valid": bool(audit["geometry_valid"]), "valid": valid,
                   "geometry_frames_checked": audit["geometry_frames_checked"],
                   "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50") if valid else None,
                   "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
                   "error": None if valid else result.get("error") or audit.get("geometry_failure"),
                   "carried_after_stall": condition.get("carried_after_stall"),
                   "stalled_at": condition.get("stalled_at"),
                   "actual_steps": condition.get("actual_steps"),
                   "q_final": condition.get("q_final"),
                   "q_gain": condition.get("q_gain"),
                   "distinct_moved_count": condition.get("distinct_moved_count"),
                   "accepted_steps": condition.get("accepted_steps"),
                   "achieved_max_fraction_mean_rest": condition.get("achieved_max_fraction_mean_rest"),
                   "achieved_l2_fraction_mean_rest": condition.get("achieved_l2_fraction_mean_rest")}
            rows.append(row); per_index[index][condition["budget"]] = row
    for index, by_budget in per_index.items():
        original = by_budget[0]
        for budget in protocol["budgets"]:
            row = by_budget[budget]
            row["delta_p_vs_original"] = row["p_boundary_fit_10_50"] - original["p_boundary_fit_10_50"] \
                if row["valid"] and original["valid"] else None
            row["negative_conversion"] = (original["p_boundary_fit_10_50"] > 0 and
                row["p_boundary_fit_10_50"] < 0) if row["valid"] and original["valid"] else None
    path = OUT / "physical_effects.csv"
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    dump(OUT / "physical_completion.json", {"status": "collected_all_twelve_declared_conditions",
        "frozen_designs_sha256": sha(frozen_path), "global_freeze_sha256": sha(OUT / "global_freeze.json"),
        "effects_sha256": sha(path),
        "valid_by_budget": {str(budget): {"valid": sum(row["valid"] for row in rows if row["budget"] == budget),
                                          "total": 3} for budget in (0, *protocol["budgets"])}})


if __name__ == "__main__": main()
