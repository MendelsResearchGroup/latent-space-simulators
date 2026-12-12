"""Authorize physical work only after every dose condition is staged and checked."""
from __future__ import annotations

import json
import os
import time

from common import CODE, OUT, IDS, sha, dump, check_inputs, verify_freeze, verify_snapshot


def main():
    check_inputs()
    verify_snapshot()
    if (OUT / "global_freeze.json").exists() or (OUT / "frozen_designs.json").exists():
        raise FileExistsError("A global dose freeze already exists")
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    rows, stages = [], {}
    for batch_start in range(80, 120, 5):
        batch = list(range(batch_start, batch_start + 5))
        key = "stage_" + "_".join(map(str, batch))
        if key not in ledger["jobs"]:
            raise ValueError(f"No accepted stage job: {key}")
        for index in batch:
            receipt_path = OUT / "stage" / f"network_{index:05d}_receipt.json"
            stage_path = OUT / "stage" / f"network_{index:05d}.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["job_id"] != ledger["jobs"][key] or \
               receipt["status"] != "staged_no_physics" or \
               receipt["protocol_sha256"] != sha(CODE / "protocol.json") or \
               receipt["stage_sha256"] != sha(stage_path) or \
               receipt["conditions_total"] != 89:
                raise ValueError(f"Stage receipt/source mismatch {index}")
            stage = json.loads(stage_path.read_text())
            if stage["trajectory_id"] != index or len(stage["conditions"]) != 89:
                raise ValueError(f"Stage condition matrix incomplete {index}")
            for condition in stage["conditions"]:
                if condition["trajectory_id"] != index:
                    raise ValueError(f"Wrong staged network ID {index}")
                if condition["status"] == "new_feasible":
                    for field in ("network", "script"):
                        if sha(OUT / condition[f"{field}_path"]) != condition[f"{field}_sha256"]:
                            raise ValueError(f"Staged frozen {field} changed: {condition['condition_id']}")
                elif condition["status"] in ("reused_baseline", "reused_lambda1"):
                    from common import ROOT
                    for field in ("network", "script", "parent_result", "parent_curve"):
                        if sha(ROOT / condition[f"{field}_path"]) != condition[f"{field}_sha256"]:
                            raise ValueError(f"Reused parent {field} changed: {condition['condition_id']}")
                elif condition["status"] != "new_infeasible" or not condition["infeasible_reason"]:
                    raise ValueError(f"Invalid staged status/reason: {condition['condition_id']}")
            stages[str(index)] = {"stage_sha256": receipt["stage_sha256"], "stage_job_id": receipt["job_id"],
                                  "stage_receipt_sha256": sha(receipt_path)}
            rows.extend(stage["conditions"])
    if len(rows) != 3560 or len({row["condition_id"] for row in rows}) != 3560 or set(stages) != {str(i) for i in IDS}:
        raise ValueError("Incomplete 40-network global dose matrix")
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("reused_baseline", "reused_lambda1", "new_feasible", "new_infeasible")}
    if counts["reused_baseline"] != 40 or counts["reused_lambda1"] != 440 or \
       counts["new_feasible"] + counts["new_infeasible"] != 3080:
        raise ValueError("Wrong global dose status totals")
    dump(OUT / "frozen_designs.json", {"study": "ae40_matched_inter_dose_v1",
         "protocol_sha256": sha(CODE / "protocol.json"), "stage_receipts": stages,
         "conditions": rows, "status_counts": counts,
         "conditional_q_description": "Frozen-AE re-encoding of guided feasible static edits on observed original motion; diagnostic only, never eligibility or autonomous response"})
    dump(OUT / "global_freeze.json", {"status": "all_3560_conditions_frozen_before_new_lammps",
         "job_id": os.environ.get("PBS_JOBID"), "finished_at_unix": time.time(),
         "protocol_sha256": sha(CODE / "protocol.json"),
         "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
         "networks_total": 40, "logical_conditions": 3560,
         "new_physics_max": 3080, "status_counts": counts})
    verify_freeze(check_files=True)
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
