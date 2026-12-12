"""Run the separately frozen additive-K stiffness-119 batch."""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch

import run_rc_physical as core

OUT = core.BASE / "additive_mean05"
core.OUT = OUT
core.RUNS = OUT / "runs"


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT/"frozen_designs.json").read_text())
    protocol = json.loads((OUT/"physical_protocol.json").read_text())
    if frozen["protocol_sha256"] != core.sha(OUT/"physical_protocol.json"):
        raise ValueError("Frozen additive protocol hash mismatch")
    if core.sha(core.LMP) != protocol["lammps_wrapper_sha256"] or core.sha(core.LMP_BINARY) != protocol["lammps_binary_sha256"]:
        raise ValueError("Pinned LAMMPS runtime changed")
    if len(frozen["designs"]) != 45 or len(frozen["conditions"]) != 46:
        raise ValueError("Expected 45 unique designs and 46 objective-condition mappings")
    if core.RUNS.exists():
        raise FileExistsError("Refusing to overwrite additive-K runs")
    for design in frozen["designs"]:
        if core.sha(OUT/design["network_path"]) != design["network_sha256"] or core.sha(OUT/design["script_path"]) != design["script_sha256"]:
            raise ValueError(f"Frozen design changed: {design['design_id']}")
    manifest=json.loads((core.ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    source_record=manifest["datasets"]["stiffness_low"]["records"][119]
    if core.sha(Path(source_record["trajectory_path"])) != protocol["original_trajectory_sha256"]:
        raise ValueError("Original reference trajectory changed")
    graph=torch.load(source_record["trajectory_path"], weights_only=False,map_location="cpu")[0]
    sides=core.directional_side_indices_from_box(graph,quantile=.10)
    core.RUNS.mkdir()
    core.dump(OUT/"run_batch.json",{"job_id":os.environ.get("PBS_JOBID"),
              "started_at_unix":time.time(),"frozen_designs_sha256":core.sha(OUT/"frozen_designs.json"),
              "protocol_sha256":core.sha(OUT/"physical_protocol.json"),
              "selection_sha256":core.sha(OUT/"frozen_selection.json"),
              "runner_sha256":core.sha(Path(__file__)),
              "physics_core_sha256":core.sha(Path(core.__file__)),
              "max_workers":core.MAX_WORKERS,
              "planned_design_ids":[d["design_id"] for d in frozen["designs"]],
              "fixed_side_indices":{"stiffness_low":{k:v.tolist() for k,v in sides.items()}}})
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=core.MAX_WORKERS) as pool:
        futures={pool.submit(core.run_one,d,sides):d["design_id"] for d in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row=future.result()
            except Exception as error:
                row={"design_id":futures[future],"status":"failed","valid":False,
                     "error":f"Uncaught worker {type(error).__name__}: {error}"}
            results.append(row)
            pd.DataFrame(results).to_csv(OUT/"design_progress.csv",index=False)
            print(row["design_id"],row["status"],row.get("p_box_fit_30_199"),flush=True)
    core.dump(OUT/"run_complete.json",{"job_id":os.environ.get("PBS_JOBID"),
              "designs_total":len(results),"designs_valid":sum(bool(r.get("valid")) for r in results),
              "designs_failed":sum(not r.get("valid") for r in results),
              "result_files":{r["design_id"]:str((core.RUNS/r["design_id"] /"result.json").relative_to(OUT))
                              for r in results if (core.RUNS/r["design_id"] /"result.json").exists()},
              "finished_at_unix":time.time()})


if __name__=="__main__":
    main()
