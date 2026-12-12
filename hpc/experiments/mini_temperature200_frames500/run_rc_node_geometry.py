"""Verify the whole frozen cohort, then run one network's 45 physical designs."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch

import run_rc_physical as core

OUT = core.BASE / "node_geometry_diverse5_mean01"
core.OUT = OUT
core.RUNS = OUT / "runs"


def main(index: int):
    torch.set_num_threads(1)
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    protocol = json.loads((OUT / "physical_protocol.json").read_text())
    if frozen["protocol_sha256"] != core.sha(OUT / "physical_protocol.json"):
        raise ValueError("Frozen protocol hash changed")
    if core.sha(core.LMP) != protocol["lammps_wrapper_sha256"] or core.sha(core.LMP_BINARY) != protocol["lammps_binary_sha256"]:
        raise ValueError("Frozen LAMMPS executable changed")
    designs = frozen["designs"]
    if len(designs) != 225 or len(frozen["conditions"]) != 230 or index not in protocol["selected_ids"]:
        raise ValueError("Frozen cohort/design count changed")
    for design in designs:
        if core.sha(OUT / design["network_path"]) != design["network_sha256"] or core.sha(OUT / design["script_path"]) != design["script_sha256"]:
            raise ValueError(f"Frozen input hash mismatch: {design['design_id']}")
    selected = [design for design in designs if design["trajectory_id"] == index]
    if len(selected) != 45:
        raise ValueError(f"Expected 45 designs for network {index}")
    manifest = json.loads((core.ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    source = manifest["datasets"]["node_low"]["records"][index]
    if core.sha(Path(source["trajectory_path"])) != protocol["source_inputs"][str(index)]["trajectory_sha256"]:
        raise ValueError("Original source trajectory changed")
    physical = torch.load(source["trajectory_path"], weights_only=False, map_location="cpu")[0]
    side = core.directional_side_indices_from_box(physical, quantile=0.10)
    core.RUNS.mkdir(exist_ok=True)
    batch = OUT / f"run_batch_{index:05d}.json"
    if batch.exists() or (OUT / f"run_complete_{index:05d}.json").exists():
        raise FileExistsError(f"Network {index} already started")
    core.dump(batch, {"job_id": os.environ.get("PBS_JOBID"), "trajectory_id": index,
        "started_at_unix": time.time(), "frozen_designs_sha256": core.sha(OUT / "frozen_designs.json"),
        "protocol_sha256": core.sha(OUT / "physical_protocol.json"), "runner_sha256": core.sha(Path(__file__)),
        "shared_metrics_runner_sha256": core.sha(Path(core.__file__)), "max_workers": core.MAX_WORKERS,
        "planned_design_ids": [d["design_id"] for d in selected],
        "fixed_side_indices": {k: v.tolist() for k, v in side.items()}})
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=core.MAX_WORKERS) as pool:
        futures = {pool.submit(core.run_one, design, side): design["design_id"] for design in selected}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"design_id": futures[future], "status": "failed", "valid": False,
                          "error": f"Uncaught worker {type(error).__name__}: {error}"}
            results.append(result)
            pd.DataFrame(results).to_csv(OUT / f"design_progress_{index:05d}.csv", index=False)
            print(result["design_id"], result["status"], result.get("p_box_fit_30_199"), flush=True)
    core.dump(OUT / f"run_complete_{index:05d}.json", {"job_id": os.environ.get("PBS_JOBID"),
        "trajectory_id": index, "designs_total": len(results),
        "designs_valid": sum(bool(row.get("valid")) for row in results),
        "designs_failed": sum(not row.get("valid") for row in results),
        "result_files": {row["design_id"]: str((core.RUNS / row["design_id"] / "result.json").relative_to(OUT))
                         for row in results if (core.RUNS / row["design_id"] / "result.json").exists()},
        "finished_at_unix": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
