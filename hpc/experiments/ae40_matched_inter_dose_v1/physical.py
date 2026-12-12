"""Run geometry-feasible new doses only after the complete global freeze."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import time

import torch

from common import ROOT, OUT, MANIFEST, IDS, sha, dump, load_module, check_inputs, verify_freeze, verify_snapshot

sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from graph_utils import directional_side_indices_from_box

prior = load_module("dose_prior_physical_runner", ROOT / "hpc/experiments/ae40_matched_inter_direction_expand30_v1/physical.py")
prior.OUT = OUT


def main(index: int):
    if index not in IDS:
        raise ValueError(f"Out-of-scope physical original: {index}")
    torch.set_num_threads(1)
    check_inputs()
    verify_snapshot()
    frozen, receipt = verify_freeze()
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if receipt["job_id"] != ledger["jobs"]["merge"] or \
       os.environ.get("PBS_JOBID") != ledger["jobs"][f"physical_{index}"]:
        raise ValueError("Physical job is not linked to accepted global freeze")
    selected = [c for c in frozen["conditions"] if c["trajectory_id"] == index and
                c["status"] == "new_feasible"]
    if len(selected) > 77:
        raise ValueError("Too many new physical designs for one original")
    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"]["node_low"]["records"][index]
    graph_path = __import__("pathlib").Path(record["trajectory_path"])
    if sha(graph_path) != record["trajectory_sha256"]:
        raise ValueError(f"Original trajectory changed {index}")
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)[0]
    sides = directional_side_indices_from_box(graph, quantile=.1)
    stage = json.loads((OUT / "stage" / f"network_{index:05d}.json").read_text())
    if {key: sorted(map(int, value)) for key, value in sides.items()} != stage["fixed_side_indices"] or \
       stage["thermal_seed"] != record["thermal_seed"]:
        raise ValueError(f"Original side IDs/thermal seed changed {index}")
    batch = OUT / f"run_batch_{index:05d}.json"
    if batch.exists():
        raise FileExistsError(batch)
    dump(batch, {"job_id": os.environ.get("PBS_JOBID"), "trajectory_id": index,
                 "global_freeze_sha256": sha(OUT / "global_freeze.json"),
                 "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
                 "runner_sha256": sha(__import__("pathlib").Path(__file__)),
                 "reused_baseline": 1, "reused_lambda1": 11,
                 "planned_new_conditions": 77, "new_feasible": len(selected),
                 "planned_design_ids": [c["condition_id"] for c in selected],
                 "fixed_side_indices": stage["fixed_side_indices"], "max_workers": 6})
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(prior.run_one, {**condition, "design_id": condition["condition_id"]}, sides):
                   condition["condition_id"] for condition in selected}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"design_id": futures[future], "status": "failed", "valid": False,
                          "error": f"Uncaught {type(error).__name__}: {error}"}
            rows.append(result)
            dump(OUT / f"design_progress_{index:05d}.json", rows)
            print(result["design_id"], result["status"], flush=True)
    dump(OUT / f"run_complete_{index:05d}.json", {"job_id": os.environ.get("PBS_JOBID"),
         "trajectory_id": index, "status": "completed", "new_feasible": len(selected),
         "new_valid_physical": sum(bool(row["valid"]) for row in rows),
         "new_failed_physical": sum(not row["valid"] for row in rows),
         "global_freeze_sha256": sha(OUT / "global_freeze.json"),
         "finished_at_unix": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
