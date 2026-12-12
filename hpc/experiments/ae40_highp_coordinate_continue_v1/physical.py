"""Verify both frozen coordinate-continuation endpoints with original physics."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_coordinate_continue_v1"
IDS = (85, 87, 89, 94, 95, 96, 102, 106, 107, 113, 115, 117)
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from common import MANIFEST, sha, dump, load_module  # noqa: E402
from graph_utils import directional_side_indices_from_box  # noqa: E402

prior = load_module("highp_continue_prior_physical", ROOT / "hpc/experiments/ae40_matched_inter_direction_expand30_v1/physical.py")
prior.OUT = OUT


def main(index: int) -> None:
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(1)
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    protocol_hash = sha(CODE / "protocol.json")
    if receipt["frozen_designs_sha256"] != sha(frozen_path) or \
       receipt["protocol_sha256"] != protocol_hash or \
       frozen["protocol_sha256"] != protocol_hash or len(frozen["conditions"]) != 24:
        raise ValueError("Global freeze/protocol mismatch")
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if receipt["job_id"] != ledger["jobs"]["merge"] or \
       os.environ.get("PBS_JOBID") != ledger["jobs"][f"physical_{index}"]:
        raise ValueError("Physical job is not linked to accepted global freeze")
    entry = frozen["networks"][str(index)]
    manifest = json.loads(MANIFEST.read_text())
    source = manifest["datasets"]["node_low"]["records"][index]
    if sha(Path(source["trajectory_path"])) != source["trajectory_sha256"] or \
       source["thermal_seed"] != entry["thermal_seed"]:
        raise ValueError("Original source/thermal seed changed")
    graph = torch.load(source["trajectory_path"], map_location="cpu", weights_only=False)[0]
    sides = directional_side_indices_from_box(graph, quantile=.1)
    if {k: sorted(map(int, v)) for k, v in sides.items()} != entry["original_fixed_side_indices"]:
        raise ValueError("Original measurement sides changed")
    selected = [c for c in frozen["conditions"] if c["trajectory_id"] == index and c["feasible"]]
    if len([c for c in frozen["conditions"] if c["trajectory_id"] == index]) != 2:
        raise ValueError("Incomplete network condition matrix")
    for condition in selected:
        for field in ("network", "script"):
            if sha(OUT / condition[f"{field}_path"]) != condition[f"{field}_sha256"]:
                raise ValueError(f"Frozen {field} changed: {condition['condition_id']}")
    batch = OUT / f"run_batch_{index:05d}.json"
    if batch.exists():
        raise FileExistsError(batch)
    dump(batch, {"job_id": os.environ["PBS_JOBID"], "trajectory_id": index,
                 "global_freeze_sha256": sha(OUT / "global_freeze.json"),
                 "frozen_designs_sha256": sha(frozen_path), "runner_sha256": sha(Path(__file__)),
                 "prior_physical_sha256": sha(ROOT / "hpc/experiments/ae40_matched_inter_direction_expand30_v1/physical.py"),
                 "planned_condition_ids": [c["condition_id"] for c in selected], "max_workers": 2})
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(prior.run_one, {**c, "design_id": c["condition_id"]}, sides): c["condition_id"]
                   for c in selected}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {"design_id": futures[future], "status": "failed", "valid": False,
                       "error": f"Uncaught {type(error).__name__}: {error}"}
            rows.append(row)
            dump(OUT / f"design_progress_{index:05d}.json", rows)
            print(row["design_id"], row["status"], flush=True)
    dump(OUT / f"run_complete_{index:05d}.json", {"job_id": os.environ["PBS_JOBID"],
         "trajectory_id": index, "conditions_feasible": len(selected),
         "physical_valid": sum(bool(r["valid"]) for r in rows),
         "physical_failed": sum(not r["valid"] for r in rows),
         "global_freeze_sha256": sha(OUT / "global_freeze.json"), "finished_at_unix": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
