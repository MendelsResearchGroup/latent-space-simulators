"""Verify only the nine globally frozen original and edited designs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_vs_observed_v1"
sys.path[:0] = [str(ROOT / "hpc/experiments/ae40_matched_inter_dose_v1"),
                str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from common import MANIFEST, sha, dump, load_module
from graph_utils import directional_side_indices_from_box

prior = load_module("rollout_pilot_prior_physical",
    ROOT / "hpc/experiments/ae40_matched_inter_direction_expand30_v1/physical.py")
prior.OUT = OUT


def main(index):
    protocol = json.loads((CODE / "protocol.json").read_text())
    if index not in protocol["ids"]:
        raise ValueError(index)
    torch.set_num_threads(1)
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if (receipt["frozen_designs_sha256"] != sha(frozen_path) or
        receipt["protocol_sha256"] != sha(CODE / "protocol.json") or
        receipt["job_id"] != ledger["jobs"]["merge"] or
        os.environ["PBS_JOBID"] != ledger["jobs"][f"physical_{index}"] or
        len(frozen["conditions"]) != 9):
        raise ValueError("Global freeze/accepted job mismatch")
    manifest = json.loads(MANIFEST.read_text())
    source = manifest["datasets"]["node_low"]["records"][index]
    if sha(Path(source["trajectory_path"])) != source["trajectory_sha256"] or \
       source["thermal_seed"] != frozen["networks"][str(index)]["thermal_seed"]:
        raise ValueError("Original trajectory/seed changed")
    graph = torch.load(source["trajectory_path"], map_location="cpu", weights_only=False)[0]
    sides = directional_side_indices_from_box(graph, quantile=.1)
    if {key: sorted(map(int, value)) for key, value in sides.items()} != \
       frozen["networks"][str(index)]["original_fixed_side_indices"]:
        raise ValueError("Original fixed sides changed")
    selected = [row for row in frozen["conditions"] if row["trajectory_id"] == index and row["feasible"]]
    if len([row for row in frozen["conditions"] if row["trajectory_id"] == index]) != 3:
        raise ValueError("Incomplete three-condition network matrix")
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(prior.run_one, {**row, "design_id": row["condition_id"]}, sides): row["condition_id"]
                   for row in selected}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"design_id": futures[future], "status": "failed", "valid": False,
                          "error": f"Uncaught {type(error).__name__}: {error}"}
            rows.append(result)
            dump(OUT / f"design_progress_{index:05d}.json", rows)
    dump(OUT / f"run_complete_{index:05d}.json", {"trajectory_id": index,
        "job_id": os.environ["PBS_JOBID"], "planned": 3, "simulated": len(rows),
        "valid": sum(bool(row["valid"]) for row in rows),
        "global_freeze_sha256": sha(OUT / "global_freeze.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
