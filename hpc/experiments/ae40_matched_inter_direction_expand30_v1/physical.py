"""Run only globally frozen designs under the original thermal protocol."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from common import ROOT, OUT, MANIFEST, IDS, LMP, sha, dump, load_module, verify_freeze

sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box

EARLY = ROOT / "hpc/experiments/mini_temperature200_rc40_early/run_physical.py"
measure = load_module("matched_inter_early_measure", EARLY).measure


def run_one(design, sides):
    design_id = design["design_id"]
    directory = OUT / "runs" / design_id
    directory.mkdir(parents=True, exist_ok=False)
    result = {"design_id": design_id, "trajectory_id": design["trajectory_id"],
              "status": "failed", "valid": False, "job_id": os.environ.get("PBS_JOBID"),
              "started_at_unix": time.time()}
    try:
        for key, target in (("network", "network.lmp"), ("script", "in.compression")):
            source = OUT / design[f"{key}_path"]
            if sha(source) != design[f"{key}_sha256"]:
                raise ValueError(f"Frozen {key} hash changed")
            shutil.copyfile(source, directory / target)
            if sha(directory / target) != design[f"{key}_sha256"]:
                raise ValueError(f"Copied {key} hash changed")
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            process = subprocess.run([str(LMP), "-screen", "none", "-in", "in.compression"],
                                     cwd=directory, stdout=stdout, stderr=stderr, check=False, timeout=600)
        result["lammps_returncode"] = process.returncode
        if process.returncode:
            raise RuntimeError(f"LAMMPS exited {process.returncode}")
        metrics, curve, positions, boxes = measure(read_lammps_dump(directory / "trajectory.lammpstrj"), sides)
        if len(curve) != 51 or curve.frame.tolist() != list(range(51)):
            raise ValueError("Expected exactly frames 0..50 at cadence 200")
        curve.to_csv(directory / "curve_0_50.csv", index=False)
        np.savez_compressed(directory / "trajectory_0_50.npz", positions=positions, boxes=boxes,
                            steps=np.arange(51) * 200)
        result.update(metrics)
        result.update(status="completed", valid=True,
                      curve_path=str((directory / "curve_0_50.csv").relative_to(OUT)),
                      trajectory_sha256=sha(directory / "trajectory.lammpstrj"),
                      curve_sha256=sha(directory / "curve_0_50.csv"))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log = directory / "log.lammps"
        result["log_tail"] = log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"] = time.time()
    dump(directory / "result.json", result)
    return result


def main(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(1)
    frozen, receipt = verify_freeze()  # all thirty networks checked before any physics
    entry = frozen["networks"][str(index)]
    if entry["status"] == "freeze_failed":
        dump(OUT / f"run_complete_{index:05d}.json", {"trajectory_id": index,
             "status": "freeze_failed", "designs_total": 0, "designs_valid": 0,
             "failure": entry["failure"], "global_freeze_sha256": sha(OUT / "global_freeze.json")})
        return
    selected = [d for d in frozen["designs"] if d["trajectory_id"] == index]
    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"]["node_low"]["records"][index]
    if sha(record_path := __import__("pathlib").Path(record["trajectory_path"])) != record["trajectory_sha256"]:
        raise ValueError("Source trajectory hash changed")
    if record["thermal_seed"] != entry["thermal_seed"]:
        raise ValueError("Source thermal seed changed")
    graph = torch.load(record_path, map_location="cpu", weights_only=False)[0]
    sides = directional_side_indices_from_box(graph, quantile=.1)
    if {key: sorted(map(int, value)) for key, value in sides.items()} != entry["original_fixed_side_indices"]:
        raise ValueError("Original measurement sides changed")
    batch = OUT / f"run_batch_{index:05d}.json"
    if batch.exists():
        raise FileExistsError(batch)
    dump(batch, {"job_id": os.environ.get("PBS_JOBID"), "trajectory_id": index,
                 "global_freeze_sha256": sha(OUT / "global_freeze.json"),
                 "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
                 "runner_sha256": sha(__import__("pathlib").Path(__file__)),
                 "measure_source_sha256": sha(EARLY), "planned_design_ids": [d["design_id"] for d in selected],
                 "fixed_side_indices": entry["original_fixed_side_indices"], "max_workers": 6})
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(run_one, design, sides): design["design_id"] for design in selected}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {"design_id": futures[future], "status": "failed", "valid": False,
                       "error": f"Uncaught {type(error).__name__}: {error}"}
            rows.append(row)
            dump(OUT / f"design_progress_{index:05d}.json", rows)
            print(row["design_id"], row["status"], flush=True)
    dump(OUT / f"run_complete_{index:05d}.json", {"job_id": os.environ.get("PBS_JOBID"),
         "trajectory_id": index, "status": "completed", "designs_total": len(rows),
         "designs_valid": sum(bool(row["valid"]) for row in rows),
         "designs_failed": sum(not row["valid"] for row in rows),
         "global_freeze_sha256": sha(OUT / "global_freeze.json"), "finished_at_unix": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
