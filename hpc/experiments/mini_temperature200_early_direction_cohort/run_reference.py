"""Acquire both unchanged original full-precision reference trajectories."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
OUT = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort/reference_acquisition"
PRIOR = ROOT / "notebooks/results/mini_temperature200_early_path"
sys.path.insert(0, str((PRIOR / "code_snapshot/src").resolve()))
spec = importlib.util.spec_from_file_location("frozen_early_physical_run",
                                               PRIOR / "code_snapshot/run.py")
early = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = early
spec.loader.exec_module(early)
physical = early.physical


def preflight() -> dict:
    protocol_path = OUT / "protocol.json"
    manifest_path = OUT / "source_manifest.json"
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if protocol["status"] != "frozen_before_reference_acquisition" or \
       protocol["network_ids"] != [81, 82] or protocol["frame_count"] != 101 or \
       protocol["dump_every"] != 200 or protocol["last_md_step"] != 20000 or \
       manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       manifest["snapshot_root"] != "code_snapshot":
        raise ValueError("Original reference acquisition identity changed")
    dependencies = protocol["dependencies"]
    for name in ("data_manifest",):
        entry = dependencies[name]
        if physical.sha(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Declared dependency changed: {name}")
    checks = {
        "prior_prepare_sha256": PRIOR / "code_snapshot/prepare.py",
        "prior_source_manifest_sha256": PRIOR / "source_manifest.json",
        "prior_run_sha256": PRIOR / "code_snapshot/run.py",
        "frozen_physical_helper_sha256": PRIOR / "code_snapshot/run_physical.py",
        "lammps_wrapper_sha256": physical.LMP,
        "lammps_binary_sha256": physical.BINARY,
    }
    for name, path in checks.items():
        if physical.sha(path) != dependencies[name]:
            raise ValueError(f"Frozen physical dependency changed: {name}")
    for row in manifest["files"]:
        if physical.sha(OUT / manifest["snapshot_root"] / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen reference source changed: {row['path']}")
    for index in (81, 82):
        network = protocol["networks"][str(index)]
        if network["trajectory_id"] != index or network["source"] != "stiffness_low" or \
           network["thermal_seed"] != 904298 + index:
            raise ValueError(f"Original identity changed: {index}")
        for name in ("original_network", "original_script", "cached_trajectory",
                     "frozen_network", "frozen_script"):
            entry = network[name]
            if physical.sha(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Original reference input changed: {index}/{name}")
        if network["frozen_network"]["sha256"] != network["original_network"]["sha256"]:
            raise ValueError(f"Original network copy changed: {index}")
    if (OUT / "networks").exists() or (OUT / "run_batch.json").exists():
        raise FileExistsError("Original reference acquisition already started")
    return protocol


def run_one(index: int, protocol: dict) -> dict:
    network = protocol["networks"][str(index)]
    directory = OUT / "networks" / str(index)
    directory.mkdir()
    result = {"trajectory_id": index, "source": "stiffness_low",
              "thermal_seed": network["thermal_seed"], "status": "failed", "valid": False,
              "error": None, "job_id": os.environ.get("PBS_JOBID"),
              "frames_total": 101, "frames_valid": 0, "started_at_unix": time.time()}
    try:
        for kind, dest in (("network", "network.lmp"), ("script", "in.compression")):
            frozen = network[f"frozen_{kind}"]
            shutil.copyfile(frozen["path"], directory / dest)
            if physical.sha(directory / dest) != frozen["sha256"]:
                raise ValueError(f"Frozen original {kind} copy changed")
        with (directory / "stdout.log").open("w") as stdout, \
             (directory / "stderr.log").open("w") as stderr:
            process = subprocess.run([str(physical.LMP), "-screen", "none", "-in",
                                      "in.compression"], cwd=directory,
                                     stdout=stdout, stderr=stderr, timeout=600,
                                     check=False)
        result["lammps_returncode"] = process.returncode
        if process.returncode:
            raise RuntimeError(f"LAMMPS exited {process.returncode}")
        raw = directory / "trajectory.lammpstrj"
        positions, velocities, boxes, steps = early.read_dump(raw, 101)
        geometry = physical.original_geometry(directory / "network.lmp")
        if positions.shape[1] != len(geometry[0]):
            raise ValueError("Original atom count changed")
        result.update(physical.audit_geometry(positions, boxes, *geometry))
        np.savez_compressed(directory / "trajectory.npz", positions=positions,
                            velocities=velocities, boxes=boxes, steps=steps)
        result.update(frames_valid=101, first_md_step=int(steps[0]),
                      last_md_step=int(steps[-1]),
                      raw_dump_sha256=physical.sha(raw),
                      trajectory_npz_sha256=physical.sha(directory / "trajectory.npz"),
                      original_network_sha256=network["original_network"]["sha256"],
                      original_script_sha256=network["original_script"]["sha256"],
                      frozen_script_sha256=network["frozen_script"]["sha256"])
        result["valid"] = bool(result["geometry_valid"])
        result["status"] = "completed" if result["valid"] else "invalid"
        if not result["valid"]:
            result["error"] = f"Original geometry invalid: {result['geometry_first_failure']}"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log = directory / "log.lammps"
        result["log_tail"] = log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"] = time.time()
    physical.dump(directory / "result.json", result)
    return result


def main() -> None:
    protocol = preflight()
    (OUT / "networks").mkdir()
    physical.dump(OUT / "run_batch.json", {
        "job_id": os.environ.get("PBS_JOBID"), "started_at_unix": time.time(),
        "protocol_sha256": physical.sha(OUT / "protocol.json"),
        "source_manifest_sha256": physical.sha(OUT / "source_manifest.json"),
        "runner_sha256": physical.sha(Path(__file__)),
        "planned_network_ids": [81, 82], "workers": 2,
    })
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run_one, index, protocol): index for index in (81, 82)}
        results = []
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"original {result['trajectory_id']} {result['status']}", flush=True)
    physical.dump(OUT / "run_complete.json", {
        "job_id": os.environ.get("PBS_JOBID"), "status": "completed",
        "originals_total": 2, "originals_valid": sum(row["valid"] for row in results),
        "originals_invalid": sum(not row["valid"] for row in results),
        "results": sorted(results, key=lambda row: row["trajectory_id"]),
        "finished_at_unix": time.time(),
    })


if __name__ == "__main__":
    main()
