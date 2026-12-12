"""Verify frozen AE1 PC1 edits with the existing full-precision physical runner."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import ACQUISITION, EARLY, OUT, PRIOR, declared_protocol, dump, sha

sys.path.insert(0, str(PRIOR / "code_snapshot/src"))
spec = importlib.util.spec_from_file_location("frozen_early_physical_runner",
                                               EARLY / "code_snapshot/run.py")
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)
physical = prior.physical


def preflight() -> tuple[dict, dict, dict]:
    protocol = declared_protocol()
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    manifest = json.loads((OUT / "source_manifest.json").read_text())
    if frozen["status"] != "frozen_before_intervention_physics" or \
       frozen["protocol_sha256"] != sha(OUT / "protocol.json") or \
       frozen["selection_sha256"] != sha(OUT / "selection.json") or \
       frozen["source_manifest_sha256"] != sha(OUT / "source_manifest.json") or \
       frozen["logical_condition_count"] != 54 or len(frozen["designs"]) != 54 or \
       manifest["protocol_sha256"] != sha(OUT / "protocol.json") or \
       manifest["selection_sha256"] != sha(OUT / "selection.json") or \
       manifest["analysis_sha256"] != protocol["analysis"]["sha256"] or \
       manifest["prior_source_manifest_sha256"] != sha(PRIOR / "source_manifest.json") or \
       manifest["prior_physical_runner_sha256"] != sha(EARLY / "code_snapshot/run.py") or \
       manifest["reference_acquisition_run_complete_sha256"] != sha(ACQUISITION / "run_complete.json"):
        raise ValueError("Between-original frozen design/source identity changed")
    for row in manifest["files"]:
        if sha(OUT / manifest["snapshot_root"] / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen source changed: {row['path']}")
    if sha(protocol["model"]["checkpoint"]) != protocol["model"]["sha256"]:
        raise ValueError("Frozen AE1 checkpoint changed")
    ids = [row["design_id"] for row in frozen["designs"]]
    if len(set(ids)) != 54 or \
       frozen["physical_runs"] != list(dict.fromkeys(row["physical_run_id"]
                                                  for row in frozen["designs"])) or \
       frozen["physical_run_count"] != len(frozen["physical_runs"]):
        raise ValueError("Frozen logical/physical design mapping changed")
    by_id = {row["design_id"]: row for row in frozen["designs"]}
    for row in frozen["designs"]:
        original = protocol["inputs"]["selected_original_sources"][str(row["trajectory_id"])]
        if row["network_sha256"] != original["original_network"]["sha256"]:
            raise ValueError(f"Original network changed: {row['design_id']}")
        for kind in ("network", "script"):
            if sha(OUT / row[f"{kind}_path"]) != row[f"{kind}_sha256"]:
                raise ValueError(f"Frozen design input changed: {row['design_id']}/{kind}")
        representative = by_id[row["physical_run_id"]]
        if (row["network_sha256"], row["script_sha256"]) != \
           (representative["network_sha256"], representative["script_sha256"]):
            raise ValueError("Physical deduplication is not exact")
    for index in protocol["cohort"]["ordered_ids"]:
        group = [row for row in frozen["designs"] if row["trajectory_id"] == index]
        if len(group) != 9 or sum(row["arm"] == "baseline" for row in group) != 1:
            raise ValueError(f"Nine-condition matrix changed: {index}")
        for name, digest in manifest["original_reference_sha256"][str(index)].items():
            path = (ACQUISITION / f"networks/{index}/trajectory.npz"
                    if name == "npz" and index in (89, 118) else
                    ACQUISITION / f"networks/{index}/trajectory.lammpstrj"
                    if name == "dump" and index in (89, 118) else
                    Path(protocol["inputs"]["existing_full_precision_baselines"][str(index)]["path"])
                    if name == "npz" else
                    Path(protocol["inputs"]["existing_full_precision_baselines"][str(index)]["path"]).parent / "trajectory.lammpstrj")
            if sha(path) != digest:
                raise ValueError(f"Frozen original physical reference changed: {index}/{name}")
    if (OUT / "runs").exists() or (OUT / "run_batch.json").exists():
        raise FileExistsError("Between-original verification already started")
    return protocol, frozen, manifest


def reference_dump(protocol: dict, index: int) -> tuple[Path, int]:
    if index in (89, 118):
        return ACQUISITION / f"networks/{index}/trajectory.lammpstrj", 101
    npz = Path(protocol["inputs"]["existing_full_precision_baselines"][str(index)]["path"])
    return npz.parent / "trajectory.lammpstrj", 500


def failed_unrun(row: dict, reason: str) -> dict:
    did = row["design_id"]
    directory = OUT / "runs" / did
    directory.mkdir()
    failure = {"design_id": did, "trajectory_id": row["trajectory_id"],
               "status": "not_run", "valid": False, "error": reason,
               "job_id": os.environ.get("PBS_JOBID"), "frames_valid": 0,
               "frames_total": 101, "network_sha256": row["network_sha256"],
               "script_sha256": row["script_sha256"]}
    dump(directory / "result.json", failure)
    return failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    if parser.parse_args().output_root.resolve() != OUT:
        raise ValueError("Unexpected between-original output root")
    protocol, frozen, manifest = preflight()
    (OUT / "runs").mkdir()
    by_id = {row["design_id"]: row for row in frozen["designs"]}
    dump(OUT / "run_batch.json", {
        "job_id": os.environ.get("PBS_JOBID"), "started_at_unix": time.time(),
        "protocol_sha256": sha(OUT / "protocol.json"),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "runner_sha256": sha(__file__),
        "planned_logical_design_ids": list(by_id),
        "planned_physical_run_ids": frozen["physical_runs"],
        "planned_input_sha256": {did: {"network": by_id[did]["network_sha256"],
                                       "script": by_id[did]["script_sha256"]}
                                 for did in frozen["physical_runs"]},
        "max_workers": 4,
    })
    results = {}
    for index in protocol["cohort"]["ordered_ids"]:
        group = [row for row in frozen["designs"] if row["trajectory_id"] == index]
        original = protocol["inputs"]["selected_original_sources"][str(index)]
        geometry = physical.original_geometry(Path(original["original_network"]["path"]))
        dump_path, frames = reference_dump(protocol, index)
        reference = tuple(value[:101].copy() for value in prior.read_dump(dump_path, frames))
        baseline = next(row for row in group if row["arm"] == "baseline")
        if baseline["physical_run_id"] != baseline["design_id"]:
            raise ValueError("Baseline cannot alias another condition")
        result = prior.run_one(OUT, baseline, geometry, reference)
        results[baseline["design_id"]] = result
        print(baseline["design_id"], result["status"], flush=True)
        if not result["valid"]:
            for row in group:
                if row["arm"] == "baseline" or row["physical_run_id"] != row["design_id"]:
                    continue
                results[row["design_id"]] = failed_unrun(row, "Baseline compatibility failed")
            pd.DataFrame(results.values()).to_csv(OUT / "design_progress.csv", index=False)
            continue
        with np.load(OUT / "runs" / baseline["design_id"] / "trajectory.npz", allow_pickle=False) as saved:
            common = tuple(saved[name].copy() for name in ("positions", "velocities", "boxes", "steps"))
        planned = [row for row in group if row["arm"] != "baseline" and
                   row["physical_run_id"] == row["design_id"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(prior.run_one, OUT, row, geometry, common): row
                       for row in planned}
            for future in concurrent.futures.as_completed(futures):
                row = futures[future]
                result = future.result()
                results[row["design_id"]] = result
                pd.DataFrame(results.values()).to_csv(OUT / "design_progress.csv", index=False)
                print(row["design_id"], result["status"], flush=True)
    logical_valid = sum(bool(results[row["physical_run_id"]]["valid"])
                        for row in frozen["designs"])
    dump(OUT / "run_complete.json", {
        "job_id": os.environ.get("PBS_JOBID"), "status": "completed",
        "logical_conditions_total": 54, "logical_conditions_valid": logical_valid,
        "logical_conditions_invalid": 54 - logical_valid,
        "physical_runs_total": len(frozen["physical_runs"]),
        "physical_runs_valid": sum(bool(row["valid"]) for row in results.values()),
        "physical_runs_recorded": len(results),
        "finished_at_unix": time.time(),
    })


if __name__ == "__main__":
    main()
