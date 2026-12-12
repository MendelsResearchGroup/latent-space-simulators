"""Verify only the globally frozen AE20 edits, reusing unchanged baselines."""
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

from common import EARLY, IDS, MODEL, OUT, ROOT, protocol, read, require, sha, write

os.environ.setdefault("LSS_PROJECT_ROOT", str(ROOT))
os.environ.setdefault("LSS_FROZEN_SRC", str(EARLY / "code_snapshot/src"))
sys.path.insert(0, str(EARLY / "code_snapshot/src"))
spec = importlib.util.spec_from_file_location("ae20_between_prior_physical_runner",
                                               EARLY / "code_snapshot/run.py")
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)
physical = prior.physical


def preflight() -> tuple[dict, dict, dict]:
    declaration = protocol()
    frozen = read(OUT / "frozen_designs.json")
    manifest = read(OUT / "source_manifest.json")
    require(frozen["status"] == "frozen_before_intervention_physics" and
            frozen["protocol_sha256"] == sha(OUT / "protocol.json") and
            frozen["calibration_sha256"] == sha(OUT / "calibration.json") and
            frozen["selection_sha256"] == sha(OUT / "selection.json") and
            frozen["source_manifest_sha256"] == sha(OUT / "source_manifest.json") and
            manifest["protocol_sha256"] == sha(OUT / "protocol.json") and
            manifest["calibration_sha256"] == sha(OUT / "calibration.json") and
            manifest["selection_sha256"] == sha(OUT / "selection.json") and
            manifest["prior_physical_runner_sha256"] == sha(EARLY / "code_snapshot/run.py") and
            manifest["prior_physical_helper_sha256"] == sha(physical.__file__) and
            sha(MODEL) == declaration["model"]["checkpoint_sha256"],
            "Frozen AE20 source/design identity changed")
    for entry in manifest["files"]:
        require(sha(OUT / manifest["snapshot_root"] / entry["path"]) == entry["sha256"],
                f"Frozen AE20 source changed: {entry['path']}")
    designs = frozen["designs"]
    require(len(designs) == 144 and frozen["logical_intervention_count"] == 144 and
            len({row["design_id"] for row in designs}) == 144 and
            frozen["reused_baseline_count"] == 6 and
            len(frozen["new_physical_run_ids"]) == frozen["new_physical_run_count"],
            "Frozen AE20 matrix incomplete")
    by_id = {row["design_id"]: row for row in designs}
    for row in designs:
        source = declaration["inputs"][str(row["trajectory_id"])]
        require(row["network_sha256"] == source["original"]["original_network"]["sha256"],
                f"Frozen graph is not original: {row['design_id']}")
        for kind in ("network", "script"):
            require(sha(OUT / row[f"{kind}_path"]) == row[f"{kind}_sha256"],
                    f"Frozen input changed: {row['design_id']}/{kind}")
        representative = by_id[row["physical_run_id"]]
        require((row["network_sha256"], row["script_sha256"]) ==
                (representative["network_sha256"], representative["script_sha256"]),
                f"Inexact deduplication: {row['design_id']}")
        if row["reused_prior"] is not None:
            reused = row["reused_prior"]
            require(sha(reused["result_path"]) == reused["result_sha256"] and
                    sha(reused["trajectory_path"]) == reused["trajectory_sha256"],
                    f"Exact prior physical reuse changed: {row['design_id']}")
    expected = [row["design_id"] for row in designs
                if row["physical_run_id"] == row["design_id"] and
                row["reused_prior"] is None]
    require(frozen["new_physical_run_ids"] == expected,
            "New physical run identity/order changed")
    for index in IDS:
        source = declaration["inputs"][str(index)]
        baseline = source["baseline"]
        require(sha(source["reference"]["path"]) == source["reference"]["sha256"] and
                sha(baseline["trajectory_path"]) == baseline["trajectory_sha256"] and
                sha(baseline["result_path"]) == baseline["result_sha256"],
                f"Prior original baseline/reference changed: {index}")
    require(not (OUT / "runs").exists() and not (OUT / "run_batch.json").exists(),
            "AE20 physical verification already started")
    return declaration, frozen, manifest


def failed_unrun(row: dict, reason: str) -> dict:
    did = row["design_id"]
    folder = OUT / "runs" / did
    folder.mkdir()
    result = {"design_id": did, "trajectory_id": row["trajectory_id"],
              "status": "not_run", "valid": False, "error": reason,
              "job_id": os.environ.get("PBS_JOBID"), "frames_valid": 0,
              "frames_total": 101, "network_sha256": row["network_sha256"],
              "script_sha256": row["script_sha256"]}
    write(folder / "result.json", result)
    return result


def main() -> None:
    argument = argparse.ArgumentParser()
    argument.add_argument("output_root", type=Path)
    require(argument.parse_args().output_root.resolve() == OUT,
            "Unexpected AE20 between-original output root")
    declaration, frozen, _ = preflight()
    OUT.joinpath("runs").mkdir()
    by_id = {row["design_id"]: row for row in frozen["designs"]}
    write(OUT / "run_batch.json", {
        "job_id": os.environ.get("PBS_JOBID"), "started_at_unix": time.time(),
        "protocol_sha256": sha(OUT / "protocol.json"),
        "calibration_sha256": sha(OUT / "calibration.json"),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "runner_sha256": sha(__file__),
        "prior_physical_runner_sha256": sha(EARLY / "code_snapshot/run.py"),
        "prior_physical_helper_sha256": sha(physical.__file__),
        "planned_logical_design_ids": list(by_id),
        "planned_new_physical_run_ids": frozen["new_physical_run_ids"],
        "planned_input_sha256": {did: {"network": by_id[did]["network_sha256"],
                                       "script": by_id[did]["script_sha256"]}
                                 for did in frozen["new_physical_run_ids"]},
        "max_workers": 4})
    geometry = {}
    common = {}
    for index in IDS:
        source = declaration["inputs"][str(index)]
        geometry[index] = physical.original_geometry(Path(source["original"]["original_network"]["path"]))
        with np.load(source["baseline"]["trajectory_path"], allow_pickle=False) as saved:
            common[index] = tuple(saved[key].copy() for key in
                                  ("positions", "velocities", "boxes", "steps"))
        require(common[index][0].shape[0] == 101 and
                np.array_equal(common[index][3], np.arange(101) * 200),
                f"Original baseline cadence invalid: {index}")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(prior.run_one, OUT, by_id[did],
                               geometry[by_id[did]["trajectory_id"]],
                               common[by_id[did]["trajectory_id"]]): did
                   for did in frozen["new_physical_run_ids"]}
        for future in concurrent.futures.as_completed(futures):
            did = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = failed_unrun(by_id[did], f"Uncaught {type(error).__name__}: {error}")
            results[did] = result
            pd.DataFrame(results.values()).to_csv(OUT / "design_progress.csv", index=False)
            print(did, result["status"], flush=True)
    valid_logical = 0
    for row in frozen["designs"]:
        if row["reused_prior"] is not None:
            valid_logical += bool(read(row["reused_prior"]["result_path"])["valid"])
        else:
            valid_logical += bool(results[row["physical_run_id"]]["valid"])
    write(OUT / "run_complete.json", {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "logical_interventions_total": 144,
        "logical_interventions_valid": valid_logical,
        "logical_interventions_invalid": 144 - valid_logical,
        "new_physical_runs_total": frozen["new_physical_run_count"],
        "new_physical_runs_recorded": len(results),
        "new_physical_runs_valid": sum(bool(row["valid"]) for row in results.values()),
        "reused_baselines_total": 6,
        "finished_at_unix": time.time()})


if __name__ == "__main__":
    main()
