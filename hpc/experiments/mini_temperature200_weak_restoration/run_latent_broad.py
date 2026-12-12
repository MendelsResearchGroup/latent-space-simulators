"""Verify the frozen broad latent-influence restoration matrix once."""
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
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
spec = importlib.util.spec_from_file_location("frozen_weak_physical", PARENT/"code_snapshot/run_physical.py")
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


def preflight(out: Path) -> tuple[dict, dict]:
    protocol_path, frozen_path, manifest_path = (out/name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
        (protocol_path, frozen_path, manifest_path))
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != physical.sha(protocol_path):
        raise ValueError("Broad physical designs/protocol not frozen together")
    if frozen["selection_sha256"] != physical.sha(out/"selection.json") or \
       frozen["source_manifest_sha256"] != physical.sha(manifest_path):
        raise ValueError("Broad selection/source manifest changed after freezing")
    if manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       manifest["parent_source_manifest_sha256"] != protocol["parent_source_manifest_sha256"]:
        raise ValueError("Broad source manifest protocol changed")
    for row in manifest["files"]:
        if physical.sha(out/manifest["snapshot_root"]/row["path"]) != row["sha256"]:
            raise ValueError(f"Broad frozen source changed: {row['path']}")
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    if manifest["parent_source_manifest_sha256"] != physical.sha(PARENT/"source_manifest.json"):
        raise ValueError("Parent source manifest changed")
    if FROZEN_SRC != (out/manifest["snapshot_root"]/"src").resolve() or \
       physical.sha(PARENT/"code_snapshot/run_physical.py") != next(
           row["sha256"] for row in parent_manifest["files"] if row["path"] == "run_physical.py"):
        raise ValueError("Parent physical scorer/source changed")
    if physical.sha(PARENT/"code_snapshot/run_physical.py") != protocol["parent_runner_sha256"]:
        raise ValueError("Protocol parent physical scorer changed")
    if manifest["lammps_wrapper_sha256"] != parent_manifest["lammps_wrapper_sha256"] or \
       manifest["lammps_binary_sha256"] != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Declared LAMMPS identity changed")
    if physical.sha(physical.DATA_MANIFEST) != manifest["data_manifest_sha256"] or \
       physical.sha(physical.LMP) != parent_manifest["lammps_wrapper_sha256"] or \
       physical.sha(physical.BINARY) != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen physical data/runtime changed")
    for model in protocol["models"]:
        if physical.sha(ROOT/model["checkpoint"]) != model["checkpoint_sha256"] or \
           manifest["model_sha256"][model["name"]] != model["checkpoint_sha256"]:
            raise ValueError(f"Frozen ranking model changed: {model['name']}")
    ids = list(protocol["cohort_ids"]) + list(protocol["ancillary_ids"])
    if len(ids) != len(set(ids)) or len(protocol["cohort_ids"]) != 16 or protocol["ancillary_ids"] != [92]:
        raise ValueError("Broad cohort identity changed")
    if len(frozen["conditions"]) != protocol["conditions_total"] or \
       protocol["conditions_total"] != 402:
        raise ValueError("Broad condition count changed")
    originals = {int(row["trajectory_id"]): row for row in frozen["originals"]}
    if set(originals) != set(ids):
        raise ValueError("Broad original identity changed")
    records = json.loads(physical.DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    for index, row in originals.items():
        if row["source"] != "stiffness_low" or int(row["thermal_seed"]) != 904298+index:
            raise ValueError(f"Original source/thermal seed changed: {index}")
        for kind in ("network", "script", "trajectory"):
            if physical.sha(Path(row[f"original_{kind}_path"])) != row[f"original_{kind}_sha256"]:
                raise ValueError(f"Original {kind} changed: {index}")
        if records[index]["trajectory_sha256"] != row["original_trajectory_sha256"]:
            raise ValueError(f"Dataset trajectory changed: {index}")
    designs = {row["design_id"]: row for row in frozen["designs"]}
    if len(designs) != len(frozen["designs"]):
        raise ValueError("Duplicate broad design ID")
    for design in designs.values():
        if design["source"] != "stiffness_low" or design["trajectory_id"] not in originals:
            raise ValueError("Invalid broad design source/network")
        for kind in ("network", "script"):
            if physical.sha(out/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen {kind} changed: {design['design_id']}")
    for index in ids:
        conditions = [row for row in frozen["conditions"] if row["trajectory_id"] == index]
        expected = {"baseline": 1, "random": 20, **{arm: 1 for arm in protocol["arms"]}} \
            if index in protocol["cohort_ids"] else {"baseline": 1, "ancillary_all_weak": 1}
        counts = {arm: sum(row["arm"] == arm for row in conditions) for arm in expected}
        if counts != expected or len(conditions) != sum(expected.values()):
            raise ValueError(f"Broad frozen arm matrix changed: {index}")
        for row in conditions:
            if row["design_id"] not in designs or designs[row["design_id"]]["trajectory_id"] != index:
                raise ValueError(f"Condition references wrong design: {index}/{row['arm']}")
            if sorted(tuple(pair) for pair in row["pairs"]) != sorted(
                    tuple(change["pair"]) for change in designs[row["design_id"]]["changes"]):
                raise ValueError(f"Condition pair set changed: {index}/{row['arm']}")
    if (out/"runs").exists():
        raise FileExistsError("Broad physical runs already exist")
    return protocol, frozen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    out = parser.parse_args().output_root.resolve()
    torch.set_num_threads(1)
    protocol, frozen = preflight(out)
    records = json.loads(physical.DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    designs = {row["design_id"]: row for row in frozen["designs"]}
    sides, geometry = {}, {}
    for index in [*protocol["cohort_ids"], *protocol["ancillary_ids"]]:
        source = torch.load(records[index]["trajectory_path"], map_location="cpu", weights_only=False)
        if len(source) < 500:
            raise ValueError(f"Original trajectory lacks 500 frames: {index}")
        source0 = source[0].clone()
        source0.x = source0.x.double()
        sides[index] = physical.directional_side_indices_from_box(source0, quantile=.10)
        baseline = next(row for row in frozen["conditions"] if row["trajectory_id"] == index
                        and row["arm"] == "baseline")
        geometry[index] = physical.original_geometry(out/designs[baseline["design_id"]]["network_path"])
        if source0.x.shape[0] != len(geometry[index][0]):
            raise ValueError(f"Original geometry/trajectory atom count differs: {index}")
        del source, source0
    (out/"runs").mkdir()
    physical.dump(out/"run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        protocol_sha256=physical.sha(out/"protocol.json"), runner_sha256=physical.sha(Path(__file__)),
        parent_physical_runner_sha256=physical.sha(PARENT/"code_snapshot/run_physical.py"),
        planned_design_ids=[row["design_id"] for row in frozen["designs"]], max_workers=8,
        fixed_side_indices={str(k): {name: value.tolist() for name, value in group.items()}
                            for k, group in sides.items()}))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(physical.run_one, out, design, sides[design["trajectory_id"]],
                               geometry[design["trajectory_id"]]): design["design_id"]
                   for design in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = dict(design_id=futures[future], status="failed", valid=False,
                           error=f"Uncaught {type(error).__name__}: {error}")
                directory = out/"runs"/futures[future]
                directory.mkdir(exist_ok=True)
                physical.dump(directory/"result.json", row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"design_progress.csv", index=False)
            print(row["design_id"], row["status"], flush=True)
    physical.dump(out/"run_complete.json", dict(job_id=os.environ.get("PBS_JOBID"),
        finished_at_unix=time.time(), designs_total=len(rows),
        designs_valid=sum(bool(row["valid"]) for row in rows),
        designs_failed=sum(not row["valid"] for row in rows)))
    from collect_latent_broad import collect
    collect(out)


if __name__ == "__main__":
    main()
