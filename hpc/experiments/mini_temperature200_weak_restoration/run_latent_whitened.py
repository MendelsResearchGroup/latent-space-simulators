"""Physically verify only new frozen whitened-latent restoration targets."""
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


ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
BROAD = PARENT / "latent_broad_followup"
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
spec = importlib.util.spec_from_file_location(
    "frozen_weak_physical", PARENT / "code_snapshot/run_physical.py")
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


def preflight(out: Path) -> tuple[dict, dict, dict]:
    protocol_path, frozen_path, manifest_path = (out / name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
                                  (protocol_path, frozen_path, manifest_path))
    if protocol["status"] != "declared_before_preparation_and_physical_verification" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != physical.sha(protocol_path) or \
       manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       frozen["source_manifest_sha256"] != physical.sha(manifest_path) or \
       frozen["selection_sha256"] != physical.sha(out / "selection.json"):
        raise ValueError("Whitened metric, selection or physical inputs are not frozen")
    if FROZEN_SRC != (out / manifest["snapshot_root"] / "src").resolve():
        raise ValueError("Frozen source import path differs")
    for entry in manifest["files"]:
        if physical.sha(out / manifest["snapshot_root"] / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Whitened frozen code changed: {entry['path']}")
    for key, path in (("broad_protocol", BROAD / "protocol.json"),
                      ("broad_frozen_designs", BROAD / "frozen_designs.json"),
                      ("broad_source_manifest", BROAD / "source_manifest.json"),
                      ("broad_weak_edge_scores", BROAD / "weak_edge_scores.csv"),
                      ("parent_source_manifest", PARENT / "source_manifest.json"),
                      ("parent_runner", PARENT / "code_snapshot/run_physical.py")):
        expected = protocol[f"{key}_sha256"]
        if physical.sha(path) != expected or manifest[f"{key}_sha256"] != expected:
            raise ValueError(f"Frozen {key} changed")
    if physical.sha(physical.DATA_MANIFEST) != manifest["data_manifest_sha256"]:
        raise ValueError("Original data manifest changed")
    for name in ("metric", "training_embeddings"):
        digest = physical.sha(out / f"{name}.json")
        if digest != manifest[f"{name}_sha256"]:
            raise ValueError(f"Frozen {name} changed")
    if frozen["metric_sha256"] != manifest["metric_sha256"]:
        raise ValueError("Whitening metric differs from frozen selection")
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    if physical.sha(physical.LMP) != parent_manifest["lammps_wrapper_sha256"] or \
       physical.sha(physical.BINARY) != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen LAMMPS runtime changed")
    for model in protocol["models"]:
        if physical.sha(ROOT / model["checkpoint"]) != model["checkpoint_sha256"] or \
           manifest["model_sha256"][model["name"]] != model["checkpoint_sha256"]:
            raise ValueError("Frozen whitening AE changed")
    broad_frozen = json.loads((BROAD / "frozen_designs.json").read_text())
    broad_designs = {row["design_id"]: row for row in broad_frozen["designs"]}
    new_designs = {row["design_id"]: row for row in frozen["designs"]}
    if len(new_designs) != len(frozen["designs"]) or set(new_designs) & set(broad_designs):
        raise ValueError("Duplicate or colliding new target design IDs")
    if protocol["cohort_ids"] != json.loads((BROAD / "protocol.json").read_text())["cohort_ids"] or \
       len(frozen["conditions"]) != protocol["target_conditions_total"] or \
       protocol["target_conditions_total"] != 16:
        raise ValueError("Whitened cohort/condition matrix changed")
    if sorted(row["trajectory_id"] for row in frozen["conditions"]) != protocol["cohort_ids"]:
        raise ValueError("One whitened target per original required")
    for condition in frozen["conditions"]:
        if condition["arm"] != protocol["primary_arm"] or condition["trial"] != -1:
            raise ValueError("Unexpected whitened target arm/trial")
        origin, did = condition["origin"], condition["design_id"]
        if origin not in ("broad", "followup"):
            raise ValueError("Unknown whitened target origin")
        design = (broad_designs if origin == "broad" else new_designs)[did]
        if design["trajectory_id"] != condition["trajectory_id"] or \
           sorted(tuple(pair) for pair in condition["pairs"]) != sorted(
               tuple(change["pair"]) for change in design["changes"]):
            raise ValueError(f"Whitened target/design mismatch: {did}")
        base = BROAD if origin == "broad" else out
        for kind in ("network", "script"):
            if physical.sha(base / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Whitened target input changed: {did}/{kind}")
    used_new = {row["design_id"] for row in frozen["conditions"]
                if row["origin"] == "followup"}
    if set(new_designs) != used_new:
        raise ValueError("New target design set differs from frozen conditions")
    broad_originals = {row["trajectory_id"]: row for row in broad_frozen["originals"]}
    broad_batch = json.loads((BROAD / "run_batch.json").read_text())
    if broad_batch["frozen_designs_sha256"] != physical.sha(BROAD / "frozen_designs.json"):
        raise ValueError("Broad physical batch identity changed")
    if set(protocol["cohort_ids"]) - set(broad_originals) or \
       set(map(int, broad_batch["fixed_side_indices"])) != set(broad_originals):
        raise ValueError("Broad originals/side indices changed")
    for index in protocol["cohort_ids"]:
        for kind in ("network", "script", "trajectory"):
            original = broad_originals[index]
            if physical.sha(Path(original[f"original_{kind}_path"])) != original[f"original_{kind}_sha256"]:
                raise ValueError(f"Original {kind} changed: {index}")
    if (out / "runs").exists():
        raise FileExistsError("Whitened physical runs already exist")
    return protocol, frozen, broad_frozen


def run(out: Path) -> None:
    protocol, frozen, broad_frozen = preflight(out)
    broad_designs = {row["design_id"]: row for row in broad_frozen["designs"]}
    broad_batch_path = BROAD / "run_batch.json"
    broad_batch = json.loads(broad_batch_path.read_text())
    geometry, sides = {}, {}
    for index in protocol["cohort_ids"]:
        baseline = next(row for row in broad_frozen["conditions"]
                        if row["trajectory_id"] == index and row["arm"] == "baseline")
        geometry[index] = physical.original_geometry(
            BROAD / broad_designs[baseline["design_id"]]["network_path"])
        sides[index] = {key: np.asarray(value, dtype=int) for key, value in
                        broad_batch["fixed_side_indices"][str(index)].items()}
    (out / "runs").mkdir()
    physical.dump(out / "run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), frozen_designs_sha256=physical.sha(out / "frozen_designs.json"),
        broad_run_batch_sha256=physical.sha(broad_batch_path),
        broad_frozen_designs_sha256=physical.sha(BROAD / "frozen_designs.json"),
        parent_physical_runner_sha256=physical.sha(PARENT / "code_snapshot/run_physical.py"),
        planned_new_design_ids=[row["design_id"] for row in frozen["designs"]],
        max_workers=4))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(physical.run_one, out, design,
                               sides[design["trajectory_id"]],
                               geometry[design["trajectory_id"]]): design["design_id"]
                   for design in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                did = futures[future]
                row = dict(design_id=did, status="failed", valid=False,
                           error=f"Uncaught {type(error).__name__}: {error}")
                directory = out / "runs" / did
                directory.mkdir(exist_ok=True)
                physical.dump(directory / "result.json", row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / "design_progress.csv", index=False)
            print(row["design_id"], row["status"], flush=True)
    physical.dump(out / "run_complete.json", dict(job_id=os.environ.get("PBS_JOBID"),
        finished_at_unix=time.time(), designs_total=len(rows),
        designs_valid=sum(bool(row["valid"]) for row in rows),
        designs_failed=sum(not row["valid"] for row in rows)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    run(parser.parse_args().output_root.resolve())


if __name__ == "__main__":
    main()
