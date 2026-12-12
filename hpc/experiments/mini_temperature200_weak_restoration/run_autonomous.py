"""Verify frozen autonomous-position gradient targets with the parent physical protocol."""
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
FULL = PARENT / "ae20_full_latent_followup"
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
spec = importlib.util.spec_from_file_location("frozen_full_latent_physical", FULL/"code_snapshot/run_full_latent.py")
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
physical = full.physical


def preflight(out: Path) -> tuple[dict, dict, dict]:
    protocol_path, frozen_path = out/"protocol.json", out/"frozen_designs.json"
    protocol, frozen = json.loads(protocol_path.read_text()), json.loads(frozen_path.read_text())
    manifest = json.loads((out/"source_manifest.json").read_text())
    parent_frozen = json.loads((PARENT/"frozen_designs.json").read_text())
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    full_manifest = json.loads((FULL/"source_manifest.json").read_text())
    if protocol["status"] != "declared_before_followup_preparation_or_physics" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != physical.sha(protocol_path):
        raise ValueError("Autonomous protocol/designs not frozen together")
    if physical.sha(PARENT/"protocol.json") != protocol["parent_protocol_sha256"] or \
       physical.sha(PARENT/"frozen_designs.json") != protocol["parent_frozen_designs_sha256"] or \
       frozen["parent_frozen_designs_sha256"] != protocol["parent_frozen_designs_sha256"] or \
       physical.sha(PARENT/"summary.json") != protocol["parent_results_sha256_at_declaration"]:
        raise ValueError("Declared parent protocol/designs/results changed")
    if frozen["selection_sha256"] != physical.sha(out/"selection.json") or \
       frozen["source_manifest_sha256"] != physical.sha(out/"source_manifest.json"):
        raise ValueError("Frozen autonomous selection/source changed")
    if manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       manifest["parent_source_manifest_sha256"] != physical.sha(PARENT/"source_manifest.json") or \
       manifest["parent_frozen_designs_sha256"] != physical.sha(PARENT/"frozen_designs.json"):
        raise ValueError("Autonomous source manifest parent reference changed")
    if FROZEN_SRC != (out/manifest["snapshot_root"]/"src").resolve():
        raise ValueError("Frozen autonomous source import path differs")
    for entry in manifest["files"]:
        if physical.sha(out/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Autonomous code snapshot changed: {entry['path']}")
    for entry in full_manifest["files"]:
        if physical.sha(FULL/full_manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Full-readout source snapshot changed: {entry['path']}")
    for entry in parent_manifest["files"]:
        if physical.sha(PARENT/parent_manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Parent source snapshot changed: {entry['path']}")
    model = protocol["model"]
    for path_key, hash_key in (("checkpoint", "checkpoint_sha256"),
                               ("recipe_path", "recipe_sha256"),
                               ("ae_checkpoint", "ae_checkpoint_sha256")):
        if physical.sha(ROOT/model[path_key]) != model[hash_key]:
            raise ValueError(f"Frozen autonomous model artifact changed: {path_key}")
    if manifest["propagator_sha256"] != model["checkpoint_sha256"] or \
       manifest["propagator_recipe_sha256"] != model["recipe_sha256"] or \
       manifest["data_manifest_sha256"] != physical.sha(physical.DATA_MANIFEST):
        raise ValueError("Autonomous model/source manifest changed")
    if physical.sha(physical.LMP) != parent_manifest["lammps_wrapper_sha256"] or \
       physical.sha(physical.BINARY) != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen LAMMPS runtime changed")
    expected = len(protocol["cohort_ids"])*len(protocol["arms"])
    if len(frozen["conditions"]) != expected or len(frozen["designs"]) > expected:
        raise ValueError("Autonomous condition/design count changed")
    parent_designs = {row["design_id"]: row for row in parent_frozen["designs"]}
    new_designs = {row["design_id"]: row for row in frozen["designs"]}
    if set(parent_designs) & set(new_designs):
        raise ValueError("New design collides with parent design")
    for index in protocol["cohort_ids"]:
        if sorted(row["arm"] for row in frozen["conditions"] if row["trajectory_id"] == index) != sorted(protocol["arms"]):
            raise ValueError(f"Autonomous arm identity changed: {index}")
    for original in parent_frozen["originals"]:
        for kind in ("network", "script", "trajectory"):
            if physical.sha(Path(original[f"original_{kind}_path"])) != original[f"original_{kind}_sha256"]:
                raise ValueError(f"Original {kind} changed: {original['trajectory_id']}")
    for condition in frozen["conditions"]:
        key = condition["design_id"]
        if condition["origin"] == "parent":
            if key not in parent_designs:
                raise ValueError("Reused parent design missing")
            design = parent_designs[key]
            for kind in ("network", "script"):
                if physical.sha(PARENT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                    raise ValueError(f"Reused parent {kind} changed: {key}")
        elif condition["origin"] != "followup" or key not in new_designs:
            raise ValueError("Unknown autonomous design origin/identity")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if physical.sha(out/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen autonomous {kind} changed: {design['design_id']}")
    parent_batch = json.loads((PARENT/"run_batch.json").read_text())
    parent_summary = json.loads((PARENT/"summary.json").read_text())
    if parent_batch["frozen_designs_sha256"] != physical.sha(PARENT/"frozen_designs.json") or \
       parent_summary["physical_results_sha256"] != physical.sha(PARENT/"physical_results.csv"):
        raise ValueError("Parent physical result provenance changed")
    if (out/"runs").exists():
        raise FileExistsError("Autonomous physical runs already exist")
    return protocol, frozen, parent_frozen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    out = parser.parse_args().output_root.resolve()
    torch.set_num_threads(1)
    protocol, frozen, parent_frozen = preflight(out)
    parent_batch = json.loads((PARENT/"run_batch.json").read_text())
    parent_designs = {row["design_id"]: row for row in parent_frozen["designs"]}
    sides, geometry = {}, {}
    for index in protocol["cohort_ids"]:
        sides[index] = {name: np.asarray(ids, dtype=int)
                        for name, ids in parent_batch["fixed_side_indices"][str(index)].items()}
        baseline = next(row for row in parent_frozen["conditions"]
                        if row["trajectory_id"] == index and row["arm"] == "baseline")
        geometry[index] = physical.original_geometry(
            PARENT/parent_designs[baseline["design_id"]]["network_path"])
    (out/"runs").mkdir()
    physical.dump(out/"run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        parent_run_batch_sha256=physical.sha(PARENT/"run_batch.json"),
        parent_physical_results_sha256=physical.sha(PARENT/"physical_results.csv"),
        planned_new_design_ids=[row["design_id"] for row in frozen["designs"]], max_workers=4,
        autonomous_adapter_sha256=physical.sha(Path(__file__))))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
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
    full.collect(out, protocol, frozen, parent_frozen)
    summary_path = out/"summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(autonomous_adapter_sha256=physical.sha(Path(__file__)),
                   autonomous_selection_sha256=physical.sha(out/"selection.json"),
                   propagator_sha256=protocol["model"]["checkpoint_sha256"],
                   ae_sha256=protocol["model"]["ae_checkpoint_sha256"])
    physical.dump(summary_path, summary)


if __name__ == "__main__":
    main()
