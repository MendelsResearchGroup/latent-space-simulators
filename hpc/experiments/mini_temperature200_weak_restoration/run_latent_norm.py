"""Verify frozen response-blind initial-latent-norm restorations."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
spec = importlib.util.spec_from_file_location(
    "frozen_full_latent_physical", PARENT/"ae20_full_latent_followup/code_snapshot/run_full_latent.py")
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
physical = full.physical
PRIOR = {"parent": PARENT, "ae20_full": PARENT/"ae20_full_latent_followup",
         "autonomous": PARENT/"autonomous_followup"}
PRIMARY = "p_boundary_fit_30_499"
METRICS = (PRIMARY, "p_boundary_endpoint_499", "p_box_fit_30_499")


def prior_data(protocol: dict) -> tuple[dict, dict]:
    declared = {entry["directory"]: entry for entry in protocol["prior_studies"]}
    if set(declared) != {"", "ae20_full_latent_followup", "autonomous_followup"}:
        raise ValueError("Prior physical study set changed")
    frozen, results = {}, {}
    for origin, root in PRIOR.items():
        key = "" if origin == "parent" else root.name
        entry = declared[key]
        if physical.sha(root/"frozen_designs.json") != entry["frozen_designs_sha256"] or \
           physical.sha(root/"physical_results.csv") != entry["physical_results_sha256"]:
            raise ValueError(f"Prior frozen matrix or physical result changed: {origin}")
        source_manifest = json.loads((root/"source_manifest.json").read_text())
        for row in source_manifest["files"]:
            if physical.sha(root/source_manifest["snapshot_root"]/row["path"]) != row["sha256"]:
                raise ValueError(f"Prior source snapshot changed: {origin}/{row['path']}")
        frozen[origin] = json.loads((root/"frozen_designs.json").read_text())
        results[origin] = pd.read_csv(root/"physical_results.csv").to_dict("records")
    if physical.sha(PARENT/"protocol.json") != protocol["parent_protocol_sha256"] or \
       physical.sha(PARENT/"frozen_designs.json") != protocol["parent_frozen_designs_sha256"]:
        raise ValueError("Parent protocol/physical design identity changed")
    return frozen, results


def preflight(out: Path) -> tuple[dict, dict, dict, dict]:
    protocol_path, frozen_path = out/"protocol.json", out/"frozen_designs.json"
    protocol = json.loads(protocol_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads((out/"source_manifest.json").read_text())
    if protocol["status"] != "declared_before_followup_preparation_or_physics" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != physical.sha(protocol_path):
        raise ValueError("Latent-norm protocol/designs not frozen together")
    if frozen["selection_sha256"] != physical.sha(out/"selection.json") or \
       frozen["source_manifest_sha256"] != physical.sha(out/"source_manifest.json") or \
       manifest["protocol_sha256"] != physical.sha(protocol_path):
        raise ValueError("Frozen latent-norm selection/source changed")
    if FROZEN_SRC != (out/manifest["snapshot_root"]/"src").resolve():
        raise ValueError("Frozen latent-norm source import path differs")
    for row in manifest["files"]:
        if physical.sha(out/manifest["snapshot_root"]/row["path"]) != row["sha256"]:
            raise ValueError(f"Latent-norm source snapshot changed: {row['path']}")
    for model in protocol["models"]:
        if physical.sha(ROOT/model["checkpoint"]) != model["checkpoint_sha256"]:
            raise ValueError(f"Frozen latent-norm checkpoint changed: {model['name']}")
        if manifest["model_sha256"][model["name"]] != model["checkpoint_sha256"]:
            raise ValueError(f"Frozen latent-norm model manifest changed: {model['name']}")
    if manifest["data_manifest_sha256"] != physical.sha(physical.DATA_MANIFEST):
        raise ValueError("Frozen dataset manifest changed")
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    if manifest["parent_source_manifest_sha256"] != physical.sha(PARENT/"source_manifest.json"):
        raise ValueError("Parent source manifest changed")
    if physical.sha(physical.LMP) != parent_manifest["lammps_wrapper_sha256"] or \
       physical.sha(physical.BINARY) != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen physical runtime changed")
    prior_frozen, prior_results = prior_data(protocol)
    for origin, root in PRIOR.items():
        if manifest["prior_frozen_designs_sha256"][origin] != physical.sha(root/"frozen_designs.json") or \
           manifest["prior_physical_results_sha256"][origin] != physical.sha(root/"physical_results.csv") or \
           frozen["prior_frozen_designs_sha256"][origin] != physical.sha(root/"frozen_designs.json") or \
           frozen["prior_physical_results_sha256"][origin] != physical.sha(root/"physical_results.csv"):
            raise ValueError(f"Frozen latent-norm prior reference changed: {origin}")
    if len(frozen["conditions"]) != len(protocol["cohort_ids"])*len(protocol["arms"]) or \
       len(frozen["designs"]) > len(frozen["conditions"]):
        raise ValueError("Latent-norm condition/design count changed")
    for index in protocol["cohort_ids"]:
        arms = sorted(row["arm"] for row in frozen["conditions"] if row["trajectory_id"] == index)
        if arms != sorted(protocol["arms"]):
            raise ValueError(f"Latent-norm arm identity changed: {index}")
    design_maps = {origin: {row["design_id"]: row for row in study["designs"]}
                   for origin, study in prior_frozen.items()}
    design_maps["followup"] = {row["design_id"]: row for row in frozen["designs"]}
    if any(set(design_maps["followup"]) & set(design_maps[origin]) for origin in PRIOR):
        raise ValueError("New design ID collides with prior study")
    for original in prior_frozen["parent"]["originals"]:
        for kind in ("network", "script", "trajectory"):
            if physical.sha(Path(original[f"original_{kind}_path"])) != original[f"original_{kind}_sha256"]:
                raise ValueError(f"Original {kind} changed: {original['trajectory_id']}")
    for condition in frozen["conditions"]:
        origin, did = condition["origin"], condition["design_id"]
        if origin not in design_maps or did not in design_maps[origin]:
            raise ValueError(f"Unknown target origin/design: {origin}/{did}")
        design = design_maps[origin][did]
        if int(design["trajectory_id"]) != int(condition["trajectory_id"]) or design["source"] != "stiffness_low":
            raise ValueError(f"Target source/network identity mismatch: {did}")
        if sorted(tuple(pair) for pair in condition["pairs"]) != sorted(tuple(row["pair"]) for row in design["changes"]):
            raise ValueError(f"Frozen target pair set differs from design: {did}")
        base = out if origin == "followup" else PRIOR[origin]
        for kind in ("network", "script"):
            if physical.sha(base/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Target {kind} changed: {origin}/{did}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if physical.sha(out/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"New physical {kind} changed: {design['design_id']}")
    parent_batch = json.loads((PARENT/"run_batch.json").read_text())
    if parent_batch["frozen_designs_sha256"] != physical.sha(PARENT/"frozen_designs.json"):
        raise ValueError("Parent physical batch changed")
    if (out/"runs").exists():
        raise FileExistsError("Latent-norm physical runs already exist")
    return protocol, frozen, prior_frozen, prior_results


def collect(out: Path, protocol: dict, frozen: dict, prior_frozen: dict,
            prior_results: dict) -> None:
    baselines_controls = [dict(row, origin="parent") for row in prior_results["parent"]
                          if row["arm"] in ("baseline", "random")]
    if len(baselines_controls) != 63:
        raise ValueError("Expected three original baselines and sixty controls")
    baselines = {index: next(row for row in baselines_controls
                             if row["trajectory_id"] == index and row["arm"] == "baseline")
                 for index in protocol["cohort_ids"]}
    controls = {index: [row for row in baselines_controls
                        if row["trajectory_id"] == index and row["arm"] == "random"]
                for index in protocol["cohort_ids"]}
    design_maps = {origin: {row["design_id"]: row for row in study["designs"]}
                   for origin, study in prior_frozen.items()}
    design_maps["followup"] = {row["design_id"]: row for row in frozen["designs"]}
    rows, comparisons = [dict(row) for row in baselines_controls], []
    for condition in frozen["conditions"]:
        index, origin, did = int(condition["trajectory_id"]), condition["origin"], condition["design_id"]
        root = out if origin == "followup" else PRIOR[origin]
        design = design_maps[origin][did]
        result_path = root/"runs"/did/"result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else dict(
            status="failed", valid=False, error="Missing result.json")
        valid = bool(result.get("valid") and baselines[index]["valid"])
        row = dict(condition_id=f"stiffness_low_{index}_{condition['arm']}_-1",
                   **condition, valid=valid, physical_valid=bool(result.get("valid")),
                   status=result["status"], error=result.get("error") or
                   (None if baselines[index]["valid"] else "Parent baseline invalid"),
                   geometry_valid=result.get("geometry_valid", False),
                   geometry_frames_checked=result.get("geometry_frames_checked", 0),
                   network_sha256=design["network_sha256"], script_sha256=design["script_sha256"],
                   trajectory_sha256=result.get("trajectory_sha256"),
                   source_result_path=str(result_path),
                   source_result_sha256=physical.sha(result_path) if result_path.exists() else None)
        for metric in METRICS:
            row[metric] = result.get(metric)
            row[f"delta_{metric}"] = float(result[metric]-baselines[index][metric]) if valid else None
        for key in ("frames_valid", "frames_total", "boundary_fit_valid_frames",
                    "boundary_fit_total_frames", "box_fit_valid_frames", "box_fit_total_frames"):
            row[key] = result.get(key)
        rows.append(row)
        random = controls[index]
        good = [item for item in random if item["valid"]]
        deltas = [float(item[f"delta_{PRIMARY}"]) for item in good]
        complete = bool(valid and len(good) == 20)
        delta = row[f"delta_{PRIMARY}"]
        below = sum(x < delta for x in deltas) if delta is not None else None
        ge = sum(x >= delta for x in deltas) if delta is not None else None
        comparisons.append(dict(trajectory_id=index, arm=condition["arm"],
            target_design_id=did, target_origin=origin, target_valid=valid,
            random_valid=len(good), random_total=20, comparison_complete=complete,
            target_delta_p=delta, random_mean=float(np.mean(deltas)) if deltas else None,
            random_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
            random_median=float(np.median(deltas)) if deltas else None,
            random_deltas=deltas, count_random_strictly_below=below,
            count_random_greater_equal=ge, random_rank_tail_p=(1+ge)/21 if complete else None,
            target_minus_random_mean=delta-float(np.mean(deltas)) if complete else None,
            error=row["error"]))
    pd.DataFrame(rows).to_csv(out/"physical_results.csv", index=False)
    pd.DataFrame([{key: json.dumps(value) if isinstance(value, list) else value
                   for key, value in item.items()} for item in comparisons]).to_csv(
                       out/"arm_comparisons.csv", index=False)
    arms = []
    for arm in protocol["arms"]:
        items = [row for row in comparisons if row["arm"] == arm]
        complete = all(row["comparison_complete"] for row in items)
        advantage = float(np.mean([row["target_minus_random_mean"] for row in items])) if complete else None
        positive = bool(complete and all(row["target_delta_p"] > 0 for row in items))
        above95 = bool(complete and all(row["count_random_strictly_below"] > 19 for row in items))
        arms.append(dict(arm=arm, networks_valid=sum(row["comparison_complete"] for row in items),
                         networks_total=len(protocol["cohort_ids"]),
                         all_target_changes_positive=positive,
                         all_targets_above_95pct_random=above95,
                         mean_target_minus_random_mean=advantage,
                         declared_criterion_met=bool(complete and positive and above95 and advantage >= .01)))
    new_results = [json.loads((out/"runs"/d["design_id"]/"result.json").read_text())
                   for d in frozen["designs"]]
    summary = dict(status="collected", job_id=os.environ.get("PBS_JOBID"),
        protocol_sha256=physical.sha(out/"protocol.json"),
        frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        selection_sha256=physical.sha(out/"selection.json"),
        source_manifest_sha256=physical.sha(out/"source_manifest.json"),
        new_designs_total=len(new_results),
        new_designs_valid=sum(bool(row.get("valid")) for row in new_results),
        target_origin_counts=dict(Counter(row["origin"] for row in frozen["conditions"])),
        conditions_total=len(rows), conditions_valid=sum(bool(row["valid"]) for row in rows),
        baseline_control_valid=sum(bool(row["valid"]) for row in baselines_controls),
        baseline_control_total=63, comparisons=comparisons, arms=arms,
        prior_studies=protocol["prior_studies"],
        physical_results_sha256=physical.sha(out/"physical_results.csv"),
        arm_comparisons_sha256=physical.sha(out/"arm_comparisons.csv"),
        collector_sha256=physical.sha(Path(__file__)))
    physical.dump(out/"summary.json", summary)
    print(json.dumps(dict(new_designs_valid=summary["new_designs_valid"],
        new_designs_total=summary["new_designs_total"],
        target_origin_counts=summary["target_origin_counts"],
        conditions_valid=summary["conditions_valid"],
        conditions_total=summary["conditions_total"])), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    out = parser.parse_args().output_root.resolve()
    torch.set_num_threads(1)
    protocol, frozen, prior_frozen, prior_results = preflight(out)
    parent_batch = json.loads((PARENT/"run_batch.json").read_text())
    parent_designs = {row["design_id"]: row for row in prior_frozen["parent"]["designs"]}
    sides, geometry = {}, {}
    for index in protocol["cohort_ids"]:
        sides[index] = {name: np.asarray(ids, dtype=int)
                        for name, ids in parent_batch["fixed_side_indices"][str(index)].items()}
        baseline = next(row for row in prior_frozen["parent"]["conditions"]
                        if row["trajectory_id"] == index and row["arm"] == "baseline")
        geometry[index] = physical.original_geometry(
            PARENT/parent_designs[baseline["design_id"]]["network_path"])
    (out/"runs").mkdir()
    physical.dump(out/"run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        parent_run_batch_sha256=physical.sha(PARENT/"run_batch.json"),
        planned_new_design_ids=[row["design_id"] for row in frozen["designs"]], max_workers=4))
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
    collect(out, protocol, frozen, prior_frozen, prior_results)


if __name__ == "__main__":
    main()
