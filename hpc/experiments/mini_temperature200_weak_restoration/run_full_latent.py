"""Verify new AE20 full-readout targets and collect them with frozen parent controls."""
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
from graph_utils import directional_side_indices_from_box

PARENT_RUNNER = PARENT / "code_snapshot/run_physical.py"
spec = importlib.util.spec_from_file_location("parent_frozen_physical", PARENT_RUNNER)
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)
PRIMARY = "p_boundary_fit_30_499"
METRICS = (PRIMARY, "p_boundary_endpoint_499", "p_box_fit_30_499")


def preflight(out: Path) -> tuple[dict, dict, dict]:
    protocol_path, frozen_path = out/"protocol.json", out/"frozen_designs.json"
    protocol = json.loads(protocol_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    parent_frozen = json.loads((PARENT/"frozen_designs.json").read_text())
    manifest = json.loads((out/"source_manifest.json").read_text())
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != physical.sha(protocol_path):
        raise ValueError("Follow-up inputs/protocol not frozen together")
    if physical.sha(PARENT/"protocol.json") != protocol["parent_protocol_sha256"] or \
       physical.sha(PARENT/"frozen_designs.json") != frozen["parent_frozen_designs_sha256"] or \
       frozen["parent_frozen_designs_sha256"] != protocol["parent_frozen_designs_sha256"]:
        raise ValueError("Frozen parent protocol/designs changed")
    if frozen["readout_sha256"] != physical.sha(out/"readout.json") or \
       frozen["selection_sha256"] != physical.sha(out/"selection.json") or \
       frozen["source_manifest_sha256"] != physical.sha(out/"source_manifest.json"):
        raise ValueError("Frozen follow-up ranking/source changed")
    if manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       manifest["parent_source_manifest_sha256"] != physical.sha(PARENT/"source_manifest.json") or \
       manifest["parent_frozen_designs_sha256"] != physical.sha(PARENT/"frozen_designs.json"):
        raise ValueError("Follow-up source manifest parent reference changed")
    if FROZEN_SRC != (out/manifest["snapshot_root"]/"src").resolve():
        raise ValueError("Frozen follow-up source import path differs")
    for entry in manifest["files"]:
        if physical.sha(out/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Follow-up code snapshot changed: {entry['path']}")
    if physical.sha(ROOT/protocol["checkpoint"]) != protocol["checkpoint_sha256"] or \
       manifest["checkpoint_sha256"] != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen follow-up AE checkpoint changed")
    if physical.sha(physical.DATA_MANIFEST) != manifest["data_manifest_sha256"] or \
       physical.sha(physical.LMP) != parent_manifest["lammps_wrapper_sha256"] or \
       physical.sha(physical.BINARY) != parent_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen source/runtime changed")
    expected_conditions = len(protocol["cohort_ids"]) * len(protocol["arms"])
    if len(frozen["conditions"]) != expected_conditions or len(frozen["designs"]) > expected_conditions:
        raise ValueError("Follow-up condition/design count changed")
    for index in protocol["cohort_ids"]:
        if sorted(row["arm"] for row in frozen["conditions"] if row["trajectory_id"] == index) != sorted(protocol["arms"]):
            raise ValueError(f"Follow-up arm identity changed: {index}")
    parent_designs = {row["design_id"]: row for row in parent_frozen["designs"]}
    new_designs = {row["design_id"]: row for row in frozen["designs"]}
    if set(parent_designs) & set(new_designs):
        raise ValueError("New design collides with parent design")
    for entry in parent_manifest["files"]:
        if physical.sha(PARENT/parent_manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Parent code snapshot changed: {entry['path']}")
    for original in parent_frozen["originals"]:
        for kind in ("network", "script", "trajectory"):
            if physical.sha(Path(original[f"original_{kind}_path"])) != original[f"original_{kind}_sha256"]:
                raise ValueError(f"Parent original {kind} changed: {original['trajectory_id']}")
    for condition in frozen["conditions"]:
        key = condition["design_id"]
        if condition["origin"] == "parent":
            if key not in parent_designs:
                raise ValueError("Reused parent design missing")
            for kind in ("network", "script"):
                row = parent_designs[key]
                if physical.sha(PARENT/row[f"{kind}_path"]) != row[f"{kind}_sha256"]:
                    raise ValueError(f"Reused parent {kind} changed: {key}")
        elif condition["origin"] == "followup":
            if key not in new_designs:
                raise ValueError("New follow-up design missing")
        else:
            raise ValueError("Unknown follow-up design origin")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if physical.sha(out/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen follow-up {kind} changed: {design['design_id']}")
    parent_batch = json.loads((PARENT/"run_batch.json").read_text())
    if parent_batch["frozen_designs_sha256"] != physical.sha(PARENT/"frozen_designs.json"):
        raise ValueError("Parent physical batch differs from frozen matrix")
    parent_summary = json.loads((PARENT/"summary.json").read_text())
    if parent_summary["physical_results_sha256"] != physical.sha(PARENT/"physical_results.csv"):
        raise ValueError("Parent collected results changed")
    if (out/"runs").exists():
        raise FileExistsError("Follow-up physical runs already exist")
    return protocol, frozen, parent_frozen


def collect(out: Path, protocol: dict, frozen: dict, parent_frozen: dict) -> None:
    parent_summary = json.loads((PARENT/"summary.json").read_text())
    parent_rows = pd.read_csv(PARENT/"physical_results.csv").to_dict("records")
    rows = [dict(row, origin="parent") for row in parent_rows
            if row["arm"] in ("baseline", "random")]
    if len(rows) != 63:
        raise ValueError("Expected all three parent baselines and sixty controls")
    baseline = {index: next(row for row in rows if row["trajectory_id"] == index and row["arm"] == "baseline")
                for index in protocol["cohort_ids"]}
    controls = {index: [row for row in rows if row["trajectory_id"] == index and row["arm"] == "random"]
                for index in protocol["cohort_ids"]}
    parent_designs = {row["design_id"]: row for row in parent_frozen["designs"]}
    new_designs = {row["design_id"]: row for row in frozen["designs"]}
    comparisons = []
    for condition in frozen["conditions"]:
        index, did = int(condition["trajectory_id"]), condition["design_id"]
        root = PARENT if condition["origin"] == "parent" else out
        design = parent_designs[did] if condition["origin"] == "parent" else new_designs[did]
        path = root/"runs"/did/"result.json"
        result = json.loads(path.read_text()) if path.exists() else dict(
            status="failed", valid=False, error="Missing physical result.json")
        valid = bool(result.get("valid") and baseline[index]["valid"])
        row = dict(condition_id=f"stiffness_low_{index}_{condition['arm']}_-1",
                   **condition, valid=valid, physical_valid=bool(result.get("valid")),
                   status=result["status"], error=result.get("error") or
                   (None if baseline[index]["valid"] else "Parent baseline invalid"),
                   geometry_valid=result.get("geometry_valid", False),
                   geometry_frames_checked=result.get("geometry_frames_checked", 0),
                   network_sha256=design["network_sha256"], script_sha256=design["script_sha256"],
                   trajectory_sha256=result.get("trajectory_sha256"),
                   parent_or_followup_result_sha256=physical.sha(path) if path.exists() else None)
        for metric in METRICS:
            row[metric] = result.get(metric)
            row[f"delta_{metric}"] = (float(result[metric]-baseline[index][metric]) if valid else None)
        for field in ("frames_valid", "frames_total", "boundary_fit_valid_frames",
                      "boundary_fit_total_frames", "box_fit_valid_frames", "box_fit_total_frames"):
            row[field] = result.get(field)
        rows.append(row)
        random = controls[index]
        random_valid = [item for item in random if item["valid"]]
        deltas = [float(item[f"delta_{PRIMARY}"]) for item in random_valid]
        complete = bool(valid and len(random_valid) == 20)
        target_delta = row[f"delta_{PRIMARY}"]
        below = sum(value < target_delta for value in deltas) if target_delta is not None else None
        ge = sum(value >= target_delta for value in deltas) if target_delta is not None else None
        comparisons.append(dict(trajectory_id=index, arm=condition["arm"],
            target_design_id=did, target_origin=condition["origin"], target_valid=valid,
            random_valid=len(random_valid), random_total=20, comparison_complete=complete,
            target_delta_p=target_delta, random_mean=float(np.mean(deltas)) if deltas else None,
            random_sd=float(np.std(deltas, ddof=1)) if len(deltas)>1 else None,
            random_median=float(np.median(deltas)) if deltas else None,
            random_deltas=deltas, count_random_strictly_below=below,
            count_random_greater_equal=ge,
            random_rank_tail_p=(1+ge)/21 if complete else None,
            target_minus_random_mean=target_delta-float(np.mean(deltas)) if complete else None,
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
                         networks_total=len(protocol["cohort_ids"]), all_target_changes_positive=positive,
                         all_targets_above_95pct_random=above95,
                         mean_target_minus_random_mean=advantage,
                         declared_criterion_met=bool(complete and positive and above95 and advantage >= .01)))
    summary = dict(status="collected", job_id=os.environ.get("PBS_JOBID"),
        protocol_sha256=physical.sha(out/"protocol.json"),
        frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        parent_frozen_designs_sha256=physical.sha(PARENT/"frozen_designs.json"),
        parent_physical_results_sha256=physical.sha(PARENT/"physical_results.csv"),
        parent_job_id=parent_summary["job_id"],
        new_designs_total=len(frozen["designs"]),
        new_designs_valid=sum(bool(json.loads((out/"runs"/d["design_id"]/"result.json").read_text()).get("valid"))
                              for d in frozen["designs"]),
        reused_targets=sum(row["origin"] == "parent" for row in frozen["conditions"]),
        conditions_total=len(rows), conditions_valid=sum(bool(row["valid"]) for row in rows),
        baseline_control_valid=sum(bool(row["valid"]) for row in rows if row["arm"] in ("baseline", "random")),
        baseline_control_total=63, comparisons=comparisons, arms=arms,
        physical_results_sha256=physical.sha(out/"physical_results.csv"),
        arm_comparisons_sha256=physical.sha(out/"arm_comparisons.csv"),
        collector_sha256=physical.sha(Path(__file__)))
    physical.dump(out/"summary.json", summary)
    print(json.dumps(dict(new_designs_valid=summary["new_designs_valid"],
                          new_designs_total=summary["new_designs_total"],
                          reused_targets=summary["reused_targets"],
                          conditions_valid=summary["conditions_valid"],
                          conditions_total=summary["conditions_total"])), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    out = args.output_root.resolve()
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
    collect(out, protocol, frozen, parent_frozen)


if __name__ == "__main__":
    main()
