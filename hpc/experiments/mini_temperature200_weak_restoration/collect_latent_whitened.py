"""Collect whitened-latent targets only after both physical batches finish."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY = "p_boundary_fit_30_499"
METRICS = (PRIMARY, "p_boundary_endpoint_499", "p_box_fit_30_499")
COUNTS = ("frames_valid", "frames_total", "boundary_fit_valid_frames",
          "boundary_fit_total_frames", "box_fit_valid_frames", "box_fit_total_frames")


def load_code(out: Path):
    root = out.parents[3]
    frozen_src = out / "code_snapshot/src"
    os.environ["LSS_PROJECT_ROOT"] = str(root)
    os.environ["LSS_FROZEN_SRC"] = str(frozen_src)
    broad_snapshot = out.parent / "latent_broad_followup/code_snapshot"
    sys.path[:0] = [str(out / "code_snapshot"), str(broad_snapshot), str(frozen_src)]
    from run_latent_whitened import physical
    broad_collector_path = out.parent / "latent_broad_followup/code_snapshot/collect_latent_broad.py"
    spec = importlib.util.spec_from_file_location("frozen_broad_collector", broad_collector_path)
    broad_collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(broad_collector)
    return physical, broad_collector.arm_summary


def require_completed(out: Path, physical) -> tuple[dict, dict, dict, list[dict]]:
    broad = out.parent / "latent_broad_followup"
    broad_summary_path, broad_results_path = broad / "summary.json", broad / "physical_results.csv"
    broad_summary = json.loads(broad_summary_path.read_text())
    if broad_summary["status"] != "collected" or \
       broad_summary["physical_results_sha256"] != physical.sha(broad_results_path) or \
       broad_summary["frozen_designs_sha256"] != physical.sha(broad / "frozen_designs.json"):
        raise ValueError("Broad physical results not completely collected or hash changed")
    batch = json.loads((out / "run_batch.json").read_text())
    completed = json.loads((out / "run_complete.json").read_text())
    frozen_path = out / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    if batch["frozen_designs_sha256"] != physical.sha(frozen_path) or \
       batch["broad_frozen_designs_sha256"] != physical.sha(broad / "frozen_designs.json") or \
       batch["broad_run_batch_sha256"] != physical.sha(broad / "run_batch.json") or \
       batch["parent_physical_runner_sha256"] != physical.sha(out.parent / "code_snapshot/run_physical.py") or \
       batch["planned_new_design_ids"] != [row["design_id"] for row in frozen["designs"]] or \
       completed["designs_total"] != len(frozen["designs"]):
        raise ValueError("New target verification batch incomplete or changed")
    with broad_results_path.open() as stream:
        broad_rows = pd.read_csv(stream).to_dict("records")
    return broad_summary, batch, completed, broad_rows


def collect(out: Path) -> None:
    physical, arm_summary = load_code(out)
    # The runner preflight intentionally rejects a second run; validate its frozen
    # source/design identities here without invoking a second physical launch.
    protocol_path, frozen_path, manifest_path = (out / name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
                                  (protocol_path, frozen_path, manifest_path))
    if frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != physical.sha(protocol_path) or \
       frozen["selection_sha256"] != physical.sha(out / "selection.json") or \
       frozen["source_manifest_sha256"] != physical.sha(manifest_path) or \
       frozen["metric_sha256"] != physical.sha(out / "metric.json") or \
       manifest["training_embeddings_sha256"] != physical.sha(out / "training_embeddings.json"):
        raise ValueError("Whitened frozen analysis inputs changed")
    for entry in manifest["files"]:
        if physical.sha(out / manifest["snapshot_root"] / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Whitened source snapshot changed: {entry['path']}")
    for key, path in (("broad_protocol", out.parent / "latent_broad_followup/protocol.json"),
                      ("broad_frozen_designs", out.parent / "latent_broad_followup/frozen_designs.json"),
                      ("broad_source_manifest", out.parent / "latent_broad_followup/source_manifest.json"),
                      ("broad_weak_edge_scores", out.parent / "latent_broad_followup/weak_edge_scores.csv")):
        if physical.sha(path) != protocol[f"{key}_sha256"] or \
           manifest[f"{key}_sha256"] != protocol[f"{key}_sha256"]:
            raise ValueError(f"Frozen {key} changed")
    broad_summary, batch, completed, broad_rows = require_completed(out, physical)
    broad = out.parent / "latent_broad_followup"
    broad_frozen = json.loads((broad / "frozen_designs.json").read_text())
    broad_designs = {row["design_id"]: row for row in broad_frozen["designs"]}
    new_designs = {row["design_id"]: row for row in frozen["designs"]}
    cohort = protocol["cohort_ids"]
    reusable = [dict(row, origin="broad") for row in broad_rows
                if row["trajectory_id"] in cohort and row["arm"] in ("baseline", "random")]
    if len(reusable) != len(cohort) * 21 or len(cohort) != 16:
        raise ValueError("Expected 16 baselines and 320 random control conditions")
    bases = {index: next(row for row in reusable
                         if row["trajectory_id"] == index and row["arm"] == "baseline")
             for index in cohort}
    controls = {index: [row for row in reusable
                        if row["trajectory_id"] == index and row["arm"] == "random"]
                for index in cohort}
    if any(len(controls[index]) != 20 for index in cohort):
        raise ValueError("Broad random-control matrix changed")
    rows, comparisons = reusable[:], []
    for condition in frozen["conditions"]:
        index, origin, did = condition["trajectory_id"], condition["origin"], condition["design_id"]
        if index not in cohort or condition["arm"] != protocol["primary_arm"] or \
           origin not in ("broad", "followup"):
            raise ValueError("Whitened target identity changed")
        study = broad if origin == "broad" else out
        design = (broad_designs if origin == "broad" else new_designs)[did]
        for kind in ("network", "script"):
            if physical.sha(study / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Whitened physical input changed: {did}/{kind}")
        result_path = study / "runs" / did / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else dict(
            design_id=did, status="failed", valid=False, error="Missing result.json")
        if result["design_id"] != did:
            raise ValueError(f"Whitened result/design mismatch: {did}")
        base = bases[index]
        valid = bool(result.get("valid") and base["valid"])
        row = dict(condition_id=f"stiffness_low_{index}_{condition['arm']}_-1",
                   **condition, valid=valid, physical_valid=bool(result.get("valid")),
                   baseline_replay_valid=bool(base["baseline_replay_valid"]),
                   status=result["status"], error=result.get("error") or
                   (None if base["valid"] else "Broad baseline invalid"),
                   geometry_valid=result.get("geometry_valid", False),
                   geometry_frames_checked=result.get("geometry_frames_checked", 0),
                   geometry_first_failure=result.get("geometry_first_failure"),
                   network_sha256=design["network_sha256"],
                   script_sha256=design["script_sha256"],
                   trajectory_sha256=result.get("trajectory_sha256"),
                   source_result_path=str(result_path),
                   source_result_sha256=physical.sha(result_path) if result_path.exists() else None)
        for metric in METRICS:
            row[metric] = result.get(metric)
            row[f"delta_{metric}"] = float(result[metric] - base[metric]) if valid else None
        for field in COUNTS:
            row[field] = result.get(field)
        rows.append(row)
        good = [item for item in controls[index] if item["valid"]]
        deltas = [float(item[f"delta_{PRIMARY}"]) for item in good]
        delta = row[f"delta_{PRIMARY}"]
        complete = bool(valid and len(good) == 20)
        below = sum(value < delta for value in deltas) if delta is not None else None
        ge = sum(value >= delta for value in deltas) if delta is not None else None
        comparisons.append(dict(trajectory_id=index, arm=condition["arm"],
            baseline_valid=bool(base["valid"]), target_design_id=did, target_origin=origin,
            target_valid=valid, random_valid=len(good), random_total=20,
            comparison_complete=complete, target_delta_p=delta,
            random_mean=float(np.mean(deltas)) if deltas else None,
            random_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
            random_median=float(np.median(deltas)) if deltas else None,
            random_deltas=deltas, count_random_strictly_below=below,
            count_random_greater_equal=ge,
            random_rank_tail_p=(1 + ge) / 21 if complete else None,
            target_minus_random_mean=delta - float(np.mean(deltas)) if complete else None,
            error=row["error"] if not valid else None))
    if len(rows) != protocol["conditions_total"] or len(comparisons) != 16 or \
       protocol["conditions_total"] != 352:
        raise ValueError("Whitened 352-condition matrix incomplete")
    pd.DataFrame(rows).to_csv(out / "physical_results.csv", index=False)
    pd.DataFrame([{key: json.dumps(value) if isinstance(value, list) else value
                   for key, value in row.items()} for row in comparisons]).to_csv(
                       out / "arm_comparisons.csv", index=False)
    arm = arm_summary(protocol["primary_arm"], comparisons, len(cohort))
    new_results = []
    for design in frozen["designs"]:
        path = out / "runs" / design["design_id"] / "result.json"
        new_results.append(json.loads(path.read_text()) if path.exists() else dict(
            design_id=design["design_id"], status="failed", valid=False,
            error="Missing result.json"))
    summary = dict(status="collected", interpretation="secondary_scaling_hypothesis_descriptive",
        job_id=batch["job_id"], protocol_sha256=physical.sha(protocol_path),
        frozen_designs_sha256=physical.sha(frozen_path),
        selection_sha256=physical.sha(out / "selection.json"),
        source_manifest_sha256=physical.sha(manifest_path),
        metric_sha256=physical.sha(out / "metric.json"),
        training_embeddings_sha256=physical.sha(out / "training_embeddings.json"),
        broad_summary_sha256=physical.sha(broad / "summary.json"),
        broad_physical_results_sha256=physical.sha(broad / "physical_results.csv"),
        broad_run_batch_sha256=physical.sha(broad / "run_batch.json"),
        new_designs_total=len(new_results),
        new_designs_valid=sum(bool(result.get("valid")) for result in new_results),
        new_designs_failed=[result["design_id"] for result in new_results
                            if not result.get("valid")],
        target_origin_counts=dict(Counter(row["origin"] for row in frozen["conditions"])),
        conditions_total=len(rows), conditions_valid=sum(bool(row["valid"]) for row in rows),
        baseline_control_total=len(reusable),
        baseline_control_valid=sum(bool(row["valid"]) for row in reusable),
        comparisons=comparisons, arms=[arm], primary_arm=protocol["primary_arm"],
        physical_results_sha256=physical.sha(out / "physical_results.csv"),
        arm_comparisons_sha256=physical.sha(out / "arm_comparisons.csv"),
        collector_sha256=physical.sha(Path(__file__)))
    physical.dump(out / "summary.json", summary)
    print(json.dumps({"conditions_valid": summary["conditions_valid"],
                      "conditions_total": summary["conditions_total"], "arm": arm}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    collect(parser.parse_args().output_root.resolve())


if __name__ == "__main__":
    main()
