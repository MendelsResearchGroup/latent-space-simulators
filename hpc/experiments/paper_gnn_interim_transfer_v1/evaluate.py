"""Frozen seed-123 direct-GNN evaluation on the two reused thermal3 cohorts."""
from __future__ import annotations

import importlib.util
import importlib
import json
import os
import resource
import sys
import time
import types
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_gnn_interim_transfer_v1"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch

SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
HORIZONS = (100, 150, 200)


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    start = time.monotonic()
    torch.set_num_threads(8)
    from hpc.experiments.paper_matched_gnn60_v1 import evaluate_transfer as F
    from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E
    freeze_path = Path(os.environ["LSS_FREEZE_RECEIPT"])
    receipt = json.loads(freeze_path.read_text())
    from hashlib import sha256
    def sha(path):
        digest = sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    for path, expected in receipt["frozen_files"].items():
        if sha(path) != expected:
            raise ValueError(f"Frozen dependency changed: {path}")
    config = os.environ["LSS_GNN_CONFIG"]
    if config not in receipt["configs"]:
        raise ValueError(config)
    frozen, _, originals, inputs, input_sha = F.frozen_dependencies()
    package = types.ModuleType("interim_active_dynamics")
    package.__path__ = [str(ROOT / "src/lss/dynamics")]
    sys.modules[package.__name__] = package
    tuning = importlib.import_module("interim_active_dynamics.gnn_tuning")
    model, stats, mode = tuning.load_tuned(receipt["configs"][config]["checkpoint"])
    if mode != "acceleration":
        raise ValueError(mode)
    common = imported("interim_old_common", ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py")
    fresh_root = ROOT / "notebooks/results/paper_fresh_structure30_v1"
    cohort = json.loads((fresh_root / "cohort_manifest.json").read_text())
    cohort_sha = sha(fresh_root / "cohort_manifest.json")
    freeze_sha = sha(fresh_root / "global_freeze.json")
    archived_paths = {
        "existing40_development_reused": ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_comparison_v1/per_network.csv",
        "fresh30_structure_heldout_reused": fresh_root / "evaluation/per_network.csv",
    }
    archive = {key: pd.read_csv(path) for key, path in archived_paths.items()}
    rows, status_rows, replica_rows, mean_curves, replica_curves = [], [], [], {}, {}
    trajectory_hashes, physics_receipt_hashes = {}, {}
    parity_max = 0.0
    for cohort_name, ids in (("existing40_development_reused", range(60, 100)),
                             ("fresh30_structure_heldout_reused", range(200, 230))):
        archived = archive[cohort_name]
        for source in SOURCES:
            for ident in ids:
                curves, failures = {}, {}
                temperature = (float(inputs["sources"][source][str(ident)]["record"]["temperature_K"])
                               if cohort_name.startswith("existing") else
                               float(cohort["records"][source][ident - 200]["temperature_K"]))
                for base in BASES:
                    if cohort_name.startswith("existing"):
                        input_record = inputs["sources"][source][str(ident)]
                        path, status, digest = frozen.replica_input(source, ident, base, originals[source], input_record, input_sha)
                        if status == "complete":
                            sim, raw_sha = frozen.load_simulation(path, digest, source, ident)
                            record = common.prepare_record(sim[:500])
                            full_record = frozen.T.E.M.prepare_record(sim)
                            truth = frozen.T.E.M.physical_truth(full_record)[:201]
                            graph = full_record["physical_reference"]
                            receipt_path = path.parent / "receipt.json"
                    else:
                        row = cohort["records"][source][ident - 200]
                        if int(row["source_index"]) != ident:
                            raise ValueError("Fresh cohort identity changed")
                        sim, status, digest = E.load_simulation(frozen, row, base, cohort_sha, freeze_sha)
                        if status == "complete":
                            record = E.prepare_record(frozen, sim)
                            truth = E.physical(record, record["positions"])
                            truth[0] = record["physical_reference"].x[:, :2].double().numpy()
                            graph = record["physical_reference"]
                            raw_sha = digest
                            receipt_path = fresh_root / "physics" / source / f"seed_{base}" / f"network_{ident:05d}" / "receipt.json"
                    status_rows.append({"cohort": cohort_name, "source": source, "trajectory_id": ident,
                                        "seed_base": base, "status": status,
                                        "trajectory_sha256": raw_sha if status == "complete" else ""})
                    if status != "complete":
                        failures[str(base)] = status
                        continue
                    key = f"{cohort_name}/{source}/{ident}/{base}"
                    trajectory_hashes[key] = raw_sha
                    if receipt_path.exists():
                        physics_receipt_hashes[key] = sha(receipt_path)
                    prediction = tuning.rollout_many(model, [record], stats, mode, horizon=200)[0]
                    if cohort_name.startswith("existing"):
                        physical_prediction = common.physical_xy(record, prediction)
                    else:
                        physical_prediction = E.physical(record, prediction)
                    physical_prediction[:3] = truth[:3]
                    if physical_prediction.shape != truth.shape or truth.shape[0] != 201:
                        raise ValueError("Prediction path shape changed")
                    true_curve = frozen.physical_strain_curve(graph, truth)
                    pred_curve = frozen.physical_strain_curve(graph, physical_prediction)
                    replica_curves[f"{key}/truth"] = true_curve
                    replica_curves[f"{key}/prediction"] = pred_curve
                    complete_truth = bool(np.isfinite(truth).all() and np.isfinite(true_curve).all())
                    complete_pred = bool(np.isfinite(physical_prediction).all() and np.isfinite(pred_curve).all())
                    curves[base] = {"truth": true_curve, "prediction": pred_curve,
                                    "complete_truth": complete_truth, "complete_prediction": complete_pred}
                    if not complete_truth or not complete_pred:
                        failures[str(base)] = "nonfinite_physical_path_or_strain"
                    for horizon in HORIZONS:
                        finite = np.isfinite(truth[:horizon+1]).all(axis=2) & np.isfinite(physical_prediction[:horizon+1]).all(axis=2)
                        replica_rows.append({"cohort": cohort_name, "source": source, "trajectory_id": ident,
                                             "seed_base": base, "horizon": horizon,
                                             "finite_node_frames": int(finite.sum()), "total_node_frames": int(finite.size),
                                             "physical_coordinate_squared_error_sum": float(np.square(physical_prediction[:horizon+1]-truth[:horizon+1])[finite].sum())})
                scored, means = F.fit_replicas(frozen, curves, failures, source, ident, config)
                for item in scored:
                    item["cohort"] = cohort_name
                    item["temperature_K"] = temperature
                    old = archived[(archived.source == source) & (archived.trajectory_id == ident) &
                                   (archived.horizon == item["horizon"]) & (archived["mode"] == "ae_reconstruction")]
                    if len(old) != 1:
                        raise ValueError("Archived truth row absent")
                    old_value, new_value = float(old.iloc[0].true_p_ratio), float(item["true_p_ratio"])
                    if np.isfinite(old_value) and np.isfinite(new_value):
                        difference = abs(old_value - new_value)
                        if difference > 1e-10:
                            raise ValueError(f"Archived truth parity failed: {cohort_name}/{source}/{ident}/{item['horizon']}")
                        parity_max = max(parity_max, difference)
                    elif not (np.isnan(old_value) and np.isnan(new_value)):
                        raise ValueError("Archived truth validity changed")
                rows.extend(scored)
                for role, curve in means.items():
                    mean_curves[f"{cohort_name}/{source}/{ident}/{role}"] = curve
                print(cohort_name, source, ident, f"{len(curves)}/3", flush=True)
    output = OUT / config
    output.mkdir(parents=True, exist_ok=False)
    network = pd.DataFrame(rows)
    metric = frozen.T.base_response_metrics.scalar_prediction_metrics
    summary = []
    for cohort_name, count in (("existing40_development_reused", 40), ("fresh30_structure_heldout_reused", 30)):
        for source in SOURCES:
            for horizon in HORIZONS:
                group = network[(network.cohort == cohort_name) & (network.source == source) & (network.horizon == horizon)]
                if len(group) != count:
                    raise ValueError("Missing planned source/horizon rows")
                result = metric(group.true_p_ratio, group.pred_p_ratio)
                summary.append({"cohort": cohort_name, "source": source, "horizon": horizon,
                                "r2": result["p_ratio_r2"], "mae": result["mae"],
                                "valid": result["valid"], "total": result["total"],
                                "true_valid": result["true_valid"],
                                "all_three_complete": int(group.all_three_complete.sum())})
    files = {"per_network.csv": network, "source_horizon_summary.csv": pd.DataFrame(summary),
             "per_replica.csv": pd.DataFrame(replica_rows), "replica_status.csv": pd.DataFrame(status_rows)}
    for name, frame in files.items():
        frame.to_csv(output / name, index=False)
    np.savez_compressed(output / "mean_strain_curves.npz", **mean_curves)
    np.savez_compressed(output / "per_replica_strain_curves.npz", **replica_curves)
    (output / "completed.json").write_text(json.dumps({
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"), "config": config,
        "freeze_receipt_sha256": sha(freeze_path),
        "selected_checkpoint_sha256": receipt["configs"][config]["selected_checkpoint_sha256"],
        "training_or_checkpoint_selection": False, "final_test_used": False,
        "reused_structure_test": True, "reserved_current200_final_test_used": False,
        "cohort_labels": list(archived_paths), "estimator": "original thermal3 mean-three-strain time OLS",
        "archived_ground_truth_max_abs_difference": parity_max,
        "trajectory_sha256": trajectory_hashes, "physics_receipt_sha256": physics_receipt_hashes,
        "output_sha256": {name: sha(output / name) for name in (*files, "mean_strain_curves.npz", "per_replica_strain_curves.npz")},
        "wall_seconds": time.monotonic() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
