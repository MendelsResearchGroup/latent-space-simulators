"""Portable CPU thermal3 transfer of each validation-frozen clean GNN horizon."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
import sys
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch
import lss.data as data
from lss.dynamics import position_evaluation as M
from lss.dynamics.gnn_tuning import load_tuned, rollout_many
from lss.dynamics.response_metrics import scalar_prediction_metrics
from graph_utils import directional_side_indices_from_box
from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E

SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
HORIZONS = (100, 150, 200)
COHORTS = (("existing40_development_reused", range(60, 100)),
           ("fresh30_structure_heldout_reused", range(200, 230)))
OUT_ROOT = ROOT / "notebooks/results/paper_gnn_horizon_sweep_v1"
FROZEN = SimpleNamespace(T=SimpleNamespace(E=SimpleNamespace(repository_data=data, M=M)))

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def module(path):
    spec = importlib.util.spec_from_file_location("thermal_ensemble_5090", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded

def strain_curve(reference, physical):
    sides = directional_side_indices_from_box(reference, quantile=.1)
    width = physical[:, sides["right"], 0].mean(1) - physical[:, sides["left"], 0].mean(1)
    height = physical[:, sides["top"], 1].mean(1) - physical[:, sides["bottom"], 1].mean(1)
    return np.column_stack((width / width[0] - 1, height / height[0] - 1))

def existing_sim(source, ident, base, inputs):
    entry = inputs["sources"][source][str(ident)]
    if int(entry["record"]["source_index"]) != ident:
        raise ValueError("Existing identity changed")
    if base == 904297:
        original = Path(entry["record"]["trajectory"])
        path = Path("/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed") / original.relative_to("/home/alexander.z/data/mini_temperature_200_1500frames_max2K/mixed")
        expected = entry["record"]["sha256"]
    else:
        folder = ROOT / f"notebooks/results/mixed200_max2k_thermal3_v1/physics/{source}/seed_{base}/network_{ident:05d}"
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["status"] != "complete" or receipt["source_index"] != ident or receipt["seed_base"] != base:
            raise ValueError("Existing replica identity changed")
        path = folder / "trajectory.pt"
        expected = receipt["output_sha256"]["trajectory.pt"]
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Existing trajectory hash changed: {source}/{ident}/{base}")
    sim = torch.load(path, map_location="cpu", weights_only=False)[:201]
    if len(sim) != 201 or any(int(frame.time) != 200 * i for i, frame in enumerate(sim)):
        raise ValueError("Existing cadence changed")
    data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    data.tag_simulation_source(sim, source)
    for frame in sim:
        frame.source_sim_id = ident
    return sim, actual

@torch.no_grad()
def main(config_id: str, seed: int):
    start = time.monotonic()
    torch.set_num_threads(6)
    if config_id not in ("h1_clean_w64_d4_lr3e4", "h4_clean_w64_d4_lr3e4", "h8_clean_w64_d4_lr3e4") or seed not in (123, 456, 786, 1024, 2048):
        raise ValueError((config_id, seed))
    checkpoint = ROOT / f"notebooks/results/paper_gnn_horizon_sweep_v1/{config_id}_s{seed}/best_response.pt"
    out = OUT_ROOT / f"transfer_{config_id}_s{seed}"
    selected = json.loads(checkpoint.with_name("selected_frozen.json").read_text())
    fit = json.loads(checkpoint.with_name("fit_completed.json").read_text())
    checkpoint_sha = sha(checkpoint)
    if checkpoint_sha != selected["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    model, stats, mode = load_tuned(checkpoint)
    if mode != "acceleration":
        raise ValueError("Model mode changed")
    model.eval().requires_grad_(False)
    thermal = module(ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/evaluation_code_v1/thermal_ensemble_frozen.py")
    fresh_root = ROOT / "notebooks/results/paper_fresh_structure30_v1"
    cohort = json.loads((fresh_root / "cohort_manifest.json").read_text())
    inputs = json.loads((ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/inputs_manifest.json").read_text())
    cohort_sha, freeze_sha = sha(fresh_root / "cohort_manifest.json"), sha(fresh_root / "global_freeze.json")
    archives = {name: pd.read_csv(path) for name, path in (
        ("existing40_development_reused", ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_comparison_v1/per_network.csv"),
        ("fresh30_structure_heldout_reused", fresh_root / "evaluation/per_network.csv"))}
    rows, status, curves, raw_hashes = [], [], {}, {}
    parity_max = 0.0
    for cohort_name, ids in COHORTS:
        for source in SOURCES:
            for ident in ids:
                truth_curves, pred_curves = [], []
                for base in BASES:
                    if cohort_name.startswith("existing"):
                        sim, digest = existing_sim(source, ident, base, inputs)
                    else:
                        row = cohort["records"][source][ident - 200]
                        if int(row["source_index"]) != ident:
                            raise ValueError("Fresh identity changed")
                        sim, state, digest = E.load_simulation(FROZEN, row, base, cohort_sha, freeze_sha)
                        if state != "complete":
                            raise ValueError(f"Fresh replica {state}: {source}/{ident}/{base}")
                    record = E.prepare_record(FROZEN, sim)
                    truth = E.physical(record, record["positions"])
                    truth[0] = record["physical_reference"].x[:, :2].double().numpy()
                    predicted = E.physical(record, rollout_many(model, [record], stats, mode, horizon=200)[0])
                    predicted[:3] = truth[:3]
                    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
                        raise ValueError("Nonfinite physical path")
                    true_curve = strain_curve(record["physical_reference"], truth)
                    pred_curve = strain_curve(record["physical_reference"], predicted)
                    key = f"{cohort_name}/{source}/{ident}/{base}"
                    curves[key + "/truth"] = true_curve
                    curves[key + "/prediction"] = pred_curve
                    raw_hashes[key] = digest
                    truth_curves.append(true_curve)
                    pred_curves.append(pred_curve)
                    status.append({"cohort": cohort_name, "source": source, "trajectory_id": ident,
                                   "seed_base": base, "status": "complete", "trajectory_sha256": digest})
                _, true_scores = thermal.score_strain_ensemble(np.stack(truth_curves), HORIZONS)
                _, pred_scores = thermal.score_strain_ensemble(np.stack(pred_curves), HORIZONS)
                for horizon in HORIZONS:
                    true_p, pred_p = true_scores[horizon]["p_ratio"], pred_scores[horizon]["p_ratio"]
                    old = archives[cohort_name]
                    matched = old[(old.source == source) & (old.trajectory_id == ident) &
                                  (old.horizon == horizon) & (old["mode"] == "ae_reconstruction")]
                    if len(matched) != 1:
                        raise ValueError("Archived truth absent")
                    previous = float(matched.iloc[0].true_p_ratio)
                    if np.isfinite(previous) and np.isfinite(true_p):
                        difference = abs(previous - true_p)
                        if difference > 1e-10:
                            raise ValueError(f"Archived truth parity failed: {source}/{ident}/{horizon}: {difference}")
                        parity_max = max(parity_max, difference)
                    elif not (np.isnan(previous) and np.isnan(true_p)):
                        raise ValueError("Archived truth validity changed")
                    rows.append({"cohort": cohort_name, "source": source, "trajectory_id": ident,
                                 "horizon": horizon, "true_p_ratio": true_p, "pred_p_ratio": pred_p,
                                 "replica_count": 3, "all_three_complete": True})
                print(cohort_name, source, ident, flush=True)
    network = pd.DataFrame(rows)
    summary = []
    for cohort_name, ids in COHORTS:
        for source in SOURCES:
            for horizon in HORIZONS:
                group = network[(network.cohort == cohort_name) & (network.source == source) & (network.horizon == horizon)]
                if len(group) != len(ids):
                    raise ValueError("Missing network scores")
                metric = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
                summary.append({"cohort": cohort_name, "source": source, "horizon": horizon,
                                "r2": metric["p_ratio_r2"], "mae": metric["mae"],
                                "valid": metric["valid"], "total": metric["total"],
                                "true_valid": metric["true_valid"], "all_three_complete": len(group)})
    out.mkdir(parents=True, exist_ok=False)
    files = {"per_network.csv": network, "source_horizon_summary.csv": pd.DataFrame(summary),
             "replica_status.csv": pd.DataFrame(status)}
    for name, frame in files.items():
        frame.to_csv(out / name, index=False)
    np.savez_compressed(out / "per_replica_strain_curves.npz", **curves)
    receipt = {"status": "completed", "model_seed": seed, "config_id": config_id,
               "checkpoint_sha256": checkpoint_sha,
               "selected_frozen_sha256": sha(checkpoint.with_name("selected_frozen.json")),
               "fit_completed_sha256": sha(checkpoint.with_name("fit_completed.json")),
               "runner_sha256": sha(Path(__file__)), "thermal_estimator_sha256": sha(Path(thermal.__file__)),
               "inputs_manifest_sha256": sha(ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/inputs_manifest.json"),
               "fresh_cohort_sha256": cohort_sha, "fresh_freeze_sha256": freeze_sha,
               "archived_ground_truth_max_abs_difference": parity_max,
               "trajectory_sha256": raw_hashes, "output_sha256": {name: sha(out / name) for name in files},
               "selection_validation_only": True, "final_test_used": False,
               "wall_seconds": time.monotonic() - start,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    main(args.config, args.seed)
