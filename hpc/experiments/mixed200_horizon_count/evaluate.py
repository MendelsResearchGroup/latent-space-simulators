"""Post-fit physical response diagnostics for the mixed-T count/horizon study."""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box

from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.experiment import resolve_train_val_test
from lss.dynamics.position_evaluation import _p_ratio, _pref, physical
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent, encode_reference_context, latent_step

from thermal_metric import frame_time_ols_p_ratio
import base_train


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OUT = ROOT / "notebooks/results/mixed200_horizon_count"
CODE = Path(__file__).resolve().parent


def task_tag(count: int, horizon: int, latent_dim: int, seed: int) -> str:
    return f"n{count}_h{horizon}_d{latent_dim}_s{seed}"


HORIZONS = (10, 20, 50, 75, 100, 150, 200)
MODES = ("ae_reconstruction", "autonomous_delta_mlp", "teacher_forced_one_step")


def fit_prefix(positions: np.ndarray, sides: dict, horizon: int) -> dict:
    assert positions.shape[0] >= horizon + 1
    result = frame_time_ols_p_ratio(
        positions[: horizon + 1], sides, frame_index=np.arange(horizon + 1),
        min_frames=8, min_axial_total_strain=1e-3,
    )
    return {key: result[key] for key in (
        "p_ratio", "valid", "valid_frames", "total_frames", "slope_x", "slope_y",
        "fit_r2_x", "fit_r2_y", "fitted_axial_total_strain",
    )}


def side_strains(positions: np.ndarray, sides: dict) -> np.ndarray:
    width = positions[:, sides["right"], 0].mean(1) - positions[:, sides["left"], 0].mean(1)
    height = positions[:, sides["top"], 1].mean(1) - positions[:, sides["bottom"], 1].mean(1)
    assert math.isfinite(width[0]) and math.isfinite(height[0]) and width[0] != 0 and height[0] != 0
    return np.column_stack(((width - width[0]) / width[0], (height - height[0]) / height[0]))


@torch.no_grad()
def evaluate_sim(result: dict, simulation: list, *, seed: int, dim: int) -> tuple[list[dict], list[dict]]:
    assert len(simulation) == 500
    ae, dyn, stats = result["ae"], result["dyn"], result["latent_stats"]
    params, norm = result["params"], result["normalizers"]
    ae.eval(); dyn.eval()
    reference = simulation[0]
    source, trajectory_id = str(reference.source_name), int(reference.source_sim_id)
    physical_reference, _ = _pref(reference)
    sides = directional_side_indices_from_box(physical_reference, quantile=0.10)
    true_graphs = [physical(simulation[t], reference) for t in range(201)]
    true_graphs[0].x[:, :2] = physical_reference.x[:, :2]
    true_positions = np.stack([graph.x[:, :2].numpy() for graph in true_graphs])
    latent = [encode_frame_latent(ae, simulation, t, pos_dim=2,
                 node_feature_mode=params["node_feature_mode"], normalizers=norm, device="cpu") for t in range(201)]
    context = encode_reference_context(ae, simulation, pos_dim=2, normalizers=norm, device="cpu",
                                      include_temperature=False, include_source_id=False, pool_mode="mean")
    reconstructed = [decode_latent_to_graph(ae, simulation, z, t, pos_dim=2,
                    ae_target_mode=params["ae_target_mode"], normalizers=norm, device="cpu")
                     for t, z in enumerate(latent)]
    autonomous = [reference]
    z = latent[0]
    for t in range(1, 201):
        z = latent_step(dyn, z, stats, context=context, loss_mode="delta")
        autonomous.append(decode_latent_to_graph(ae, simulation, z, t, pos_dim=2,
                          ae_target_mode=params["ae_target_mode"], normalizers=norm, device="cpu"))
    teacher = [reference]
    latent_mse = [float("nan")]
    for t in range(1, 201):
        z_next = latent_step(dyn, latent[t - 1], stats, context=context, loss_mode="delta")
        latent_mse.append(float((z_next - latent[t]).square().mean()))
        teacher.append(decode_latent_to_graph(ae, simulation, z_next, t, pos_dim=2,
                       ae_target_mode=params["ae_target_mode"], normalizers=norm, device="cpu"))
    trajectories = {
        "ae_reconstruction": reconstructed,
        "autonomous_delta_mlp": autonomous,
        "teacher_forced_one_step": teacher,
    }
    full_truth = fit_prefix(true_positions, sides, 200)
    frame_rows, fit_rows = [], []
    for mode, graphs in trajectories.items():
        predicted = np.stack([physical(graph, reference).x[:, :2].numpy() for graph in graphs])
        true_strains, pred_strains = side_strains(true_positions, sides), side_strains(predicted, sides)
        for t in range(201):
            frame_rows.append({
                "source": source, "trajectory_id": trajectory_id, "seed": seed, "latent_dim": dim,
                "mode": mode, "frame": t, "md_step": 200 * t,
                "true_strain_x": true_strains[t, 0], "true_strain_y": true_strains[t, 1],
                "pred_strain_x": pred_strains[t, 0], "pred_strain_y": pred_strains[t, 1],
                "true_endpoint_p_ratio": _p_ratio(physical_reference, true_graphs[t], sides),
                "pred_endpoint_p_ratio": _p_ratio(physical_reference, physical(graphs[t], reference), sides),
                "position_mse_physical": float(np.square(predicted[t] - true_positions[t]).mean()),
                "teacher_one_step_latent_mse": latent_mse[t] if mode == "teacher_forced_one_step" else float("nan"),
            })
        for horizon in HORIZONS:
            truth = fit_prefix(true_positions, sides, horizon)
            estimate = fit_prefix(predicted, sides, horizon)
            row = {"source": source, "trajectory_id": trajectory_id, "seed": seed, "latent_dim": dim,
                   "mode": mode, "horizon": horizon, "md_step": 200 * horizon,
                   "truth_full_p_ratio": full_truth["p_ratio"]}
            row.update({f"true_{key}": value for key, value in truth.items()})
            row.update({f"pred_{key}": value for key, value in estimate.items()})
            fit_rows.append(row)
    return frame_rows, fit_rows


def summarize(prefix: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, mode, horizon), group in prefix.groupby(["source", "mode", "horizon"], sort=True):
        score = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        truth_maturity = scalar_prediction_metrics(group.truth_full_p_ratio, group.true_p_ratio)
        predicted_final = scalar_prediction_metrics(group.truth_full_p_ratio, group.pred_p_ratio)
        endpoint = frames.loc[(frames["source"] == source) & (frames["mode"] == mode) & (frames["frame"] == horizon)]
        endpoint_score = scalar_prediction_metrics(endpoint.true_endpoint_p_ratio, endpoint.pred_endpoint_p_ratio)
        rows.append({
            "source": source, "mode": mode, "horizon": horizon,
            "p_ratio_r2": score["p_ratio_r2"], "p_ratio_mae": score["mae"],
            "valid": score["valid"], "total": score["total"],
            "true_valid": score["true_valid"], "true_nonfinite": score["true_nonfinite"],
            "pred_nonfinite": score["pred_nonfinite"],
            "truth_prefix_vs_full_r2": truth_maturity["p_ratio_r2"],
            "truth_prefix_vs_full_valid": truth_maturity["valid"],
            "truth_prefix_vs_full_total": truth_maturity["total"],
            "pred_prefix_vs_true_full_r2": predicted_final["p_ratio_r2"],
            "pred_prefix_vs_true_full_valid": predicted_final["valid"],
            "pred_prefix_vs_true_full_total": predicted_final["total"],
            "endpoint_p_ratio_r2": endpoint_score["p_ratio_r2"],
            "endpoint_valid": endpoint_score["valid"], "endpoint_total": endpoint_score["total"],
            "median_true_fit_r2_x": float(group.true_fit_r2_x.median()),
            "median_true_fit_r2_y": float(group.true_fit_r2_y.median()),
            "median_pred_fit_r2_x": float(group.pred_fit_r2_x.median()),
            "median_pred_fit_r2_y": float(group.pred_fit_r2_y.median()),
        })
    return pd.DataFrame(rows)


def main(count: int, horizon: int, dim: int, seed: int) -> None:
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    folder = OUT / task_tag(count, horizon, dim, seed)
    fit_done = json.loads((folder / "fit_completed.json").read_text())
    assert fit_done["status"] == "completed"
    recipe = json.loads((folder / "propagator_recipe.json").read_text())
    assert base_train.sha(folder / "ae.pt") == fit_done["ae_sha256"]
    assert base_train.sha(folder / "propagator.pt") == fit_done["propagator_sha256"]
    result = load_experiment_bundle(folder / "propagator.pt", cfg=recipe["config"], device="cpu")
    manifest = json.loads((OUT / "data_manifest.json").read_text())
    split = json.loads((OUT / "split.json").read_text())
    all_frames, all_prefix = [], []
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert base_train.sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        ids = split["development_ids"]
        source = {
            "name": name, "label": name, "path": entry["cache_path"], "dataset_name": name,
            "source_name": name, "coordinate_normalization": "position_normalization",
            "dataset_mixture": [{"name": name, "label": name, "path": entry["cache_path"],
                                 "train_count": 0, "val_count": len(ids),
                                 "split_indices": {"train": [], "val": ids, "test": []}}],
        }
        _, simulations, _, _ = resolve_train_val_test(source, result["params"], split_seed=123)
        assert [int(sim[0].source_sim_id) for sim in simulations] == ids
        for simulation in simulations:
            assert all(int(simulation[t].time) == t * 200 for t in range(201))
            frames, prefix = evaluate_sim(result, simulation, seed=seed, dim=dim)
            all_frames.extend(frames); all_prefix.extend(prefix)
    frames, prefix = pd.DataFrame(all_frames), pd.DataFrame(all_prefix)
    assert set(prefix["mode"]) == set(MODES)
    assert len(prefix) == 2 * 40 * len(MODES) * len(HORIZONS)
    assert len(frames) == 2 * 40 * len(MODES) * 201
    summary = summarize(prefix, frames)
    output = folder / "development"
    output.mkdir(exist_ok=False)
    frames.to_csv(output / "per_network_frame.csv", index=False)
    prefix.to_csv(output / "per_network_prefix.csv", index=False)
    summary.to_csv(output / "source_horizon_summary.csv", index=False)
    base_train.dump(folder / "completed.json", {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "heldout_development_ids": split["development_ids"], "evaluation_frames": [0, 200],
        "fit_horizons": list(HORIZONS), "estimator": "thermal_metric.frame_time_ols_p_ratio",
        "checkpoint_sha256": {"ae": fit_done["ae_sha256"], "propagator": fit_done["propagator_sha256"]},
        "split_sha256": base_train.sha(OUT / "split.json"),
        "data_manifest_sha256": base_train.sha(OUT / "data_manifest.json"),
        "test_used_for_selection": False,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--latent-dim", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    main(args.count, args.horizon, args.latent_dim, args.seed)
