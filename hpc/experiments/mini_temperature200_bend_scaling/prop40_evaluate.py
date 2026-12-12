#!/usr/bin/env python3
"""Score first-50 autonomous and reconstructed positions on count-40 holdouts."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.experiment import resolve_train_val_test
from train import dump, sha
from evaluate import evaluate, physical, pref, pratio

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
AE = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_propagator_seed123"
SOURCES = ("node_low", "stiffness_low")
IDS = list(range(80, 120))


def source_data(name: str, params: dict, manifest: dict):
    entry = manifest["datasets"][name]
    assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    spec = {"name": name, "label": name, "path": entry["cache_path"],
            "train_count": 0, "val_count": len(IDS),
            "split_indices": {"train": [], "val": IDS, "test": []}}
    source = {"name": name, "label": name, "path": entry["cache_path"],
              "dataset_name": name, "source_name": name, "dataset_mixture": [spec],
              "coordinate_normalization": "position_normalization"}
    _, simulations, _, _ = resolve_train_val_test(source, params, split_seed=123)
    assert [int(sim[0].source_sim_id) for sim in simulations] == IDS
    assert all(len(sim) == 500 for sim in simulations)
    return simulations


def r2(truth, prediction) -> float:
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    denominator = float(np.square(truth - truth.mean()).sum())
    return float(1 - np.square(truth - prediction).sum() / denominator) if len(truth) >= 2 and denominator > 0 else float("nan")


def window_fit(group: pd.DataFrame, prefix: str) -> float:
    part = group.loc[group.frame.between(10, 50)]
    values = part[[f"{prefix}_boundary_strain_x", f"{prefix}_boundary_strain_y"]].to_numpy(float)
    if len(values) != 41 or not np.isfinite(values).all():
        return float("nan")
    frames = part.frame.to_numpy(float)
    design = np.c_[np.ones(len(frames)), frames]
    slope_x, slope_y = np.linalg.lstsq(design, values, rcond=None)[0][1]
    if not np.isfinite([slope_x, slope_y]).all() or abs(slope_x) <= 1e-15:
        return float("nan")
    return float(-slope_y / slope_x)


def main() -> None:
    torch.set_num_threads(8)
    recipe = json.loads((OUT / "propagator_recipe.json").read_text())
    fit = json.loads((OUT / "fit_completed.json").read_text())
    assert fit["status"] == "completed" and fit["ae_unchanged"]
    assert recipe["evaluation_ids"] == IDS and recipe["evaluation_frames"] == list(range(1, 51))
    assert recipe["final_test_used"] is False
    assert sha(AE / "ae.pt") == recipe["ae_sha256"] == fit["ae_sha256"]
    assert sha(OUT / "propagator.pt") == fit["propagator_sha256"]
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    assert sha(BASE / "data_manifest.json") == recipe["data_manifest_sha256"]
    result = load_experiment_bundle(OUT / "propagator.pt", cfg=recipe["config"], device="cpu")
    rows = []
    for name in SOURCES:
        simulations = source_data(name, result["params"], manifest)
        table = evaluate({**result, "val_data": simulations}, seed=123, latent_dim=2,
                         output=OUT / "evaluation_first50" / name, horizon=50, split="test")
        assert set(table["trajectory_id"]) == set(IDS)
        assert set(table["frame"]) == set(range(51))
        rows.append(table)
        if name == "stiffness_low":
            sim = simulations[IDS.index(119)]
            reference, _ = pref(sim[0])
            sides = directional_side_indices_from_box(reference, quantile=0.10)
            physical_positions = np.stack([physical(graph, sim[0]).x[:, :2].detach().cpu().numpy()
                                           for graph in sim[:51]])
            physical_positions[0] = reference.x[:, :2].detach().cpu().numpy()
            np.savez_compressed(OUT / "evaluation_first50" / "stiffness119_unedited_positions.npz",
                                physical_positions=physical_positions, frames=np.arange(51),
                                reference_positions=physical_positions[0],
                                left=np.asarray(sides["left"]), right=np.asarray(sides["right"]),
                                top=np.asarray(sides["top"]), bottom=np.asarray(sides["bottom"]))
            baseline = [{"source": name, "trajectory_id": 119, "frame": frame,
                         "true_p_ratio": pratio(reference, physical(sim[frame], sim[0]), sides)}
                        for frame in range(1, 51)]
            pd.DataFrame(baseline).to_csv(OUT / "evaluation_first50" / "stiffness119_unedited_pcurve.csv", index=False)
    table = pd.concat(rows, ignore_index=True)
    target = OUT / "evaluation_first50"
    table.to_csv(target / "per_network.csv", index=False)
    summary = []
    for (source, mode, frame), group in table.loc[table.frame.between(1, 50)].groupby(["source", "mode", "frame"]):
        good = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_p_ratio", "pred_p_ratio"])
        summary.append({"source": source, "mode": mode, "frame": int(frame),
                        "p_ratio_r2": r2(good.true_p_ratio, good.pred_p_ratio),
                        "p_ratio_valid": len(good), "p_ratio_total": len(group),
                        "coordinate_mse_mean": float((group.displacement_sse / (2 * group.nodes)).mean())})
    pd.DataFrame(summary).to_csv(target / "source_frame_summary.csv", index=False)
    windows = []
    for (source, mode, identity), group in table.groupby(["source", "mode", "trajectory_id"]):
        windows.append({"source": source, "mode": mode, "trajectory_id": int(identity),
                        "true_window_p_ratio": window_fit(group, "true"),
                        "pred_window_p_ratio": window_fit(group, "pred")})
    window_table = pd.DataFrame(windows)
    window_table.to_csv(target / "window10_50_per_network.csv", index=False)
    window_summary = []
    for (source, mode), group in window_table.groupby(["source", "mode"]):
        good = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_window_p_ratio", "pred_window_p_ratio"])
        window_summary.append({"source": source, "mode": mode,
                               "window10_50_p_ratio_r2": r2(good.true_window_p_ratio, good.pred_window_p_ratio),
                               "valid": len(good), "total": len(group)})
    pd.DataFrame(window_summary).to_csv(target / "window10_50_summary.csv", index=False)
    assert sha(AE / "ae.pt") == recipe["ae_sha256"]
    dump(target / "completed.json", {"status": "completed", "job_id": os.environ["PBS_JOBID"],
                                      "ae_sha256": recipe["ae_sha256"],
                                      "propagator_sha256": fit["propagator_sha256"],
                                      "source_ids": {name: IDS for name in SOURCES},
                                      "endpoint_frames": list(range(1, 51)),
                                      "supplemental_window_fit_frames": [10, 50],
                                      "supplemental_window_fit_estimator": "negative ratio of separate intercept OLS slopes of boundary strain x and y versus frame, frames10-50",
                                      "endpoint_estimator": "physical inverse; fixed original frame0 quantile0.10 directional sides",
                                      "final_test_used": False})


if __name__ == "__main__":
    main()
