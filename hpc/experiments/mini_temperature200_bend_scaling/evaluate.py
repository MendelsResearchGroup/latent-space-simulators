#!/usr/bin/env python3
"""Frozen AE count comparison on disjoint bend calibration/evaluation networks."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import directional_side_indices_from_box
from lss.dynamics.experiment import _load_ae_cache, resolve_train_val_test
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent

_EVALUATOR_PATH = Path(os.environ["LSS_BASE_CODE"]) / "evaluate.py"
_SPEC = importlib.util.spec_from_file_location("frozen_200md_evaluate", _EVALUATOR_PATH)
_FROZEN_EVAL = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_FROZEN_EVAL)
physical = _FROZEN_EVAL.physical
pref = _FROZEN_EVAL.pref
pratio = _FROZEN_EVAL.pratio


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling"
CAL = list(range(60, 80))
EVAL = list(range(80, 120))
FRAMES = (1, 5, 10, 20, 50, 100, 199, 499)
EXAMPLES = (80, 97, 103, 111, 116)


def sha(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def source_data(name: str, ids: list[int], params: dict, manifest: dict):
    path = manifest["datasets"][name]["cache_path"]
    spec = {
        "name": name, "label": name, "path": path,
        "train_count": 0, "val_count": len(ids),
        "split_indices": {"train": [], "val": ids, "test": []},
    }
    source = {
        "name": name, "label": name, "path": path, "dataset_name": name,
        "source_name": name, "dataset_mixture": [spec],
        "coordinate_normalization": "position_normalization",
    }
    _, simulations, _, _ = resolve_train_val_test(source, params, split_seed=123)
    assert [int(sim[0].source_sim_id) for sim in simulations] == ids
    return simulations


def bend(values: np.ndarray) -> np.ndarray:
    return values - values[0] - np.linspace(0.0, 1.0, len(values)) * (values[-1] - values[0])


def r2(truth: np.ndarray, pred: np.ndarray) -> float:
    denominator = float(np.square(truth - truth.mean()).sum())
    return float(1 - np.square(truth - pred).sum() / denominator) if denominator > 0 else float("nan")


@torch.no_grad()
def score_simulation(ae, params, norm, sim, count: int, split: str) -> tuple[list[dict], list[dict]]:
    ref = sim[0]
    physical_reference, _ = pref(ref)
    sides = directional_side_indices_from_box(physical_reference, quantile=0.10)
    source = str(ref.source_name)
    identity = int(ref.source_sim_id)
    all_frames = set(range(21)) if source == "node_low" else set()
    all_frames.update(FRAMES if split == "evaluation" else ())
    ref_height = float(physical_reference.x[sides["top"], 1].mean() - physical_reference.x[sides["bottom"], 1].mean())
    rows, endpoints = [], []
    z0 = None
    box0 = None
    for frame in sorted(all_frames):
        z = encode_frame_latent(ae, sim, frame, pos_dim=2, node_feature_mode=params["node_feature_mode"], normalizers=norm, device="cpu")
        if frame == 0:
            z0 = z.detach().cpu().reshape(-1).numpy().copy()
        pred = decode_latent_to_graph(ae, sim, z, frame, pos_dim=2, ae_target_mode=params["ae_target_mode"], normalizers=norm, device="cpu")
        true_phys = physical(sim[frame], ref)
        pred_phys = physical(pred, ref)
        if frame == 0:
            true_phys.x[:, :2] = physical_reference.x[:, :2]
            box0 = float(true_phys.box.y2 - true_phys.box.y1)
        if source == "node_low" and frame <= 20:
            true_height = float(true_phys.x[sides["top"], 1].mean() - true_phys.x[sides["bottom"], 1].mean())
            pred_height = float(pred_phys.x[sides["top"], 1].mean() - pred_phys.x[sides["bottom"], 1].mean())
            row = {"count": count, "split": split, "source": source, "trajectory_id": identity, "frame": frame,
                   "dz0": float(z.reshape(-1)[0] - z0[0]), "dz1": float(z.reshape(-1)[1] - z0[1]),
                   "true_box_ey": float((true_phys.box.y2 - true_phys.box.y1) / box0 - 1),
                   "true_node_ey": true_height / ref_height - 1,
                   "pred_node_ey": pred_height / ref_height - 1}
            rows.append(row)
        if split == "evaluation" and frame in FRAMES:
            endpoints.append({"count": count, "source": source, "trajectory_id": identity, "frame": frame,
                              "true_p_ratio": pratio(physical_reference, true_phys, sides),
                              "pred_p_ratio": pratio(physical_reference, pred_phys, sides)})
    return rows, endpoints


def main() -> None:
    torch.set_num_threads(8)
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    raw_rows, p_rows = [], []
    checkpoints = {}
    for count, folder in ((20, BASE / "joint_low"), (40, OUT / "count40_seed123")):
        checkpoint = folder / "ae.pt"
        checkpoints[str(count)] = sha(checkpoint)
        recipe = json.loads((folder / "recipe.json").read_text())
        result = _load_ae_cache(checkpoint, recipe["config"], device="cpu")
        ae, params, norm = result["ae"], result["params"], result["normalizers"]
        for name in ("node_low", "stiffness_low"):
            for split, ids in (("calibration", CAL), ("evaluation", EVAL)):
                if split == "calibration" and name == "stiffness_low":
                    continue
                simulations = source_data(name, ids, params, manifest)
                for sim in simulations:
                    curves, endpoints = score_simulation(ae, params, norm, sim, count, split)
                    raw_rows.extend(curves)
                    p_rows.extend(endpoints)
                del simulations
                gc.collect()
        del result
        gc.collect()
    curves = pd.DataFrame(raw_rows)
    p = pd.DataFrame(p_rows)
    curves.to_csv(OUT / "early_curves.csv", index=False)
    p.to_csv(OUT / "ae_pratio_per_network.csv", index=False)
    network_rows, prediction_rows, coefficients = [], [], []
    for count, part in curves.groupby("count"):
        cal = part[part.split == "calibration"].copy()
        for key in ("dz0", "dz1", "true_box_ey"):
            cal[key + "_bend"] = cal.groupby("trajectory_id")[key].transform(lambda x: bend(x.to_numpy(float)))
        beta = np.linalg.lstsq(cal[["dz0_bend", "dz1_bend"]].to_numpy(float), cal["true_box_ey_bend"].to_numpy(float), rcond=None)[0]
        coefficients.append({"count": count, "beta_z0": float(beta[0]), "beta_z1": float(beta[1]), "calibration_networks": 20})
        eva = part[part.split == "evaluation"].copy()
        for _, group in eva.groupby("trajectory_id"):
            group = group.sort_values("frame")
            identity = int(group.trajectory_id.iloc[0])
            truth_box = bend(group.true_box_ey.to_numpy(float))
            truth_node = bend(group.true_node_ey.to_numpy(float))
            pred_node = bend(group.pred_node_ey.to_numpy(float))
            dz = np.column_stack([bend(group.dz0.to_numpy(float)), bend(group.dz1.to_numpy(float))])
            readout = dz @ beta
            box_den = np.linalg.norm(truth_box)
            node_den = np.linalg.norm(truth_node)
            network_rows.append({"count": count, "trajectory_id": identity,
                                 "readout_box_bend_relative_error": float(np.linalg.norm(readout - truth_box) / box_den) if box_den > 0 else float("nan"),
                                 "decoder_node_bend_relative_error": float(np.linalg.norm(pred_node - truth_node) / node_den) if node_den > 0 else float("nan"),
                                 "box_bend_valid": bool(box_den > 0), "node_bend_valid": bool(node_den > 0),
                                 "shown_example": identity in EXAMPLES})
            prediction_rows.extend({"count": count, "trajectory_id": identity, "frame": int(frame),
                                    "true_box_bend": float(tb), "readout_box_bend": float(rb),
                                    "true_node_bend": float(tn), "pred_node_bend": float(pn)}
                                   for frame, tb, rb, tn, pn in zip(group.frame, truth_box, readout, truth_node, pred_node))
    pd.DataFrame(coefficients).to_csv(OUT / "readout_coefficients.csv", index=False)
    networks = pd.DataFrame(network_rows)
    networks.to_csv(OUT / "bend_per_network.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUT / "bend_curves.csv", index=False)
    summary = []
    predictions = pd.DataFrame(prediction_rows)
    for count, group in networks.groupby("count"):
        group_curves = predictions[predictions["count"] == count]
        for metric in ("readout_box", "decoder_node"):
            column = metric + "_bend_relative_error"
            good = group[column].dropna()
            truth = group_curves["true_box_bend" if metric == "readout_box" else "true_node_bend"].to_numpy(float)
            pred = group_curves["readout_box_bend" if metric == "readout_box" else "pred_node_bend"].to_numpy(float)
            summary.append({"count": count, "metric": metric, "pooled_bend_r2": r2(truth, pred),
                            "median_relative_error": float(good.median()), "valid": len(good), "total": len(group)})
    pd.DataFrame(summary).to_csv(OUT / "bend_summary.csv", index=False)
    p_summary = []
    for (count, source, frame), group in p.groupby(["count", "source", "frame"]):
        good = group.dropna(subset=["true_p_ratio", "pred_p_ratio"])
        p_summary.append({"count": count, "source": source, "frame": frame,
                          "ae_reconstruction_p_ratio_r2": r2(good.true_p_ratio.to_numpy(float), good.pred_p_ratio.to_numpy(float)),
                          "valid": len(good), "total": len(group)})
    pd.DataFrame(p_summary).to_csv(OUT / "ae_pratio_summary.csv", index=False)
    (OUT / "evaluation.json").write_text(json.dumps({
        "status": "completed", "job_id": os.environ["PBS_JOBID"], "checkpoint_sha256": checkpoints,
        "calibration_ids": CAL, "evaluation_ids": EVAL, "frames_bend": [0, 20], "frames_p_ratio": FRAMES,
        "shown_node_ids": EXAMPLES, "readout": "no-intercept OLS of chord-detrended dz0,dz1 onto true box epsilon_y bend; calibration only",
        "decoder_bend": "fixed frame0 quantile0.10 top/bottom node groups; physical y span strain, same estimator for true and decoded positions",
        "p_ratio": "physical endpoint fixed frame0 quantile0.10 sides, source-wise AE reconstruction; no autonomous model trained",
        "final_test_used": False,
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
