"""Shared immutable data, model, geometry, and scoring for the two-frame pilot."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box

from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder, make_canonical_propagator
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
from lss.dynamics.position_evaluation import _pref, physical
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.dynamics.simulation import batch_delta_graphs, compact_reference_edge_features, reference_positions_for_model
from lss.dynamics.training import encode_frame_latent
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from thermal_metric import frame_time_ols_p_ratio

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_matched_rollout"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
HORIZONS = (10, 20, 50, 100, 150, 200)
VAL_TIMES = tuple(sorted(set(int(round(x)) for x in np.linspace(1, 498, 32))))
assert len(VAL_TIMES) == 32 and VAL_TIMES[0] == 1 and VAL_TIMES[-1] == 498


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs():
    base_code = ROOT / PROTOCOL["frozen_base_code"]
    assert sha(base_code / "run.py") == PROTOCOL["frozen_base_run_sha256"]
    baseline_path = ROOT / PROTOCOL["baseline_ae"]
    assert sha(baseline_path) == PROTOCOL["baseline_ae_sha256"]
    manifest_path, split_path = ROOT / PROTOCOL["data_manifest"], ROOT / PROTOCOL["split"]
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert manifest["status"] == "complete"
    assert split["sources"] == PROTOCOL["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert max(split["train_ids_by_count"]["20"]) < 60
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    base = imported("frozen_matched_base", base_code / "run.py")
    train, val = base.load_partition(manifest, split, 499)
    return base, manifest, split, train, val


def load_ae():
    bundle = torch.load(ROOT / PROTOCOL["baseline_ae"], map_location="cpu", weights_only=False)
    assert bundle["latent_dim"] == 2 and bundle["target"] == "raw"
    assert bundle["training_last_frame"] == 499 and bundle["seed"] == 123
    norm = bundle["normalizers"]
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
    model.edge_mode = "compact_stored"
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                                 norm["ref_edge_mean"], norm["ref_edge_std"])
    model.load_state_dict(bundle["model_state_dict"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, norm


def prepare_record(sim: list) -> dict:
    ref = sim[0]
    positions = torch.stack([frame.x[:, :2].float() for frame in sim])
    assert positions.shape[0] == 500 and torch.isfinite(positions).all()
    assert all(int(frame.time) == 200 * t for t, frame in enumerate(sim))
    physical_ref, _ = _pref(ref)
    half = ref.reference_box_half_extent.double()[:2]
    center = ref.reference_box_center.double()[:2]
    assert half.shape == (2,) and bool((half > 0).all())
    ref_phys = ref.reference_context_positions.float()[:, :2]
    assert torch.allclose(positions[0].double() * half + center, ref_phys.double(), atol=2e-5, rtol=0)
    raw_index = ref.edge_index.long()
    pair = torch.sort(raw_index, dim=0).values
    pair_key = pair[0] * len(ref.x) + pair[1]
    order = torch.argsort(pair_key)
    key_sorted = pair_key[order]
    keep = torch.ones_like(key_sorted, dtype=torch.bool)
    keep[1:] = key_sorted[1:] != key_sorted[:-1]
    index = pair[:, order][:, keep]
    stiffness_all = ref.edge_attr.float()[:, 3]
    stiffness = stiffness_all[order][keep]
    assert index.shape[1] > 0 and bool((stiffness > 0).all())
    if bool((~keep).any()):
        unique_key, inverse = torch.unique(key_sorted, return_inverse=True)
        mins = torch.full((len(unique_key),), float("inf")).scatter_reduce_(
            0, inverse, stiffness_all[order], reduce="amin", include_self=True)
        maxs = torch.full((len(unique_key),), -float("inf")).scatter_reduce_(
            0, inverse, stiffness_all[order], reduce="amax", include_self=True)
        assert torch.allclose(mins, maxs, atol=1e-6, rtol=1e-6)
    box0 = ref.box_tensor.float()[:2]
    assert box0.shape == (2,) and bool((box0 > 0).all())
    return {"source": str(ref.source_name), "trajectory_id": int(ref.source_sim_id),
            "positions": positions, "reference": ref, "physical_reference": physical_ref,
            "ref_physical": ref_phys, "half": half, "center": center,
            "edge_index": index, "stiffness": stiffness, "box0": box0}


def prepare_records(sims: list) -> list[dict]:
    return [prepare_record(sim) for sim in sims]


def periodic(vector: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    return vector - torch.round(vector / box) * box


def edge_features(record: dict, current: torch.Tensor) -> torch.Tensor:
    src, dst = record["edge_index"]
    ref = record["positions"][0]
    box = record["box0"]
    ref_vec = periodic(ref[dst] - ref[src], box)
    cur_vec = periodic(current[dst] - current[src], box)
    ref_len = torch.linalg.vector_norm(ref_vec, dim=-1, keepdim=True)
    cur_len = torch.linalg.vector_norm(cur_vec, dim=-1, keepdim=True)
    stiffness = record["stiffness"].reshape(-1, 1)
    one = torch.ones_like(stiffness)
    zero = torch.zeros_like(stiffness)
    return torch.cat((ref_vec, cur_vec, ref_len, cur_len, cur_len-ref_len,
                      stiffness, one, zero), dim=-1)


def node_features(record: dict, previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    return torch.cat((record["ref_physical"], current-record["positions"][0],
                      current-previous), dim=-1)


def physical_xy(record: dict, positions: torch.Tensor | np.ndarray) -> np.ndarray:
    array = positions.detach().cpu().numpy() if isinstance(positions, torch.Tensor) else positions
    return array.astype(np.float64) * record["half"].numpy() + record["center"].numpy()


def physical_truth(record: dict) -> np.ndarray:
    result = physical_xy(record, record["positions"][:201])
    result[0] = record["physical_reference"].x[:, :2].double().numpy()
    return result


def assert_baseline_truth_parity(paths: list[tuple[dict, np.ndarray, np.ndarray]]) -> None:
    baseline = pd.read_csv(ROOT / "notebooks/results/mixed200_reduced_temperature_ae/h499_d2_raw_s123/development/per_network_prefix.csv")
    baseline = baseline[baseline.horizon == 200].set_index(["source", "trajectory_id"])
    assert len(baseline) == 80
    for record, truth, _ in paths:
        sides = directional_side_indices_from_box(record["physical_reference"], quantile=0.10)
        fit = frame_time_ols_p_ratio(truth, sides, frame_index=np.arange(201),
            min_frames=8, min_axial_total_strain=1e-3)
        row = baseline.loc[(record["source"], record["trajectory_id"])]
        assert bool(fit["valid"]) == bool(row["true_valid"])
        assert np.isclose(float(fit["p_ratio"]), float(row["true_p_ratio"]), atol=1e-10, rtol=0)


def development_sims(manifest: dict, split: dict):
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        ids = split["development_ids"]
        source = {"name": name, "label": name, "path": entry["cache_path"], "dataset_name": name,
            "source_name": name, "coordinate_normalization": "position_normalization",
            "dataset_mixture": [{"name": name, "label": name, "path": entry["cache_path"],
                                 "train_count": 0, "val_count": len(ids),
                                 "split_indices": {"train": [], "val": ids, "test": []}}]}
        _, simulations, _, _ = resolve_train_val_test(source, {"pos_dim": 2}, split_seed=123)
        assert [int(sim[0].source_sim_id) for sim in simulations] == ids
        for sim in simulations:
            yield sim


def score_paths(folder: Path, mode: str, paths: list[tuple[dict, np.ndarray, np.ndarray]]) -> None:
    folder.mkdir(exist_ok=False)
    output = folder / "development"
    output.mkdir(exist_ok=False)
    positions_dir = output / "positions"
    positions_dir.mkdir()
    frame_rows, prefix_rows = [], []
    for record, truth, prediction in paths:
        assert truth.shape == prediction.shape and truth.shape[0] == 201
        source, trajectory_id = record["source"], record["trajectory_id"]
        sides = directional_side_indices_from_box(record["physical_reference"], quantile=0.10)
        np.savez_compressed(positions_dir / f"{source}_{trajectory_id:03d}.npz",
                            true_xy=truth, pred_xy=prediction, frames=np.arange(201))
        def strains(pos):
            width = pos[:, sides["right"], 0].mean(1) - pos[:, sides["left"], 0].mean(1)
            height = pos[:, sides["top"], 1].mean(1) - pos[:, sides["bottom"], 1].mean(1)
            return (width-width[0])/width[0], (height-height[0])/height[0]
        tx, ty = strains(truth)
        px, py = strains(prediction)
        for t in range(201):
            frame_rows.append({"source": source, "trajectory_id": trajectory_id, "mode": mode,
                "frame": t, "true_strain_x": tx[t], "true_strain_y": ty[t],
                "pred_strain_x": px[t], "pred_strain_y": py[t],
                "position_mse_physical": float(np.square(prediction[t]-truth[t]).mean())})
        for h in HORIZONS:
            true_fit = frame_time_ols_p_ratio(truth[:h+1], sides, frame_index=np.arange(h+1),
                min_frames=8, min_axial_total_strain=1e-3)
            pred_fit = frame_time_ols_p_ratio(prediction[:h+1], sides, frame_index=np.arange(h+1),
                min_frames=8, min_axial_total_strain=1e-3)
            prefix_rows.append({"source": source, "trajectory_id": trajectory_id, "mode": mode,
                "horizon": h, "true_p_ratio": true_fit["p_ratio"],
                "pred_p_ratio": pred_fit["p_ratio"], "true_valid": true_fit["valid"],
                "pred_valid": pred_fit["valid"],
                "true_axial_span": true_fit["slope_x"]*h,
                "pred_axial_span": pred_fit["slope_x"]*h,
                "true_transverse_span": true_fit["slope_y"]*h,
                "pred_transverse_span": pred_fit["slope_y"]*h,
                "true_valid_frames": true_fit["valid_frames"],
                "pred_valid_frames": pred_fit["valid_frames"]})
    frames, prefixes = pd.DataFrame(frame_rows), pd.DataFrame(prefix_rows)
    assert len(prefixes) == 80*len(HORIZONS) and len(frames) == 80*201
    summaries = []
    for (source, horizon), group in prefixes.groupby(["source", "horizon"]):
        score = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        at_h = frames[(frames.source == source) & (frames.frame == horizon)]
        summary = {"source": source, "mode": mode, "horizon": horizon,
            "p_ratio_r2": score["p_ratio_r2"], "p_ratio_mae": score["mae"],
            "valid": score["valid"], "total": score["total"],
            "true_valid": score["true_valid"], "pred_nonfinite": score["pred_nonfinite"],
            "position_mse_physical": float(at_h.position_mse_physical.mean())}
        for component in ("axial", "transverse"):
            a = group[f"true_{component}_span"].to_numpy(dtype=float)
            b = group[f"pred_{component}_span"].to_numpy(dtype=float)
            pair = np.isfinite(a) & np.isfinite(b)
            summary[f"{component}_span_mae"] = float(np.abs(a[pair]-b[pair]).mean()) if pair.any() else float("nan")
            summary[f"{component}_span_valid"] = int(pair.sum())
        summaries.append(summary)
    frames.to_csv(output / "per_network_frame.csv", index=False)
    prefixes.to_csv(output / "per_network_prefix.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "source_horizon_summary.csv", index=False)


def make_models():
    return make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2)), NormalizedAccelerationGNN(
        node_dim=6, edge_dim=10, hidden_dim=64, steps=4)
