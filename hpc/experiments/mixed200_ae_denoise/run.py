"""Four-cell AE-only raw versus local-mean target comparison."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box

from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.position_evaluation import _p_ratio, _pref, physical
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.dynamics.simulation import (ae_target_tensor, batch_delta_graphs, fit_ae_target_stats,
    fit_edge_stats, fit_reference_edge_stats, make_frame_index)
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent
from thermal_metric import frame_time_ols_p_ratio


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OUT = ROOT / "notebooks/results/mixed200_ae_denoise"
CODE = Path(__file__).resolve().parent
HORIZONS = (10, 20, 50, 100, 150, 200)
EVAL_FRAMES = 201


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def source_spec(manifest: dict, split: dict) -> dict:
    mixture = []
    for name in split["sources"]:
        path = manifest["datasets"][name]["cache_path"]
        mixture.append({"name": name, "label": name, "path": path, "train_count": 20,
                        "val_count": 20, "split_indices": {"train": split["train_ids_by_count"]["20"],
                            "val": split["validation_ids"], "test": []}})
    return {"name": "mixed200_ae_denoise", "label": "mixed200_ae_denoise", "path": mixture[0]["path"],
            "dataset_name": "mixed200_ae_denoise", "source_name": "mixed200_ae_denoise",
            "coordinate_normalization": "position_normalization", "dataset_mixture": mixture}


def load_partition(manifest: dict, split: dict, train_horizon: int) -> tuple[list, list]:
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization", "edge_mode": "compact_stored"}
    train, val, _, _ = resolve_train_val_test(source_spec(manifest, split), params, split_seed=123)
    for partition, sims, ids in (("train", train, split["train_ids_by_count"]["20"]),
                                  ("validation", val, split["validation_ids"])):
        for name in split["sources"]:
            selected = [sim for sim in sims if str(sim[0].source_name) == name]
            assert [int(sim[0].source_sim_id) for sim in selected] == ids, (partition, name)
            assert all(len(sim) == 500 for sim in selected)
            assert all(int(sim[t].time) == 200 * t for sim in selected for t in range(train_horizon + 1))
    return train, val


def raw_normalizers(train: list, train_horizon: int) -> dict[str, torch.Tensor]:
    rows = make_frame_index(train, frame_skip=1, max_frames_per_sim=train_horizon + 1, include_last=True)
    assert {t for _, t in rows} == set(range(train_horizon + 1))
    mean, std = fit_ae_target_stats(train, rows, pos_dim=2, batch_graphs=32, device="cpu",
                                   target_mode="normalized_delta", node_feature_mode="normalized_delta")
    node_mean, node_std = mean, std
    edge_mean, edge_std = fit_edge_stats(train, rows, pos_dim=2, batch_graphs=32,
                                          device="cpu", edge_mode="compact_stored")
    ref_mean, ref_std = fit_reference_edge_stats(train, rows, pos_dim=2, batch_graphs=32,
                                                  device="cpu", edge_mode="compact_stored")
    return {"target_mean": mean, "target_std": std, "node_feature_mean": node_mean,
            "node_feature_std": node_std, "edge_mean": edge_mean, "edge_std": edge_std,
            "ref_edge_mean": ref_mean, "ref_edge_std": ref_std}


def target_cache(sims: list, target: str, train_horizon: int) -> list[torch.Tensor]:
    output = []
    for sim in sims:
        ref = sim[0].x[:, :2].float()
        scale = (ref.max(0).values - ref.min(0).values).clamp_min(1e-6)
        raw = torch.stack([(sim[t].x[:, :2].float() - ref) / scale for t in range(train_horizon + 1)])
        assert torch.count_nonzero(raw[0]) == 0
        if target == "raw":
            selected = raw
        else:
            assert target == "local_mean9"
            selected = torch.stack([raw[max(0, t - 4):min(train_horizon, t + 4) + 1].mean(0)
                                    for t in range(train_horizon + 1)])
            selected[0] = 0.0
        assert torch.isfinite(selected).all()
        output.append(selected)
    return output


def forward_batch(model, norm, sims, rows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    packed = batch_delta_graphs(sims, rows, pos_dim=2, device="cpu",
                                node_feature_mode="normalized_delta", edge_mode="compact_stored")
    observed = ae_target_tensor(packed, "normalized_delta")
    assert torch.equal(packed["node_feature"], observed)
    prediction, _ = model(
        (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"],
        packed["ref_pos"], (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
        (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
        packed["edge_index"], packed["batch"],
    )
    return prediction, packed["batch"], observed


def batch_loss(prediction, batch, norm, targets, rows) -> torch.Tensor:
    truth = torch.cat([targets[i][t] for i, t in rows], dim=0)
    standardized = (truth - norm["target_mean"]) / norm["target_std"]
    error = (prediction - standardized).square().mean(-1)
    return torch.stack([error[batch == j].mean() for j in range(len(rows))]).mean()


def objective(model, norm, sims, targets, rows, *, target: str) -> torch.Tensor:
    prediction, batch, observed = forward_batch(model, norm, sims, rows)
    if target == "raw":
        truth = torch.cat([targets[i][t] for i, t in rows], dim=0)
        assert torch.allclose(truth, observed, atol=2e-7, rtol=0)
    return batch_loss(prediction, batch, norm, targets, rows)


@torch.no_grad()
def validation(model, norm, sims, raw, smooth) -> dict:
    model.eval()
    out = {}
    for name in ("node_mixed", "stiffness_mixed"):
        rows = [(i, t) for i, sim in enumerate(sims) if str(sim[0].source_name) == name
                for t in range(raw[0].shape[0])]
        totals = {"raw": 0.0, "local_mean9": 0.0}
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            prediction, batch, _ = forward_batch(model, norm, sims, part)
            totals["raw"] += float(batch_loss(prediction, batch, norm, raw, part)) * len(part)
            totals["local_mean9"] += float(batch_loss(prediction, batch, norm, smooth, part)) * len(part)
        for target in totals:
            out[f"val_{target}_{name}"] = totals[target] / len(rows)
    for target in ("raw", "local_mean9"):
        out[f"val_{target}"] = float(np.mean([out[f"val_{target}_{name}"]
                for name in ("node_mixed", "stiffness_mixed")]))
    return out


def train(dim: int, target: str, train_horizon: int, manifest: dict, split: dict, folder: Path) -> None:
    seed_everything(123)
    train_sims, val_sims = load_partition(manifest, split, train_horizon)
    norm = raw_normalizers(train_sims, train_horizon)
    train_raw, val_raw = target_cache(train_sims, "raw", train_horizon), target_cache(val_sims, "raw", train_horizon)
    train_smooth, val_smooth = target_cache(train_sims, "local_mean9", train_horizon), target_cache(val_sims, "local_mean9", train_horizon)
    train_target = train_raw if target == "raw" else train_smooth
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=dim))
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"], norm["ref_edge_mean"], norm["ref_edge_std"])
    model.edge_mode = "compact_stored"
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(len(train_sims)) for t in range(train_horizon + 1)]
    history = []
    for epoch in range(61):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            loss = objective(model, norm, train_sims, train_target, part, target=target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(part)
        metrics = validation(model, norm, val_sims, val_raw, val_smooth)
        history.append({"epoch": epoch, "phase": "arm_target_warmup" if epoch == 0 else "uniform",
                        "train_loss": total / len(rows), **metrics})
        pd.DataFrame(history).to_csv(folder / "ae_history.csv", index=False)
        score = metrics[f"val_{target}"]
        print(target, dim, epoch, score, flush=True)
        if epoch == 0 or score < best_score - 1e-8:
            best_score, best_epoch = score, epoch
            selected_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state_dict": selected_state,
                "normalizers": {key: value.cpu() for key, value in norm.items()},
                "latent_dim": dim, "target": target, "seed": 123,
                "selected_epoch": best_epoch, "selected_validation_loss": best_score,
                "training_last_frame": train_horizon,
                "source": source_spec(manifest, split)}, folder / "ae.pt")
    final_state = copy.deepcopy(model.state_dict())
    torch.save({"model_state_dict": final_state, "final_epoch": 60,
                "selected_epoch": best_epoch, "training_last_frame": train_horizon,
                "target": target, "latent_dim": dim}, folder / "ae_final.pt")
    dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_loss": best_score,
        "checkpoint_sha256": sha(folder / "ae.pt"), "final_diagnostic_sha256": sha(folder / "ae_final.pt"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims


def metric(positions: np.ndarray, sides: dict, horizon: int) -> dict:
    value = frame_time_ols_p_ratio(positions[:horizon + 1], sides,
        frame_index=np.arange(horizon + 1), min_frames=8, min_axial_total_strain=1e-3)
    return {key: value[key] for key in ("p_ratio", "valid", "valid_frames", "total_frames",
        "slope_x", "slope_y", "fit_r2_x", "fit_r2_y", "fitted_axial_total_strain")}


@torch.no_grad()
def evaluate_sim(model, norm, sim, dim: int, target: str) -> tuple[list[dict], list[dict], np.ndarray, np.ndarray]:
    ref = sim[0]
    reference, _ = _pref(ref)
    sides = directional_side_indices_from_box(reference, quantile=0.10)
    truth = [physical(sim[t], ref) for t in range(EVAL_FRAMES)]
    truth[0].x[:, :2] = reference.x[:, :2]
    predicted = []
    for t in range(EVAL_FRAMES):
        z = encode_frame_latent(model, sim, t, pos_dim=2, node_feature_mode="normalized_delta",
                                normalizers=norm, device="cpu")
        predicted.append(decode_latent_to_graph(model, sim, z, t, pos_dim=2,
                              ae_target_mode="normalized_delta", normalizers=norm, device="cpu"))
    true_xy = np.stack([graph.x[:, :2].numpy() for graph in truth])
    pred_phys = [physical(graph, ref) for graph in predicted]
    pred_xy = np.stack([graph.x[:, :2].numpy() for graph in pred_phys])
    def strains(pos):
        width = pos[:, sides["right"], 0].mean(1) - pos[:, sides["left"], 0].mean(1)
        height = pos[:, sides["top"], 1].mean(1) - pos[:, sides["bottom"], 1].mean(1)
        assert np.isfinite([width[0], height[0]]).all() and width[0] != 0 and height[0] != 0
        return (width - width[0]) / width[0], (height - height[0]) / height[0]
    tx, ty = strains(true_xy)
    px, py = strains(pred_xy)
    network = {"source": str(ref.source_name), "trajectory_id": int(ref.source_sim_id),
               "latent_dim": dim, "target": target}
    frames = [{**network, "frame": t, "md_step": t * 200, "true_strain_x": tx[t],
               "true_strain_y": ty[t], "pred_strain_x": px[t], "pred_strain_y": py[t],
               "true_endpoint_p_ratio": _p_ratio(reference, truth[t], sides),
               "pred_endpoint_p_ratio": _p_ratio(reference, pred_phys[t], sides),
               "position_mse_physical": float(np.square(true_xy[t] - pred_xy[t]).mean())}
              for t in range(EVAL_FRAMES)]
    prefixes = []
    for horizon in HORIZONS:
        true_fit, pred_fit = metric(true_xy, sides, horizon), metric(pred_xy, sides, horizon)
        prefixes.append({**network, "horizon": horizon,
            **{f"true_{key}": value for key, value in true_fit.items()},
            **{f"pred_{key}": value for key, value in pred_fit.items()}})
    return frames, prefixes, true_xy, pred_xy


def summarize(prefix: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, horizon), group in prefix.groupby(["source", "horizon"]):
        score = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        endpoint = frames.loc[(frames["source"] == source) & (frames["frame"] == horizon)]
        ep = scalar_prediction_metrics(endpoint.true_endpoint_p_ratio, endpoint.pred_endpoint_p_ratio)
        rows.append({"source": source, "horizon": horizon,
                     "p_ratio_r2": score["p_ratio_r2"], "valid": score["valid"],
                     "total": score["total"], "true_valid": score["true_valid"],
                     "pred_nonfinite": score["pred_nonfinite"],
                     "endpoint_p_ratio_r2": ep["p_ratio_r2"],
                     "endpoint_valid": ep["valid"], "endpoint_total": ep["total"],
                     "median_true_fit_r2_x": float(group.true_fit_r2_x.median()),
                     "median_pred_fit_r2_x": float(group.pred_fit_r2_x.median()),
                     "median_true_fit_r2_y": float(group.true_fit_r2_y.median()),
                     "median_pred_fit_r2_y": float(group.pred_fit_r2_y.median())})
    return pd.DataFrame(rows)


def evaluate(dim: int, target: str, train_horizon: int, manifest: dict, split: dict, folder: Path) -> None:
    done = json.loads((folder / "fit_completed.json").read_text())
    assert done["status"] == "completed" and sha(folder / "ae.pt") == done["checkpoint_sha256"]
    bundle = torch.load(folder / "ae.pt", map_location="cpu", weights_only=False)
    assert bundle["latent_dim"] == dim and bundle["target"] == target
    assert bundle["training_last_frame"] == train_horizon
    norm = bundle["normalizers"]
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=dim))
    model.edge_mode = "compact_stored"
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                                 norm["ref_edge_mean"], norm["ref_edge_std"])
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()
    frames, prefixes = [], []
    output = folder / "development"
    output.mkdir(exist_ok=False)
    positions = output / "positions"
    positions.mkdir()
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        ids = split["development_ids"]
        source = {"name": name, "label": name, "path": entry["cache_path"], "dataset_name": name,
                  "source_name": name, "coordinate_normalization": "position_normalization",
                  "dataset_mixture": [{"name": name, "label": name, "path": entry["cache_path"],
                      "train_count": 0, "val_count": len(ids),
                      "split_indices": {"train": [], "val": ids, "test": []}}]}
        _, sims, _, _ = resolve_train_val_test(source, {"pos_dim": 2}, split_seed=123)
        assert [int(sim[0].source_sim_id) for sim in sims] == ids
        for sim in sims:
            frame_rows, prefix_rows, true_xy, pred_xy = evaluate_sim(model, norm, sim, dim, target)
            frames.extend(frame_rows); prefixes.extend(prefix_rows)
            np.savez_compressed(positions / f"{name}_{int(sim[0].source_sim_id):03d}.npz",
                                true_xy=true_xy, pred_xy=pred_xy, frames=np.arange(EVAL_FRAMES))
    frame_table, prefix_table = pd.DataFrame(frames), pd.DataFrame(prefixes)
    assert len(frame_table) == 2 * 40 * EVAL_FRAMES and len(prefix_table) == 2 * 40 * len(HORIZONS)
    summary = summarize(prefix_table, frame_table)
    assert (summary.total == 40).all() and (summary.endpoint_total == 40).all()
    frame_table.to_csv(output / "per_network_frame.csv", index=False)
    prefix_table.to_csv(output / "per_network_prefix.csv", index=False)
    summary.to_csv(output / "source_horizon_summary.csv", index=False)
    dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": done["checkpoint_sha256"], "development_ids": split["development_ids"],
        "evaluation_frames": [0, 200], "horizons": list(HORIZONS), "test_used_for_selection": False,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def main(dim: int, target: str, train_horizon: int) -> None:
    assert dim == 2
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert {"train_horizon": train_horizon, "latent_dim": dim, "target": target} in protocol["cells"]
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest_path = ROOT / protocol["data_manifest"]
    split_path = ROOT / protocol["split"]
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    for name in split["sources"]:
        assert sha(Path(manifest["datasets"][name]["cache_path"])) == manifest["datasets"][name]["cache_sha256"]
    folder = OUT / f"h{train_horizon}_d{dim}_{target}_s123"
    folder.mkdir(exist_ok=False)
    dump(folder / "recipe.json", {"protocol_sha256": sha(CODE / "protocol.json"),
        "manifest_sha256": sha(manifest_path), "split_sha256": sha(split_path),
        "dimension": dim, "target": target, "training_last_frame": train_horizon,
        "seed": 123, "job_id": os.environ.get("PBS_JOBID"),
        "train_ids": split["train_ids_by_count"]["20"], "validation_ids": split["validation_ids"],
        "development_ids": split["development_ids"], "response_used_for_training_or_selection": False})
    train(dim, target, train_horizon, manifest, split, folder)
    evaluate(dim, target, train_horizon, manifest, split, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--target", choices=("raw", "local_mean9"), required=True)
    parser.add_argument("--train-horizon", type=int, required=True)
    args = parser.parse_args()
    main(args.dim, args.target, args.train_horizon)
