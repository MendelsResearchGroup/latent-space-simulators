#!/usr/bin/env python3
"""Isolated first-two-frame AE and supervised initial-graph bottleneck study."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from graph_utils import directional_side_indices_from_box
from lss.dynamics.autoencoder import NodeDeltaMessagePassingReference16AutoEncoder
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.simulation import (
    ae_target_tensor, batch_delta_graphs, fit_ae_target_stats,
    fit_edge_stats, fit_node_feature_stats, fit_reference_edge_stats,
)


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/mini_temperature200_initial_bottleneck"
SCRIPT = Path(__file__).resolve()
SOURCES = ("node_low", "stiffness_low")
VAL_IDS = list(range(20, 40))
EVAL_IDS = list(range(80, 120))
MAX_STEPS = 1920
CHECK_EVERY = 32
PATIENCE = 12


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def source_spec(manifest: dict, ids: list[int], split: str) -> dict:
    components = []
    for name in SOURCES:
        components.append({
            "name": name, "label": name,
            "path": manifest["datasets"][name]["cache_path"],
            "train_count": len(ids) if split == "train" else 0,
            "val_count": len(ids) if split == "val" else 0,
            "split_indices": {"train": ids if split == "train" else [],
                              "val": ids if split == "val" else [], "test": []},
        })
    return {
        "name": "initial_bottleneck", "label": "initial_bottleneck",
        "path": components[0]["path"], "dataset_name": "initial_bottleneck",
        "source_name": "initial_bottleneck", "dataset_mixture": components,
        "coordinate_normalization": "position_normalization",
    }


def load_split(manifest: dict, ids: list[int], split: str, params: dict):
    source = source_spec(manifest, ids, split)
    train, val, _, _ = resolve_train_val_test(source, params, split_seed=123)
    simulations = train if split == "train" else val
    for name in SOURCES:
        actual = [int(sim[0].source_sim_id) for sim in simulations
                  if str(sim[0].source_name) == name]
        assert actual == ids, (name, actual, ids)
    return simulations


def labels(simulations, evaluator) -> np.ndarray:
    values = []
    for sim in simulations:
        reference, _ = evaluator.pref(sim[0])
        sides = directional_side_indices_from_box(reference, quantile=0.10)
        final = evaluator.physical(sim[499], sim[0])
        values.append(evaluator.pratio(reference, final, sides))
    output = np.asarray(values, dtype=np.float64)
    assert np.isfinite(output).all()
    return output


def fit_normalizers(train, frames: tuple[int, ...]):
    rows = [(index, frame) for index in range(len(train)) for frame in frames]
    common = dict(pos_dim=2, batch_graphs=32, device="cpu")
    target_mean, target_std = fit_ae_target_stats(
        train, rows, target_mode="normalized_delta",
        node_feature_mode="normalized_delta", **common)
    node_mean, node_std = fit_node_feature_stats(
        train, rows, node_feature_mode="normalized_delta", **common)
    edge_mean, edge_std = fit_edge_stats(train, rows, edge_mode="compact_stored", **common)
    ref_edge_mean, ref_edge_std = fit_reference_edge_stats(
        train, rows, edge_mode="compact_stored", **common)
    return dict(target_mean=target_mean, target_std=target_std,
                node_feature_mean=node_mean, node_feature_std=node_std,
                edge_mean=edge_mean, edge_std=edge_std,
                ref_edge_mean=ref_edge_mean, ref_edge_std=ref_edge_std)


def make_model(norm):
    model = NodeDeltaMessagePassingReference16AutoEncoder(
        pos_dim=2, node_feature_dim=2, edge_dim=4, hidden_size=96,
        latent_dim=2, latent_tokens=32, reconstruction_dim=2,
        message_passing_steps=2)
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                                 norm["ref_edge_mean"], norm["ref_edge_std"])
    return model


def forward(model, norm, simulations, rows):
    data = batch_delta_graphs(simulations, rows, pos_dim=2, device="cpu",
                              node_feature_mode="normalized_delta", edge_mode="compact_stored")
    pred, z = model(
        (data["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"],
        data["ref_pos"],
        (data["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
        (data["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
        data["edge_index"], data["batch"])
    return pred, z, data


def endpoint(model, norm, sims, labels_array, mode, head, split):
    rows = []
    model.eval()
    if head is not None:
        head.eval()
    with torch.no_grad():
        for index, sim in enumerate(sims):
            prediction, z, _ = forward(model, norm, sims, [(index, 0)])
            row = {"mode": mode, "split": split,
                   "source": str(sim[0].source_name),
                   "trajectory_id": int(sim[0].source_sim_id),
                   "z0": float(z[0, 0]), "z1": float(z[0, 1]),
                   "final_endpoint_p_ratio": float(labels_array[index])}
            if head is not None:
                row["pred_final_p_ratio"] = float(head(z).reshape(-1)[0])
            rows.append(row)
    return rows


def summarize(rows, mode):
    frame = pd.DataFrame(rows)
    output = []
    for source, subset in frame.groupby("source"):
        y = subset.final_endpoint_p_ratio.to_numpy(float)
        summary = {"mode": mode, "source": source,
                   "valid": int(np.isfinite(y).sum()), "total": len(y)}
        for coordinate in ("z0", "z1"):
            summary[f"{coordinate}_pearson"] = subset[coordinate].corr(subset.final_endpoint_p_ratio)
            summary[f"{coordinate}_spearman"] = subset[coordinate].corr(
                subset.final_endpoint_p_ratio, method="spearman")
        if "pred_final_p_ratio" in subset:
            pred = subset.pred_final_p_ratio.to_numpy(float)
            summary["head_p_r2"] = float(1 - np.square(pred - y).sum() /
                                         np.square(y - y.mean()).sum())
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("ae2", "supervised"))
    parser.add_argument("--count", type=int, choices=(1, 5, 20))
    args = parser.parse_args()
    if args.mode == "supervised" and args.count is None:
        parser.error("--count is required for supervised mode")
    if args.mode == "ae2" and args.count is not None:
        parser.error("--count applies only to supervised mode")
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    seed_everything(456)
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    for name in SOURCES:
        assert sha(Path(manifest["datasets"][name]["cache_path"])) == manifest["datasets"][name]["cache_sha256"]
    count = args.count if args.mode == "supervised" else 1
    folder = OUT / ("ae2_seed456" if args.mode == "ae2" else f"supervised_count{count}_seed456")
    folder.mkdir(parents=True, exist_ok=False)
    base_recipe = json.loads((ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/recipe.json").read_text())
    params = {**base_recipe["config"], **base_recipe["source"]}
    train = load_split(manifest, list(range(count)), "train", params)
    validation = load_split(manifest, VAL_IDS, "val", params)
    evaluation = load_split(manifest, EVAL_IDS, "val", params)
    evaluator = load_module("initial_bottleneck_eval", BASE / "code_v6/evaluate.py")
    train_y = labels(train, evaluator) if args.mode == "supervised" else None
    val_y = labels(validation, evaluator) if args.mode == "supervised" else None
    eval_y = labels(evaluation, evaluator)
    frames = (0, 1) if args.mode == "ae2" else (0,)
    norm = fit_normalizers(train, frames)
    model = make_model(norm)
    head = nn.Linear(2, 1) if args.mode == "supervised" else None
    initial_state = copy.deepcopy(model.state_dict())
    torch.save({"encoder_state_dict": initial_state, "normalizers": norm}, folder / "random_init.pt")
    random_rows = endpoint(model, norm, evaluation, eval_y, args.mode, None, "evaluation")
    for row in random_rows:
        row["mode"] = "random_init"
    pd.DataFrame(random_rows).to_csv(folder / "random_initial_latents.csv", index=False)
    train_rows = [(index, frame) for index in range(len(train)) for frame in frames]
    val_rows = [(index, frame) for index in range(len(validation)) for frame in frames]
    parameters = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    optimizer = torch.optim.Adam(parameters, lr=1e-4, weight_decay=1e-5)

    def objective(sims, rows, target_values):
        prediction, z, batch = forward(model, norm, sims, rows)
        if head is not None:
            indices = [i for i, _ in rows]
            target = torch.as_tensor(target_values[indices], dtype=torch.float32)
            return ((head(z).reshape(-1) - target) ** 2).mean()
        target = (ae_target_tensor(batch, "normalized_delta") - norm["target_mean"]) / norm["target_std"]
        error = (prediction - target).square().mean(dim=-1)
        return torch.stack([error[batch["batch"] == j].mean()
                            for j in range(len(rows))]).mean()

    @torch.no_grad()
    def validate():
        model.eval()
        if head is not None:
            head.eval()
        scores = []
        for name in SOURCES:
            selected = [row for row in val_rows if str(validation[row[0]][0].source_name) == name]
            total = 0.0
            for start in range(0, len(selected), 32):
                chunk = selected[start:start + 32]
                total += float(objective(validation, chunk, val_y)) * len(chunk)
            scores.append(total / len(selected))
        return float(np.mean(scores))

    best = validate()
    best_state = copy.deepcopy(model.state_dict())
    best_head = copy.deepcopy(head.state_dict()) if head is not None else None
    best_step = 0
    bad = 0
    history = [{"step": 0, "val_loss": best}]
    step = 0
    while step < MAX_STEPS and bad < PATIENCE:
        random.shuffle(train_rows)
        for start in range(0, len(train_rows), 32):
            chunk = train_rows[start:start + 32]
            model.train()
            if head is not None:
                head.train()
            loss = objective(train, chunk, train_y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % CHECK_EVERY == 0 or step == MAX_STEPS:
                score = validate()
                history.append({"step": step, "train_loss": float(loss.detach()), "val_loss": score})
                print(args.mode, count, "step", step, "val", score, flush=True)
                if score < best - 1e-8:
                    best = score
                    best_step = step
                    best_state = copy.deepcopy(model.state_dict())
                    best_head = copy.deepcopy(head.state_dict()) if head is not None else None
                    bad = 0
                else:
                    bad += 1
            if step >= MAX_STEPS or bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    if head is not None:
        head.load_state_dict(best_head)
    torch.save({"ae_state_dict": best_state, "head_state_dict": best_head,
                "normalizers": norm, "best_step": best_step,
                "validation_loss": best}, folder / "checkpoint.pt")
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    fitted_rows = endpoint(model, norm, evaluation, eval_y, args.mode, head, "evaluation")
    pd.DataFrame(fitted_rows).to_csv(folder / "initial_latents.csv", index=False)
    pd.DataFrame(summarize(random_rows, "random_init") + summarize(fitted_rows, args.mode)).to_csv(
        folder / "summary.csv", index=False)
    dump(folder / "recipe.json", {
        "mode": args.mode, "seed": 456, "train_ids_per_source": list(range(count)),
        "validation_ids_per_source": VAL_IDS, "evaluation_ids_per_source": EVAL_IDS,
        "training_frames": list(frames), "target": "physical frame499 endpoint p-ratio" if head else "normalized coordinate delta",
        "selection": "equal-source validation p-MSE" if head else "equal-source validation coordinate MSE",
        "architecture": "original reference16 message-passing encoder 96 hidden, 32 tokens, 2 latent; linear scalar head if supervised",
        "lr": 1e-4, "weight_decay": 1e-5, "batch_graphs": 32,
        "max_optimizer_steps": MAX_STEPS, "validation_every_steps": CHECK_EVERY,
        "patience_validation_checks": PATIENCE,
        "data_manifest_sha256": sha(BASE / "data_manifest.json"),
        "reference_recipe_sha256": sha(ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/recipe.json"),
        "script_sha256": sha(SCRIPT), "job_id": os.environ.get("PBS_JOBID"),
    })
    dump(folder / "completed.json", {
        "status": "completed", "mode": args.mode, "count_per_source": count,
        "seed": 456, "optimizer_steps": step, "best_step": best_step,
        "best_validation_loss": best, "checkpoint_sha256": sha(folder / "checkpoint.pt"),
        "random_init_sha256": sha(folder / "random_init.pt"),
        "evaluation_ids_per_source": EVAL_IDS, "valid_per_source": 40,
        "job_id": os.environ.get("PBS_JOBID"), "seconds": time.monotonic() - started,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    main()
