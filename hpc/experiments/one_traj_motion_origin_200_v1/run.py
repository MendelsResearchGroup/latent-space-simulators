#!/usr/bin/env python3
"""Matched one-trajectory AE exposure study; response is post-fit only."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import directional_side_indices_from_box
from lss.dynamics.autoencoder import NodeDeltaMessagePassingReference16AutoEncoder
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.simulation import (
    ae_target_tensor, batch_delta_graphs, fit_reference_edge_stats,
)
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent


ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
MANIFEST_PATH = BASE / "data_manifest.json"
REFERENCE_RECIPE_PATH = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/recipe.json"
OUT = ROOT / "notebooks/results/one_traj_motion_origin_200_v1"
SEEDS = tuple(PROTOCOL["model_seeds"])
ARMS = tuple(PROTOCOL["arms"])
SOURCES = tuple(PROTOCOL["sources"])
HORIZONS = tuple(PROTOCOL["post_fit_evaluation"]["ae_reconstruction_horizons"])


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_sha(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def manifest_checked() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text())
    require(manifest["status"] == "complete" and manifest["cached_prefix_frames"] == 500,
            "Expected complete 500-frame cached manifest")
    require(sha(MANIFEST_PATH) == "347c165087b2698131845318ddc37250a9f6689e5f707c2d7b34f2d8fc073f87",
            "Frozen 500-frame data manifest changed")
    for source in SOURCES:
        entry = manifest["datasets"][source]
        require(sha(Path(entry["cache_path"])) == entry["cache_sha256"], f"Cache changed: {source}")
    return manifest


def source_spec(manifest: dict, ids: list[int], split: str, names: tuple[str, ...] = SOURCES) -> dict:
    components = [{
        "name": name, "label": name,
        "path": manifest["datasets"][name]["cache_path"],
        "train_count": len(ids) if split == "train" else 0,
        "val_count": len(ids) if split == "val" else 0,
        "split_indices": {"train": ids if split == "train" else [],
                          "val": ids if split == "val" else [], "test": []},
    } for name in names]
    return {"name": "one_traj_motion_origin_200_v1", "label": "one_traj_motion_origin_200_v1",
            "path": components[0]["path"], "dataset_name": "one_traj_motion_origin_200_v1",
            "source_name": "one_traj_motion_origin_200_v1", "dataset_mixture": components,
            "coordinate_normalization": "position_normalization"}


def load_split(manifest: dict, ids: list[int], split: str, names: tuple[str, ...] = SOURCES):
    old = json.loads(REFERENCE_RECIPE_PATH.read_text())
    params = {**old["config"], **old["source"]}
    source = source_spec(manifest, ids, split, names)
    train, val, _, _ = resolve_train_val_test(source, params, split_seed=123)
    simulations = train if split == "train" else val
    for name in names:
        actual = [int(sim[0].source_sim_id) for sim in simulations if str(sim[0].source_name) == name]
        require(actual == ids, f"Unexpected {split} IDs for {name}: {actual}")
    return simulations


def arm_frames(arm: str) -> tuple[int, ...]:
    require(arm in ARMS, f"Unknown arm {arm}")
    return tuple(range(500)) if arm == "full" else tuple(PROTOCOL["arms"][arm])


def make_model(normalizers: dict[str, torch.Tensor]):
    model = NodeDeltaMessagePassingReference16AutoEncoder(
        pos_dim=2, node_feature_dim=2, edge_dim=4, hidden_size=96,
        latent_dim=2, latent_tokens=32, reconstruction_dim=2,
        message_passing_steps=2)
    model.set_edge_normalization(
        normalizers["edge_mean"], normalizers["edge_std"],
        normalizers["ref_edge_mean"], normalizers["ref_edge_std"])
    return model


def packed(simulations, rows):
    return batch_delta_graphs(simulations, rows, pos_dim=2, device="cpu",
                              node_feature_mode="normalized_delta", edge_mode="compact_stored")


def objective(model, norm, simulations, rows):
    data = packed(simulations, rows)
    prediction, _ = model(
        (data["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"],
        data["ref_pos"],
        (data["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
        (data["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
        data["edge_index"], data["batch"])
    target = (ae_target_tensor(data, "normalized_delta") - norm["target_mean"]) / norm["target_std"]
    error = (prediction - target).square().mean(-1)
    return torch.stack([error[data["batch"] == j].mean() for j in range(len(rows))]).mean()


def encoder_parameters(model):
    return [p for name, p in model.named_parameters() if "decoder" not in name]


def gradient_norm(model, norm, train, rows) -> float:
    model.zero_grad(set_to_none=True)
    objective(model, norm, train, rows).backward()
    square = sum(float(p.grad.detach().square().sum()) for p in encoder_parameters(model) if p.grad is not None)
    model.zero_grad(set_to_none=True)
    return math.sqrt(square)


def parameter_drift(model, initial: dict[str, torch.Tensor]) -> dict:
    out = {}
    for label, names in (("all", [n for n, _ in model.named_parameters()]),
                         ("encoder", [n for n, _ in model.named_parameters() if "decoder" not in n])):
        delta = sum(float((p.detach() - initial[name]).square().sum()) for name, p in model.named_parameters() if name in names)
        base = sum(float(initial[name].square().sum()) for name in names)
        out[label] = {"l2": math.sqrt(delta), "relative_l2": math.sqrt(delta / base)}
    return out


def prepared_checked() -> tuple[dict, dict]:
    receipt_path = OUT / "preparation.json"
    receipt = json.loads(receipt_path.read_text())
    require(receipt["protocol_sha256"] == sha(PROTOCOL_PATH), "Protocol changed since preparation")
    require(receipt["runner_sha256"] == sha(Path(__file__)), "Runner changed since preparation")
    require(receipt["status"] == "completed", "Preparation did not complete")
    require(receipt["data_manifest_sha256"] == sha(MANIFEST_PATH), "Dataset manifest changed")
    require(receipt["reference_recipe_sha256"] == sha(REFERENCE_RECIPE_PATH), "Source recipe changed")
    require(receipt["prepared_sha256"] == sha(OUT / "prepared.pt"), "Prepared data changed")
    prepared = torch.load(OUT / "prepared.pt", map_location="cpu", weights_only=False)
    for seed in SEEDS:
        require(state_sha(prepared["initial_states"][seed]) == receipt["initial_state_sha256"][str(seed)],
                f"Initial state changed for seed{seed}")
    return prepared, receipt


def common_normalizers(train) -> dict[str, torch.Tensor]:
    frame0_rows = [(i, 0) for i in range(len(train))]
    sample = packed(train, frame0_rows)
    require(sample["node_feature"].shape[1] == 2 and sample["edge_attr"].shape[1] == 4
            and sample["ref_edge_attr"].shape[1] == 4, "Unexpected feature shape")
    require(torch.count_nonzero(sample["node_feature"]).item() == 0
            and torch.count_nonzero(sample["edge_attr"]).item() == 0
            and torch.count_nonzero(ae_target_tensor(sample, "normalized_delta")).item() == 0,
            "Frame-zero dynamic channel/target is not exactly zero")
    ref_mean, ref_std = fit_reference_edge_stats(
        train, frame0_rows, pos_dim=2, batch_graphs=32, device="cpu", edge_mode="compact_stored")
    return {
        "target_mean": torch.zeros((1, 2)), "target_std": torch.full((1, 2), 0.01),
        "node_feature_mean": torch.zeros((1, 2)), "node_feature_std": torch.full((1, 2), 0.01),
        "edge_mean": torch.zeros((1, 4)), "edge_std": torch.ones((1, 4)),
        "ref_edge_mean": ref_mean, "ref_edge_std": ref_std,
    }


def check() -> None:
    """Bounded, read-only compatibility check of the actual cached graph path."""
    manifest = manifest_checked()
    train = load_split(manifest, [0], "train")
    norm = common_normalizers(train)
    sample = packed(train, [(0, 0), (1, 1)])
    require(sample["node_feature"].shape[1] == 2 and sample["edge_attr"].shape[1] == 4,
            "Unexpected dynamic feature dimensions")
    require(all(torch.isfinite(value).all() for value in norm.values()), "Nonfinite common normalizer")
    evaluator, evaluator_sources = load_evaluator()
    reference, _ = evaluator.pref(train[0][0])
    physical_initial = evaluator.physical(train[0][0], train[0][0])
    physical_next = evaluator.physical(train[0][1], train[0][0])
    require(torch.isfinite(reference.x).all() and torch.isfinite(physical_initial.x).all()
            and torch.isfinite(physical_next.x).all() and reference.x.shape == physical_initial.x.shape,
            "Frozen physical inversion failed on training graph")
    hashes = {}
    for seed in SEEDS:
        seed_everything(seed)
        first = make_model(norm)
        first_hash = state_sha(first.state_dict())
        random.shuffle([0, 1, 2])
        seed_everything(seed)
        second = make_model(norm)
        require(first_hash == state_sha(second.state_dict()), f"Seed reset parity failed: {seed}")
        rows = [(0, 0), (1, 1)]
        loss = objective(second, norm, train, rows)
        require(torch.isfinite(loss).item(), f"Nonfinite actual forward loss: {seed}")
        gradient = gradient_norm(second, norm, train, rows)
        require(math.isfinite(gradient), f"Nonfinite actual encoder gradient: {seed}")
        hashes[str(seed)] = first_hash
    print(json.dumps({"status": "passed", "source_manifest_sha256": sha(MANIFEST_PATH),
        "model_initial_sha256": hashes, "static_ref_edge_shape": list(norm["ref_edge_mean"].shape),
        "frame0_dynamic_zero": True, "actual_forward_and_gradient_finite": True,
        "frozen_evaluator_sources": evaluator_sources,
        "train_graph_physical_inversion_finite": True}, indent=2), flush=True)


def prepare() -> None:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "prepared.pt").exists(), "Preparation artifact already exists")
    manifest = manifest_checked()
    train = load_split(manifest, [0], "train")
    norm = common_normalizers(train)
    initial = {}
    initial_hash = {}
    for seed in SEEDS:
        seed_everything(seed)
        model = make_model(norm)
        initial[seed] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        initial_hash[str(seed)] = state_sha(initial[seed])
    require(len(set(initial_hash.values())) == len(SEEDS), "Distinct seeds gave identical initial states")
    torch.save({"normalizers": norm, "initial_states": initial}, OUT / "prepared.pt")
    save_json(OUT / "preparation.json", {
        "status": "completed", "protocol_sha256": sha(PROTOCOL_PATH),
        "runner_sha256": sha(Path(__file__)), "data_manifest_sha256": sha(MANIFEST_PATH),
        "reference_recipe_sha256": sha(REFERENCE_RECIPE_PATH),
        "source_cache_sha256": {source: manifest["datasets"][source]["cache_sha256"] for source in SOURCES},
        "prepared_sha256": sha(OUT / "prepared.pt"), "initial_state_sha256": initial_hash,
        "normalizers": {key: value.tolist() for key, value in norm.items()},
        "train_ids_per_source": [0], "validation_ids_per_source": [20, 39],
        "response_used": False, "job_id": os.environ.get("PBS_JOBID"),
        "seconds": time.monotonic() - started,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def train(arm: str, seed: int) -> None:
    started = time.monotonic()
    require(arm in ARMS and seed in SEEDS, "Unexpected arm or seed")
    prepared, prep_receipt = prepared_checked()
    manifest = manifest_checked()
    train_sims = load_split(manifest, [0], "train")
    validation = load_split(manifest, list(range(20, 40)), "val")
    norm = prepared["normalizers"]
    seed_everything(seed)
    model = make_model(norm)
    initial = prepared["initial_states"][seed]
    require(state_sha(model.state_dict()) == prep_receipt["initial_state_sha256"][str(seed)],
            "Paired seed did not reproduce preparation initial model")
    model.load_state_dict(initial, strict=True)
    frames = arm_frames(arm)
    source_index = {source: [i for i, sim in enumerate(train_sims) if str(sim[0].source_name) == source][0]
                    for source in SOURCES}
    validation_rows = {source: [(i, frame) for i, sim in enumerate(validation)
                                if str(sim[0].source_name) == source for frame in frames]
                       for source in SOURCES}
    require(all(len(rows) == 20 * len(frames) for rows in validation_rows.values()), "Validation exposure mismatch")
    rng = random.Random(seed + 91823)
    # A representative source-balanced batch, fixed before any training, measures encoder gradients.
    probe = [(source_index[source], frames[i % len(frames)]) for source in SOURCES for i in range(16)]
    initial_grad = gradient_norm(model, norm, train_sims, probe)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    folder = OUT / "fits" / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)

    @torch.no_grad()
    def validate() -> tuple[float, dict[str, float]]:
        model.eval()
        scores = {}
        for source in SOURCES:
            rows = validation_rows[source]
            weighted = 0.0
            for start in range(0, len(rows), 32):
                chunk = rows[start:start + 32]
                weighted += float(objective(model, norm, validation, chunk)) * len(chunk)
            scores[source] = weighted / len(rows)
        return float(np.mean(list(scores.values()))), scores

    best, per_source = validate()
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    bad = 0
    history = [{"step": 0, "validation_equal_source_mse": best,
                **{f"validation_{s}_mse": per_source[s] for s in SOURCES}}]
    frame_counts = {source: np.zeros(500, dtype=np.int64) for source in SOURCES}
    recent_loss = 0.0
    step = 0
    while step < 6400 and bad < 20:
        rows = []
        for source in SOURCES:
            index = source_index[source]
            for _ in range(16):
                frame = frames[rng.randrange(len(frames))]
                rows.append((index, frame))
                frame_counts[source][frame] += 1
        rng.shuffle(rows)
        model.train()
        loss = objective(model, norm, train_sims, rows)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        recent_loss += float(loss.detach())
        if step % 32 == 0:
            score, per_source = validate()
            history.append({"step": step, "train_mse_recent32": recent_loss / 32,
                            "validation_equal_source_mse": score,
                            **{f"validation_{s}_mse": per_source[s] for s in SOURCES}})
            recent_loss = 0.0
            if score < best - 1e-10:
                best, best_state, best_step, bad = score, copy.deepcopy(model.state_dict()), step, 0
            else:
                bad += 1
            print(f"{arm} seed{seed} step{step} validation={score:.9g} best={best:.9g} bad={bad}", flush=True)
    model.load_state_dict(best_state, strict=True)
    final_grad = gradient_norm(model, norm, train_sims, probe)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"ae_state_dict": best_state, "normalizers": norm,
                "arm": arm, "seed": seed, "selected_step": best_step,
                "selected_validation_equal_source_mse": best,
                "initial_state_sha256": prep_receipt["initial_state_sha256"][str(seed)]}, checkpoint)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    pd.DataFrame([{"source": source, "frame": int(frame), "sampled_graphs": int(count)}
                  for source in SOURCES for frame, count in enumerate(frame_counts[source]) if count]
                 ).to_csv(folder / "exposure.csv", index=False)
    save_json(folder / "completed.json", {
        "status": "completed", "arm": arm, "seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "actual_updates": step, "validation_checks": len(history), "selected_step": best_step,
        "selected_validation_equal_source_mse": best,
        "stopping_reason": "patience20" if bad >= 20 else "max6400",
        "training_frames": [int(frames[0]), int(frames[-1])], "training_frame_count": len(frames),
        "validation_ids_per_source": [20, 39], "validation_frame_count_per_source": 20 * len(frames),
        "train_graph_samples_per_source": {source: int(frame_counts[source].sum()) for source in SOURCES},
        "initial_state_sha256": prep_receipt["initial_state_sha256"][str(seed)],
        "selected_state_sha256": state_sha(best_state), "checkpoint_sha256": sha(checkpoint),
        "history_sha256": sha(folder / "history.csv"), "exposure_sha256": sha(folder / "exposure.csv"),
        "initial_encoder_gradient_norm": initial_grad, "selected_encoder_gradient_norm": final_grad,
        "selected_parameter_drift": parameter_drift(model, initial),
        "preparation_sha256": sha(OUT / "prepared.pt"), "protocol_sha256": sha(PROTOCOL_PATH),
        "response_used": False, "seconds": time.monotonic() - started,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def all_fit_receipts() -> dict[tuple[str, int], dict]:
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = OUT / "fits" / f"{arm}_s{seed}"
            receipt = json.loads((folder / "completed.json").read_text())
            require(receipt["status"] == "completed" and receipt["arm"] == arm and receipt["seed"] == seed,
                    f"Fit completion mismatch: {arm} seed{seed}")
            require(sha(folder / "checkpoint.pt") == receipt["checkpoint_sha256"], f"Checkpoint hash mismatch: {arm} seed{seed}")
            require(receipt["protocol_sha256"] == sha(PROTOCOL_PATH), "Protocol changed since fit")
            require(receipt["preparation_sha256"] == sha(OUT / "prepared.pt"), "Fit used different preparation")
            require(receipt["initial_state_sha256"] == json.loads((OUT / "preparation.json").read_text())["initial_state_sha256"][str(seed)],
                    "Fit initial state identity mismatch")
            results[arm, seed] = receipt
    require(len(results) == 9, "Require nine frozen fit checkpoints")
    return results


def load_evaluator():
    directory = Path(os.environ["LSS_LEGACY_CODE_ROOT"]).resolve()
    path = directory / "evaluate.py"
    require(path.exists(), f"Missing frozen evaluator: {path}")
    legacy = directory.parents[1] / "all4_coverage_1000/code_v5/evaluate.py"
    require(legacy.exists(), f"Missing transitive frozen evaluator: {legacy}")
    expected = PROTOCOL["frozen_evaluator_sha256"]
    require(sha(path) == expected["code_v6"] and sha(legacy) == expected["code_v5"],
            "Frozen evaluator source hash mismatch")
    spec = importlib.util.spec_from_file_location("one_traj_frozen_eval", path)
    module = importlib.util.module_from_spec(spec)
    require(spec.loader is not None, "Cannot load frozen evaluator")
    spec.loader.exec_module(module)
    return module, {"code_v6": {"path": str(path), "sha256": sha(path)},
                    "code_v5": {"path": str(legacy), "sha256": sha(legacy)}}


def finite_scores(truth, prediction) -> dict:
    y = np.asarray(truth, dtype=float)
    p = np.asarray(prediction, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    n = int(valid.sum())
    total = len(y)
    if n < 2:
        return {"valid": n, "total": total, "r2": None, "mae": None}
    yt, pt = y[valid], p[valid]
    denominator = float(np.square(yt - yt.mean()).sum())
    return {"valid": n, "total": total,
            "r2": float(1 - np.square(pt - yt).sum() / denominator) if denominator > 0 else None,
            "mae": float(np.abs(pt - yt).mean())}


def correlation_rows(frame: pd.DataFrame, arm: str, seed: int, source: str) -> dict:
    require(len(frame) == 80 and frame.final_endpoint_p_ratio.notna().all(), "Initial label coverage failure")
    row = {"arm": arm, "seed": seed, "source": source, "valid": 80, "total": 80}
    for coordinate in ("z0", "z1"):
        valid = np.isfinite(frame[coordinate].to_numpy(float)) & np.isfinite(frame.final_endpoint_p_ratio.to_numpy(float))
        pair = frame.loc[valid]
        row[f"{coordinate}_valid"] = int(valid.sum())
        row[f"{coordinate}_constant"] = bool(pair[coordinate].nunique() <= 1)
        for method in ("pearson", "spearman"):
            value = float(pair[coordinate].corr(pair.final_endpoint_p_ratio, method=method)) if len(pair) >= 2 and not row[f"{coordinate}_constant"] else math.nan
            row[f"{coordinate}_{method}"] = value if math.isfinite(value) else None
            row[f"{coordinate}_{method}_defined"] = math.isfinite(value)
            row[f"{coordinate}_abs_{method}"] = abs(value) if math.isfinite(value) else None
    for method in ("pearson", "spearman"):
        values = [row[f"{z}_abs_{method}"] for z in ("z0", "z1") if row[f"{z}_abs_{method}"] is not None]
        row[f"raw_max_abs_{method}"] = max(values) if values else None
        row[f"raw_max_abs_{method}_defined_axes"] = len(values)
    return row


def metric_seed_summary(rows: list[dict], metrics: tuple[str, ...], extra_keys: tuple[str, ...] = ()) -> list[dict]:
    result = []
    for source in SOURCES:
        for arm in (*ARMS, "random_init"):
            extras = [{"horizon": horizon} for horizon in HORIZONS] if extra_keys == ("horizon",) else [{}]
            for extra in extras:
                group = [row for row in rows if row["source"] == source and row["arm"] == arm
                         and all(row[key] == value for key, value in extra.items())]
                require(len(group) == len(SEEDS), "Missing seed-level metric rows")
                for metric in metrics:
                    defined = [float(row[metric]) for row in group if row[metric] is not None and math.isfinite(float(row[metric]))]
                    result.append({"source": source, "arm": arm, **extra, "metric": metric,
                                   "by_seed": [{"seed": row["seed"], "value": row[metric],
                                                "valid": row.get("valid"), "total": row.get("total")}
                                               for row in group], "defined_seed_count": len(defined),
                                   "planned_seed_count": len(SEEDS),
                                   "mean": float(np.mean(defined)) if defined else None,
                                   "sample_sd": float(np.std(defined, ddof=1)) if len(defined) >= 2 else None})
    return result


def evaluate() -> None:
    started = time.monotonic()
    prepared, prep_receipt = prepared_checked()
    fits = all_fit_receipts()  # Hard gate: response labels are not opened until all nine checkpoints freeze.
    manifest = manifest_checked()
    evaluator, evaluator_sources = load_evaluator()
    output = OUT / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    initial_rows = []
    reconstruction_rows = []
    correlation_summary = []
    readout_summary = []
    reconstruction_summary = []
    for source in SOURCES:
        sims = load_split(manifest, list(range(40, 120)), "val", (source,))
        physical_labels = {}
        physical_sides = {}
        physical_ref = {}
        for sim in sims:
            network = int(sim[0].source_sim_id)
            reference, _ = evaluator.pref(sim[0])
            sides = directional_side_indices_from_box(reference, quantile=0.10)
            truth = evaluator.physical(sim[499], sim[0])
            physical_labels[network] = float(evaluator.pratio(reference, truth, sides))
            physical_sides[network] = sides
            physical_ref[network] = reference
        require(all(math.isfinite(x) for x in physical_labels.values()), f"Invalid physical endpoint label for {source}")
        for seed in SEEDS:
            for arm in (*ARMS, "random_init"):
                model = make_model(prepared["normalizers"])
                if arm == "random_init":
                    model.load_state_dict(prepared["initial_states"][seed], strict=True)
                    checkpoint_hash = prep_receipt["initial_state_sha256"][str(seed)]
                else:
                    folder = OUT / "fits" / f"{arm}_s{seed}"
                    bundle = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
                    require(bundle["arm"] == arm and bundle["seed"] == seed, "Checkpoint identity mismatch")
                    require(bundle["initial_state_sha256"] == prep_receipt["initial_state_sha256"][str(seed)], "Initial-state mismatch")
                    require(state_sha(bundle["ae_state_dict"]) == fits[arm, seed]["selected_state_sha256"], "Checkpoint model state mismatch")
                    model.load_state_dict(bundle["ae_state_dict"], strict=True)
                    checkpoint_hash = fits[arm, seed]["checkpoint_sha256"]
                model.eval()
                norm = prepared["normalizers"]
                with torch.no_grad():
                    for sim in sims:
                        network = int(sim[0].source_sim_id)
                        z = encode_frame_latent(model, sim, 0, pos_dim=2,
                            node_feature_mode="normalized_delta", normalizers=norm, device="cpu").reshape(-1)
                        initial_rows.append({"source": source, "network_id": network, "seed": seed,
                            "arm": arm, "z0": float(z[0]), "z1": float(z[1]),
                            "final_endpoint_p_ratio": physical_labels[network],
                            "model_hash": checkpoint_hash})
                        for horizon in HORIZONS:
                            z_h = encode_frame_latent(model, sim, horizon, pos_dim=2,
                                node_feature_mode="normalized_delta", normalizers=norm, device="cpu")
                            reconstructed = decode_latent_to_graph(model, sim, z_h, horizon,
                                pos_dim=2, ae_target_mode="normalized_delta", normalizers=norm, device="cpu")
                            true_position = evaluator.physical(sim[horizon], sim[0])
                            pred_position = evaluator.physical(reconstructed, sim[0])
                            reference = physical_ref[network]
                            sides = physical_sides[network]
                            reconstruction_rows.append({"source": source, "network_id": network,
                                "seed": seed, "arm": arm, "horizon": horizon,
                                "true_p_ratio": float(evaluator.pratio(reference, true_position, sides)),
                                "pred_p_ratio": float(evaluator.pratio(reference, pred_position, sides)),
                                "model_hash": checkpoint_hash,
                                "outside_training_frame_exposure": arm == "frame0_only" and horizon > 0
                                    or arm == "short" and horizon > 1})
                current = pd.DataFrame([row for row in initial_rows if row["source"] == source and row["seed"] == seed and row["arm"] == arm])
                correlation_summary.append(correlation_rows(current, arm, seed, source))
                calibration = current.loc[current.network_id.between(40, 59)].sort_values("network_id")
                evaluation = current.loc[current.network_id.between(80, 119)].sort_values("network_id")
                require(len(calibration) == 20 and len(evaluation) == 40, "Readout split count mismatch")
                xfit = np.column_stack([calibration.z0, calibration.z1, np.ones(20)])
                rank = int(np.linalg.matrix_rank(xfit))
                condition = float(np.linalg.cond(xfit))
                beta = np.linalg.lstsq(xfit, calibration.final_endpoint_p_ratio.to_numpy(float), rcond=None)[0]
                xeval = np.column_stack([evaluation.z0, evaluation.z1, np.ones(40)])
                score = finite_scores(evaluation.final_endpoint_p_ratio.to_numpy(float), xeval @ beta)
                readout_summary.append({"source": source, "seed": seed, "arm": arm,
                    "calibration_ids": [40, 59], "evaluation_ids": [80, 119],
                    "coefficient_z0_z1_intercept": beta.tolist(), "calibration_design_rank": rank,
                    "calibration_design_columns": 3,
                    "calibration_design_condition": condition if math.isfinite(condition) else None,
                    "response_calibrated": True, **score})
                rows = pd.DataFrame([row for row in reconstruction_rows if row["source"] == source and row["seed"] == seed and row["arm"] == arm])
                for horizon in HORIZONS:
                    group = rows.loc[rows.horizon.eq(horizon)]
                    require(len(group) == 80, "Reconstruction cohort count mismatch")
                    reconstruction_summary.append({"source": source, "seed": seed, "arm": arm,
                        "horizon": horizon, "estimator": "physical_endpoint_fixed_frame0_sides_quantile_0.10",
                        **finite_scores(group.true_p_ratio, group.pred_p_ratio)})
    pd.DataFrame(initial_rows).to_csv(output / "initial_rows.csv", index=False)
    pd.DataFrame(reconstruction_rows).to_csv(output / "reconstruction_rows.csv", index=False)
    seed_summary = metric_seed_summary(correlation_summary, ("raw_max_abs_pearson", "raw_max_abs_spearman"))
    readout_seed_summary = metric_seed_summary(readout_summary, ("r2", "mae"))
    reconstruction_seed_summary = metric_seed_summary(reconstruction_summary, ("r2", "mae"), ("horizon",))
    paired = []
    for source in SOURCES:
        for left, right in (("full", "frame0_only"), ("full", "short"), ("short", "frame0_only")):
            by_seed = []
            for seed in SEEDS:
                a = next(row for row in readout_summary if row["source"] == source and row["arm"] == left and row["seed"] == seed)
                b = next(row for row in readout_summary if row["source"] == source and row["arm"] == right and row["seed"] == seed)
                delta = a["r2"] - b["r2"] if a["r2"] is not None and b["r2"] is not None else None
                by_seed.append({"seed": seed, "left_r2": a["r2"], "right_r2": b["r2"],
                                "difference_r2": delta, "left_valid": a["valid"], "right_valid": b["valid"],
                                "total": 40})
            defined = [row["difference_r2"] for row in by_seed if row["difference_r2"] is not None]
            paired.append({"source": source, "contrast": f"{left}-{right}", "by_seed": by_seed,
                           "defined_seed_count": len(defined), "planned_seed_count": len(SEEDS),
                           "mean": float(np.mean(defined)) if defined else None,
                           "sample_sd": float(np.std(defined, ddof=1)) if len(defined) >= 2 else None})
    save_json(output / "summary.json", {
        "question": PROTOCOL["question"], "cohort": "development IDs40..119/source",
        "response_calibrated_readout": "Affine two-axis p fit IDs40..59/source, evaluated unchanged IDs80..119/source",
        "raw_correlation_by_seed": correlation_summary, "raw_correlation_seed_summary": seed_summary,
        "response_calibrated_readout_by_seed": readout_summary,
        "response_calibrated_readout_seed_summary": readout_seed_summary,
        "primary_paired_readout_r2_contrasts": paired,
        "ae_reconstruction_by_seed_horizon": reconstruction_summary,
        "ae_reconstruction_seed_summary": reconstruction_seed_summary,
        "random_initialization": "same per-seed pre-training model and frame0-only static normalizers",
        "final_test_used": False})
    save_json(output / "completed.json", {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "nine_checkpoint_sha256": {f"{arm}_s{seed}": fits[arm, seed]["checkpoint_sha256"]
                                   for arm in ARMS for seed in SEEDS},
        "frozen_evaluator_sources": evaluator_sources,
        "source_cache_sha256": prep_receipt["source_cache_sha256"],
        "initial_rows": len(initial_rows), "reconstruction_rows": len(reconstruction_rows),
        "output_sha256": {name: sha(output / name) for name in
                          ("initial_rows.csv", "reconstruction_rows.csv", "summary.json")},
        "seconds": time.monotonic() - started,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def collect() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            folder = OUT / "fits" / f"{arm}_s{seed}"
            path = folder / "completed.json"
            if not path.exists():
                rows.append({"arm": arm, "seed": seed, "status": "missing", "checkpoint_valid": False})
                continue
            receipt = json.loads(path.read_text())
            valid = (folder / "checkpoint.pt").exists() and sha(folder / "checkpoint.pt") == receipt.get("checkpoint_sha256")
            rows.append({"arm": arm, "seed": seed, "status": receipt.get("status", "unknown"),
                         "checkpoint_valid": valid, "selected_step": receipt.get("selected_step"),
                         "job_id": receipt.get("job_id")})
    eval_path = OUT / "evaluation/completed.json"
    evaluation = json.loads(eval_path.read_text()) if eval_path.exists() else {"status": "missing"}
    all_complete = all(r["status"] == "completed" and r["checkpoint_valid"] for r in rows)
    save_json(OUT / "collection.json", {
        "status": "completed" if all_complete and evaluation["status"] == "completed" else "incomplete",
        "planned_fits": 9, "completed_valid_fits": sum(r["status"] == "completed" and r["checkpoint_valid"] for r in rows),
        "fits": rows, "evaluation_status": evaluation["status"],
        "evaluation_completed_sha256": sha(eval_path) if eval_path.exists() else None,
        "protocol_sha256": sha(PROTOCOL_PATH), "job_id": os.environ.get("PBS_JOBID")})


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("prepare")
    fit = commands.add_parser("train")
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--seed", choices=SEEDS, type=int, required=True)
    commands.add_parser("evaluate")
    commands.add_parser("collect")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    if args.command == "check":
        check()
    elif args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(args.arm, args.seed)
    elif args.command == "evaluate":
        evaluate()
    else:
        collect()


if __name__ == "__main__":
    main()
