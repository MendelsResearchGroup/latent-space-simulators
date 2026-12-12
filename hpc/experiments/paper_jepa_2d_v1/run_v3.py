"""Paired 2D temporal JEPA and reconstruction-gradient control on PC max2K data."""
from __future__ import annotations

import argparse
import copy
import importlib
import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
METAFORGE = ROOT.parent / "lss-dependencies/MetaForge/src"
if not (METAFORGE / "legacy_graph_utils.py").is_file():
    raise FileNotFoundError(METAFORGE / "legacy_graph_utils.py")
if hashlib.sha256((METAFORGE / "legacy_graph_utils.py").read_bytes()).hexdigest() != "8b7a79fc790ae2c0650aeb7e2c1dc47bcc302fb53c4aaac3b11b83e8d680d07a":
    raise ValueError("Pinned physical boundary helper changed")
sys.path[:0] = [str(METAFORGE), str(ROOT), str(ROOT / "src")]
from hpc.experiments.paper_latent_h8_v1 import run as H
from lss import data
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from lss.dynamics.simulation import batch_delta_graphs

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/paper_jepa_2d_v1"
SOURCES = tuple(P["sources"])
STARTS = tuple(range(2, 492))
OFFSETS = tuple(P["future_offsets"])
HORIZONS = (50, 100, 150, 200)
DEVICE = torch.device("cuda")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def save(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    torch.save(value, temporary)
    temporary.replace(path)


def source_dir(source: str) -> Path:
    names = {"node_mixed": "mini_node_optimized_200_500",
             "stiffness_mixed": "mini_stiff_optimized_200_1500"}
    return Path(P["dataset"]) / names[source] / "trajectories"


def load_raw(first: int, last: int):
    """Load one existing trajectory file per network; never materialize a second raw copy."""
    simulations, hashes = [], {}
    for source in SOURCES:
        hashes[source] = {}
        for ident in range(first, last + 1):
            path = source_dir(source) / f"network_{ident:05d}.pt"
            digest = sha(path)
            sim = torch.load(path, map_location="cpu", weights_only=False)[:500]
            if len(sim) != 500 or any(int(frame.time) != 200 * t for t, frame in enumerate(sim)):
                raise ValueError(f"Wrong trajectory cadence: {source}/{ident}")
            data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
            data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
            data.tag_simulation_source(sim, source)
            for frame in sim:
                frame.source_sim_id = ident
            hashes[source][str(ident)] = {"path": str(path), "sha256": digest}
            simulations.append(sim)
    return simulations, hashes


def warm_model():
    path = ROOT / P["warm_ae"]
    if sha(path) != P["warm_ae_sha256"]:
        raise ValueError("Warm AE hash changed")
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if (bundle["latent_dim"], bundle["target"], bundle["training_last_frame"], bundle["seed"]) != (2, "raw", 499, 123):
        raise ValueError("Warm AE recipe changed")
    norm = bundle["normalizers"]
    ae = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2,
        config=CanonicalDynamicsConfig(latent_dim=2))
    ae.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                              norm["ref_edge_mean"], norm["ref_edge_std"])
    ae.load_state_dict(bundle["model_state_dict"], strict=True)
    for module in (ae.ref_edge_in, ae.ref_node_in):
        module.requires_grad_(False)
    return ae.to(DEVICE), {key: value.to(DEVICE) for key, value in norm.items()}


def frozen_stats():
    path = ROOT / P["warm_train_statistics"]
    if sha(path) != P["warm_train_statistics_sha256"]:
        raise ValueError("Frozen train latent statistics changed")
    values = torch.load(path, map_location="cpu", weights_only=False)
    keys = ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std")
    if any(key not in values for key in keys):
        raise ValueError("Frozen latent statistics incomplete")
    return {key: values[key].to(DEVICE) for key in keys}


def static_h0(ae, norm, simulations):
    """Reference graph path is frozen in both arms and both EMA/online encoders."""
    from lss.dynamics.simulation import reference_positions_for_model, compact_reference_edge_features
    result = []
    ae.eval()
    with torch.no_grad():
        for sim in simulations:
            ref = sim[0]
            ref_pos = reference_positions_for_model(ref, pos_dim=2, device=DEVICE)
            attr = compact_reference_edge_features(ref, pos_dim=2, device=DEVICE)
            h0 = ae.encode_reference_graph(ref_pos,
                (attr - norm["ref_edge_mean"]) / norm["ref_edge_std"],
                ref.edge_index.long().to(DEVICE))
            result.append(h0.detach())
    return result


def pack(simulations, rows):
    packed = batch_delta_graphs(simulations, rows, pos_dim=2, device="cpu",
        node_feature_mode="normalized_delta", edge_mode="compact_stored")
    return {key: value.to(DEVICE, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in packed.items()}


def encode(ae, norm, simulations, h0_all, rows):
    packed = pack(simulations, rows)
    h0 = torch.cat([h0_all[i] for i, _ in rows], dim=0)
    z = ae.encode_latent(
        (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"],
        h0, (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
        packed["edge_index"], packed["batch"])
    if z.shape != (len(rows), 2):
        raise ValueError("Online latent shape changed")
    return z, h0, packed["batch"]


def contexts(model, h0_all, indices, stats):
    h0 = [h0_all[i] for i in indices]
    context = torch.stack([v.mean(0) for v in h0])
    padded = pad_sequence(h0, batch_first=True)
    lengths = torch.tensor([len(v) for v in h0], device=DEVICE)
    mask = torch.arange(padded.shape[1], device=DEVICE)[None] >= lengths[:, None]
    standardized = (context - stats["context_mean"]) / stats["context_std"]
    return standardized, model.encode_tokens(padded, mask), mask


def loss_pair(ae, ema, model, norm, stats, simulations, h0_all, targets,
              examples, arm: str):
    if any(t not in STARTS for _, t in examples):
        raise ValueError("Invalid training start")
    index = [i for i, _ in examples]
    history = []
    for delta in (-2, -1, 0):
        z, h0, batch = encode(ae, norm, simulations, h0_all,
                              [(i, t + delta) for i, t in examples])
        history.append(z)
    current = torch.cat([targets[i][t] for i, t in examples]).to(DEVICE)
    truth = (current - norm["target_mean"]) / norm["target_std"]
    prediction = ae.decode(history[-1], h0, batch)
    recon = torch.stack([(prediction[batch == j] - truth[batch == j]).square().mean()
                         for j in range(len(examples))]).mean()
    window = torch.stack(history, dim=1)
    if arm == "reconstruction_control":
        window = window.detach()
    elif arm != "temporal_jepa":
        raise ValueError(arm)
    standardized_context, encoded_tokens, mask = contexts(model, h0_all, index, stats)
    future = []
    for k in range(1, 9):
        following = window[:, -1] + (
            model((window - stats["z_mean"]) / stats["z_std"],
                  standardized_context, encoded_tokens=encoded_tokens,
                  padding_mask=mask) * stats["dz_std"] + stats["dz_mean"])
        if k in OFFSETS:
            future.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    latent_errors = []
    for offset, predicted in zip(OFFSETS, future):
        with torch.no_grad():
            target_z, _, _ = encode(ema, norm, simulations, h0_all,
                                     [(i, t + offset) for i, t in examples])
        latent_errors.append(((predicted - target_z) / stats["dz_std"]).square().mean())
    latent = torch.stack(latent_errors).mean()
    if not bool(torch.isfinite(recon)) or not bool(torch.isfinite(latent)):
        raise FloatingPointError("Nonfinite JEPA loss")
    return recon, latent


@torch.no_grad()
def update_ema(online, target, momentum=.99):
    for current, prior in zip(online.parameters(), target.parameters()):
        prior.lerp_(current, 1 - momentum)
    for name, value in online.named_buffers():
        dict(target.named_buffers())[name].copy_(value)


@torch.no_grad()
def validation(ae, ema, model, norm, stats, simulations, h0_all, folder, epoch):
    R = H.frozen_modules()
    M = R.M
    ae.eval(); model.eval()
    recon_paths, rollout_paths, z_samples, target_samples = [], [], [], []
    shuffle_errors, normal_errors = [], []
    state_diagnostics = {source: {"one_step": [], "h8": []} for source in SOURCES}
    for i, sim in enumerate(simulations):
        record = M.prepare_record(sim)
        record["positions"] = record["positions"][:201]
        record["h0"] = h0_all[i].cpu()
        truth = M.physical_truth(record)
        z_chunks = []
        for start in range(0, 201, 16):
            rows = [(i, t) for t in range(start, min(start + 16, 201))]
            z, _, _ = encode(ae, norm, simulations, h0_all, rows)
            z_chunks.append(z)
        z = torch.cat(z_chunks)
        z_samples.append(z.cpu())
        target_z, _, _ = encode(ema, norm, simulations, h0_all,
                                 [(i, t) for t in range(21)])
        target_samples.append(target_z.cpu())
        nodes = len(h0_all[i])
        def decode_many(latents):
            outputs = []
            for start in range(0, len(latents), 32):
                part = latents[start:start + 32]
                h0 = h0_all[i].repeat(len(part), 1)
                batch = torch.arange(len(part), device=DEVICE).repeat_interleave(nodes)
                displacement = ae.decode(part, h0, batch).reshape(len(part), nodes, 2)
                displacement = displacement * norm["target_std"] + norm["target_mean"]
                ref = record["positions"][0].to(DEVICE)
                scale = (ref.amax(0) - ref.amin(0)).clamp_min(1e-6)
                outputs.append((ref + displacement * scale).cpu())
            return torch.cat(outputs)
        reconstructed = decode_many(z)
        recon_paths.append((record, truth, M.physical_xy(record, reconstructed)))
        shuffled = decode_many(z[:21].roll(10, dims=0))
        normal_errors.append(float((reconstructed[:21] - record["positions"][:21]).square().mean()))
        shuffle_errors.append(float((shuffled - record["positions"][:21]).square().mean()))
        starts = [int(v) for v in np.linspace(2, 192, 16)]
        observed = torch.stack([z[t - 2:t + 1] for t in starts])
        state_context, state_tokens, state_mask = contexts(model, h0_all, [i] * len(starts), stats)
        one_errors, h8_errors = [], []
        for k in range(8):
            following = observed[:, -1] + (
                model((observed - stats["z_mean"]) / stats["z_std"],
                      state_context, encoded_tokens=state_tokens,
                      padding_mask=state_mask) * stats["dz_std"] + stats["dz_mean"])
            error = ((following - torch.stack([z[t + k + 1] for t in starts])) /
                     stats["dz_std"]).square().mean()
            if k == 0:
                one_errors.append(float(error))
            h8_errors.append(float(error))
            observed = torch.cat((observed[:, 1:], following[:, None]), dim=1)
        state_diagnostics[record["source"]]["one_step"].extend(one_errors)
        state_diagnostics[record["source"]]["h8"].append(float(np.mean(h8_errors)))
        window = z[:3][None]
        standardized_context, encoded_tokens, mask = contexts(model, h0_all, [i], stats)
        future = []
        for _ in range(3, 201):
            following = window[:, -1] + (
                model((window - stats["z_mean"]) / stats["z_std"],
                      standardized_context, encoded_tokens=encoded_tokens,
                      padding_mask=mask) * stats["dz_std"] + stats["dz_mean"])
            future.append(following[0])
            window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        predicted = torch.cat((record["positions"][:3], decode_many(torch.stack(future))), dim=0)
        physical = M.physical_xy(record, predicted)
        physical[:3] = truth[:3]
        rollout_paths.append((record, truth, physical))
    outcome = {"epoch": epoch, "modes": {}}
    for name, paths in (("ae_reconstruction", recon_paths), ("autonomous_rollout", rollout_paths)):
        rows, summary = R.score_physical_paths(paths, HORIZONS)
        rows_path = folder / f"validation_epoch_{epoch:03d}_{name}_per_network.csv"
        summary_path = folder / f"validation_epoch_{epoch:03d}_{name}_source_horizon.csv"
        rows.to_csv(rows_path, index=False)
        summary.to_csv(summary_path, index=False)
        h200 = summary[summary.horizon.eq(200)].set_index("source")
        complete = {source: sum(bool(np.isfinite(pred).all()) for record, _, pred in paths
                                if record["source"] == source) for source in SOURCES}
        outcome["modes"][name] = {
            "source_horizon_sha256": sha(summary_path), "per_network_sha256": sha(rows_path),
            "h200_r2": {s: float(h200.loc[s, "p_ratio_r2"]) if np.isfinite(h200.loc[s, "p_ratio_r2"]) else None for s in SOURCES},
            "h200_counts": {s: {k: int(h200.loc[s, k]) for k in ("valid", "total", "true_valid")}
                            for s in SOURCES},
            "complete_finite_position_paths": complete}
    roll = outcome["modes"]["autonomous_rollout"]
    eligible = all(roll["h200_counts"][s] == {"valid": 40, "total": 40, "true_valid": 40}
                   and roll["complete_finite_position_paths"][s] == 40
                   and roll["h200_r2"][s] is not None for s in SOURCES)
    outcome["eligible"] = eligible
    outcome["selection_mean_h200_r2"] = (sum(roll["h200_r2"].values()) / 2 if eligible else None)
    # Distribution diagnostics never participate in selection.
    all_z = torch.stack([v[:21] for v in z_samples]).float().numpy()
    if all_z is not None:
        flat = all_z.reshape(-1, 2)
        eigen = np.linalg.eigvalsh(np.cov(flat.T))
        target_flat = torch.stack(target_samples).float().numpy().reshape(-1, 2)
        target_eigen = np.linalg.eigvalsh(np.cov(target_flat.T))
        outcome["latent_diagnostics"] = {"diagnostic_frames": [0, 20],
            "online_global_variance": flat.var(0).tolist(),
            "online_effective_rank": float(eigen.sum() ** 2 / max((eigen ** 2).sum(), 1e-20)),
            "online_within_trajectory_motion_variance": all_z.var(1).mean(0).tolist(),
            "target_global_variance": target_flat.var(0).tolist(),
            "target_effective_rank": float(target_eigen.sum() ** 2 / max((target_eigen ** 2).sum(), 1e-20)),
            "target_within_trajectory_motion_variance": torch.stack(target_samples).float().numpy().var(1).mean(0).tolist(),
            "within_graph_shuffle_reconstruction_mse": float(np.mean(shuffle_errors)),
            "unshuffled_reconstruction_mse_same_frames": float(np.mean(normal_errors))}
    outcome["state_diagnostics"] = {source: {name: float(np.mean(values)) for name, values in by_name.items()}
                                     for source, by_name in state_diagnostics.items()}
    dump(folder / f"validation_epoch_{epoch:03d}.json", outcome)
    return outcome


@torch.no_grad()
def export_latent_probe(ae, norm, simulations, h0_all, path):
    """Freeze selected AE latent coordinates with measured physical boundary lengths."""
    from graph_utils import directional_side_indices_from_box
    R = H.frozen_modules()
    ae.eval()
    rows = []
    for i, sim in enumerate(simulations):
        record = R.M.prepare_record(sim)
        sides = directional_side_indices_from_box(record["physical_reference"], quantile=.1)
        physical = R.M.physical_xy(record, record["positions"][:21])
        Lx = physical[:, sides["right"], 0].mean(1) - physical[:, sides["left"], 0].mean(1)
        Ly = physical[:, sides["top"], 1].mean(1) - physical[:, sides["bottom"], 1].mean(1)
        parts = []
        for start in range(0, 21, 16):
            z, _, _ = encode(ae, norm, simulations, h0_all,
                              [(i, t) for t in range(start, min(start + 16, 21))])
            parts.append(z.cpu())
        latent = torch.cat(parts).numpy()
        for t in range(21):
            rows.append({"source": record["source"], "trajectory_id": record["trajectory_id"],
                         "frame": t, "z0": float(latent[t, 0]), "z1": float(latent[t, 1]),
                         "Lx": float(Lx[t]), "Ly": float(Ly[t])})
    frame = pd.DataFrame(rows, columns=("source", "trajectory_id", "frame", "z0", "z1", "Lx", "Ly"))
    frame.to_csv(path, index=False)
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path), "rows": len(frame)}


def fit(arm: str, seed: int):
    if arm not in P["arms"] or seed not in P["seeds"]:
        raise ValueError((arm, seed))
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.set_num_threads(6)
    start = time.monotonic()
    folder = OUT / f"{arm}_s{seed}"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Existing run artifacts require an explicit recovery path: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    R = H.frozen_modules()
    train, train_hashes = load_raw(*P["train_ids"])
    val, val_hashes = load_raw(*P["validation_ids"])
    if len(train) != 120 or len(val) != 80:
        raise ValueError("Raw split changed")
    dump(folder / "raw_trajectory_hashes.json", {"train": train_hashes, "validation": val_hashes})
    ae, norm = warm_model()
    ema = copy.deepcopy(ae).eval().requires_grad_(False)
    stats = frozen_stats()
    h0_train = static_h0(ae, norm, train)
    h0_val = static_h0(ae, norm, val)
    targets = [torch.stack([(frame.x[:, :2].float() - sim[0].x[:, :2].float()) /
              (sim[0].x[:, :2].float().amax(0) - sim[0].x[:, :2].float().amin(0)).clamp_min(1e-6)
              for frame in sim]) for sim in train]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = R.RollingHistoryGraphPropagator(attention=True).to(DEVICE)
    ae_parameters = [p for p in ae.parameters() if p.requires_grad]
    ae_optimizer = torch.optim.Adam(ae_parameters, lr=1e-5, weight_decay=1e-5)
    predictor_optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    source_rows = {source: [(i, t) for i in range(j * 60, (j + 1) * 60) for t in STARTS]
                   for j, source in enumerate(SOURCES)}
    scale_rows = []
    for source in SOURCES:
        rows = source_rows[source]
        scale_rows += [rows[int(x)] for x in np.linspace(0, len(rows) - 1, 32)]
    ae.eval(); model.eval()
    recon_total = latent_total = 0.
    with torch.no_grad():
        for offset in range(0, len(scale_rows), 8):
            part = scale_rows[offset:offset + 8]
            recon_scale, latent_scale = loss_pair(ae, ema, model, norm, stats, train,
                h0_train, targets, part, arm)
            recon_total += float(recon_scale) * len(part)
            latent_total += float(latent_scale) * len(part)
    scales = {"reconstruction": recon_total / len(scale_rows), "latent": latent_total / len(scale_rows),
              "scale_rows_sha256": hashlib.sha256(repr(scale_rows).encode()).hexdigest()}
    if min(scales["reconstruction"], scales["latent"]) <= 0:
        raise ValueError("Nonpositive paired initial loss scale")
    paired_scale = OUT / f"paired_scale_s{seed}.json"
    if paired_scale.exists():
        old = json.loads(paired_scale.read_text())
        if any(abs(scales[k] - old[k]) > 1e-5 * max(1, abs(old[k])) for k in ("reconstruction", "latent")):
            raise ValueError("Paired scale mismatch")
    else:
        dump(paired_scale, scales)
    recipe = {"arm": arm, "seed": seed, "protocol_sha256": sha(CODE / "protocol.json"),
              "runner_sha256": sha(Path(__file__)), "warm_ae_sha256": P["warm_ae_sha256"],
              "frozen_statistics_sha256": P["warm_train_statistics_sha256"],
              "source_hashes": {name: sha(Path(importlib.import_module(name).__file__)) for name in (
                  "lss.dynamics.canonical", "lss.dynamics.autoencoder",
                  "lss.dynamics.simulation", "lss.dynamics.history_graph_propagator")},
              "frozen_h8_runner_sha256": sha(Path(H.__file__)),
              "frozen_rich_runner_sha256": sha(Path(R.__file__)),
              "frozen_history_model_sha256": sha(Path(sys.modules[R.RollingHistoryGraphPropagator.__module__].__file__)),
              "physical_boundary_helper_sha256": sha(METAFORGE / "legacy_graph_utils.py"),
              "trajectory_hashes_sha256": sha(folder / "raw_trajectory_hashes.json"),
              "scales": scales, "host": platform.node(), "python": sys.version,
              "torch": torch.__version__, "cuda_device": torch.cuda.get_device_name(0),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    dump(folder / "recipe.json", recipe)
    best_epoch = best_score = None
    checks_without_gain = steps = 0
    history = []
    initial = validation(ae, ema, model, norm, stats, val, h0_val, folder, 0)
    if initial["eligible"]:
        best_epoch, best_score = 0, initial["selection_mean_h200_r2"]
        save(folder / "selected_epoch_000.pt", {"ae_state_dict": ae.state_dict(),
             "predictor_state_dict": model.state_dict(), "epoch": 0, "score": best_score,
             "protocol_sha256": recipe["protocol_sha256"]})
    history.append({"epoch": 0, "validation": initial, "optimizer_steps": 0})
    dump(folder / "history.json", history)
    for epoch in range(1, 201):
        if best_epoch is not None and epoch - 1 - best_epoch >= 20:
            break
        ae.train(); model.train(); ema.eval()
        for source in SOURCES:
            random.Random(seed * 1000003 + epoch * 2 + SOURCES.index(source)).shuffle(source_rows[source])
        sums = {"reconstruction": 0., "latent": 0.}
        first_batch = None
        for cursor in range(0, 29400, 32):
            examples = source_rows[SOURCES[0]][cursor:cursor + 32] + source_rows[SOURCES[1]][cursor:cursor + 32]
            tick = time.monotonic()
            ae_optimizer.zero_grad(set_to_none=True)
            predictor_optimizer.zero_grad(set_to_none=True)
            # Gradient accumulation bounds GPU memory while retaining the declared effective batch.
            for offset in range(0, len(examples), 8):
                part = examples[offset:offset + 8]
                recon, latent = loss_pair(ae, ema, model, norm, stats, train,
                    h0_train, targets, part, arm)
                ((recon / scales["reconstruction"] + latent / scales["latent"])
                 * (len(part) / len(examples))).backward()
                sums["reconstruction"] += float(recon.detach()) * len(part)
                sums["latent"] += float(latent.detach()) * len(part)
            ae_grad = torch.nn.utils.clip_grad_norm_(ae_parameters, 1., error_if_nonfinite=True)
            prop_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            ae_optimizer.step(); predictor_optimizer.step(); update_ema(ae, ema)
            steps += 1
            if cursor == 0:
                first_batch = {"epoch": epoch, "optimizer_steps": steps,
                    "effective_batch": len(examples), "microbatch": 8,
                    "reconstruction_grad_norm": float(ae_grad),
                    "predictor_grad_norm": float(prop_grad),
                    "wall_seconds": time.monotonic() - tick,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                dump(folder / "first_optimizer_receipt.json", first_batch)
        report = validation(ae, ema, model, norm, stats, val, h0_val, folder, epoch) if epoch % 2 == 0 else None
        if report is not None and report["eligible"]:
            score = report["selection_mean_h200_r2"]
            if best_epoch is None or score > best_score + 1e-4:
                best_epoch, best_score, checks_without_gain = epoch, score, 0
                save(folder / f"selected_epoch_{epoch:03d}.pt", {"ae_state_dict": copy.deepcopy(ae.state_dict()),
                    "predictor_state_dict": copy.deepcopy(model.state_dict()), "epoch": epoch,
                    "score": score, "protocol_sha256": recipe["protocol_sha256"]})
            else:
                checks_without_gain += 1
        elif report is not None and best_epoch is not None:
            checks_without_gain += 1
        if best_epoch is not None and checks_without_gain >= 3:
            for optimizer in (ae_optimizer, predictor_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-6, group["lr"] * .5)
            checks_without_gain = 0
        history.append({"epoch": epoch, "optimizer_steps": steps,
            "reconstruction_loss": sums["reconstruction"] / 58800,
            "latent_loss": sums["latent"] / 58800,
            "validation": report, "best_epoch": best_epoch, "best_score": best_score,
            "first_batch": first_batch,
            "ae_lr": ae_optimizer.param_groups[0]["lr"],
            "predictor_lr": predictor_optimizer.param_groups[0]["lr"]})
        dump(folder / "history.json", history)
        save(folder / "recovery.pt", {"epoch": epoch, "ae": ae.state_dict(), "ema": ema.state_dict(),
            "predictor": model.state_dict(), "ae_optimizer": ae_optimizer.state_dict(),
            "predictor_optimizer": predictor_optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "recipe_sha256": sha(folder / "recipe.json"), "best_epoch": best_epoch,
            "best_score": best_score, "checks_without_gain": checks_without_gain,
            "steps": steps, "history": history, "source_rows": source_rows})
    if best_epoch is None:
        dump(folder / "fit_completed.json", {"status": "selection_failure", "epoch": epoch,
            "reason": "No eligible full40/source h200 checkpoint", "optimizer_steps": steps})
        return
    selected = folder / f"selected_epoch_{best_epoch:03d}.pt"
    selected_state = torch.load(selected, map_location=DEVICE, weights_only=False)
    ae.load_state_dict(selected_state["ae_state_dict"], strict=True)
    train_probe = export_latent_probe(ae, norm, train, h0_train,
        folder / "latent_probe_train_frames0_20.csv")
    val_probe = export_latent_probe(ae, norm, val, h0_val,
        folder / "latent_probe_validation_frames0_20.csv")
    dump(folder / "selected_frozen.json", {"arm": arm, "seed": seed, "selected_epoch": best_epoch,
        "selected_score": best_score, "checkpoint_sha256": sha(selected),
        "protocol_sha256": recipe["protocol_sha256"], "response_informed_validation_selection": True,
        "latent_probe_train": train_probe, "latent_probe_validation": val_probe})
    dump(folder / "fit_completed.json", {"status": "completed", "arm": arm, "seed": seed,
        "best_epoch": best_epoch, "completed_epoch": epoch, "optimizer_steps": steps,
        "wall_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "selected_frozen_sha256": sha(folder / "selected_frozen.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=P["arms"], required=True)
    parser.add_argument("--seed", type=int, choices=P["seeds"], required=True)
    args = parser.parse_args()
    fit(args.arm, args.seed)
