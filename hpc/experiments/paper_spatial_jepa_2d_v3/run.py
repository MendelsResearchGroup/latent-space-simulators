"""Paired same-frame spatial JEPA and masked AE, followed by frozen-AE H8 fits."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hpc.experiments.paper_jepa_2d_v1 import run_v3 as J
from hpc.experiments.paper_latent_h8_v1 import run as H

ROOT = J.ROOT
_spatial_spec = importlib.util.spec_from_file_location(
    "spatial_jepa_active", ROOT / "src/lss/dynamics/spatial_jepa.py")
if _spatial_spec is None or _spatial_spec.loader is None:
    raise RuntimeError("Spatial helper import failed")
S = importlib.util.module_from_spec(_spatial_spec)
_spatial_spec.loader.exec_module(S)
_batch_spec = importlib.util.spec_from_file_location(
    "spatial_jepa_batch_active", ROOT / "src/lss/dynamics/spatial_jepa_batch.py")
if _batch_spec is None or _batch_spec.loader is None:
    raise RuntimeError("Spatial batch helper import failed")
B = importlib.util.module_from_spec(_batch_spec)
_batch_spec.loader.exec_module(B)
CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/paper_spatial_jepa_2d_v3"
DEVICE = J.DEVICE
SOURCES = tuple(P["sources"])
HORIZONS = (50, 100, 150, 200)


def verify_manifest():
    manifest = json.loads((CODE / "manifest.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        path = ROOT / name
        if J.sha(path) != digest:
            raise ValueError(f"Frozen spatial study dependency changed: {name}")


class RegionPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(18, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, z, hidden_h0, z_std):
        return self.net(torch.cat((z / z_std, hidden_h0), dim=-1))


def recipe(folder, arm, seed, stage, inputs):
    value = {"study": P["study"], "arm": arm, "seed": seed, "stage": stage,
             "protocol_sha256": J.sha(CODE / "protocol.json"),
             "manifest_sha256": J.sha(CODE / "manifest.json"),
             "runner_sha256": J.sha(Path(__file__)),
             "spatial_helper_sha256": J.sha(Path(S.__file__)),
             "temporal_data_helper_sha256": J.sha(Path(J.__file__)),
             "frozen_h8_runner_sha256": J.sha(Path(H.__file__)),
             "warm_ae_sha256": P["warm_ae_sha256"],
             "host": platform.node(), "python": sys.version,
             "torch": torch.__version__,
             "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() and stage == "ae" else None,
             "input_hashes": inputs}
    path = folder / f"{stage}_recipe.json"
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"{stage} recovery recipe changed")
    else:
        J.dump(path, value)
    return value


def make_models(seed):
    ae, norm = J.warm_model()
    if J.sha(ROOT / P["warm_ae"]) != P["warm_ae_sha256"]:
        raise ValueError("Warm AE identity changed")
    S.widen_node_input(ae)
    ema = copy.deepcopy(ae).eval().requires_grad_(False)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    predictor = RegionPredictor().to(DEVICE)
    return ae, ema, predictor, norm


def reference_edges(simulations, norm):
    """Keep one reference-edge tensor per existing network, no raw-data copy."""
    result = []
    for i in range(len(simulations)):
        packed = J.pack(simulations, [(i, 0)])
        result.append((packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"])
    return result


def prepared(ae, norm, simulations):
    h0 = J.static_h0(ae, norm, simulations)
    edges = reference_edges(simulations, norm)
    return h0, edges


def graph_inputs(simulations, norm, row, ref_edge):
    i, t = row
    packed = J.pack(simulations, [row])
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    index = packed["edge_index"]
    if edge.shape != ref_edge.shape or not torch.equal(index, simulations[i][0].edge_index.to(DEVICE)):
        raise ValueError("Reference/current edge alignment changed")
    return node, edge, index


def hidden_for(simulations, row, seed, epoch):
    i, t = row
    ref = simulations[i][0]
    return S.connected_mask(ref.edge_index, len(ref.x), seed, epoch,
                            str(ref.source_name), int(ref.source_sim_id), t).to(DEVICE)


def unmasked_latent(ae, norm, simulations, h0, edges, row):
    i, _ = row
    node, edge, index = graph_inputs(simulations, norm, row, edges[i])
    flag = torch.zeros(len(node), 1, device=DEVICE, dtype=node.dtype)
    return ae.pool(S.encode_nodes(ae, torch.cat((node, flag), -1), h0[i], edge, index))


def spatial_losses(ae, ema, predictor, norm, z_std, simulations, h0, edges,
                   rows, seed, epoch, arm):
    packed = J.pack(simulations, rows)
    graph = packed["batch"]
    index = packed["edge_index"]
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    h = torch.cat([h0[i] for i, _ in rows])
    hidden = torch.cat([hidden_for(simulations, row, seed, epoch) for row in rows])
    reference = torch.cat([edges[i] for i, _ in rows])
    masked_node, masked_edge = S.masked_inputs(node, edge, reference, index, hidden)
    z, _ = B.encode(ae, masked_node, h, masked_edge, index, graph, len(rows))
    decoded = ae.decode(z, h, graph)
    target = (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]
    recon = B.per_graph_hidden_mse(decoded, target, hidden, graph, len(rows)).mean()
    if arm != "spatial_jepa":
        return recon, recon.new_zeros(()), None, None
    with torch.no_grad():
        full = torch.cat((node, torch.zeros_like(node[:, :1])), -1)
        full_states = B.encode_states(ema, full, h, edge, index)
        hidden_graph = graph[hidden]
        teacher = B.pooled(ema, full_states[hidden], hidden_graph, len(rows))
        base_rows = [(i, 0) for i, _ in rows]
        base_packed = J.pack(simulations, base_rows)
        base_node = (base_packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
        base_edge = (base_packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
        base_h = h
        base_flag = torch.zeros_like(base_node[:, :1])
        base_states = B.encode_states(ema, torch.cat((base_node, base_flag), -1),
                                      base_h, base_edge, base_packed["edge_index"])
        teacher0 = B.pooled(ema, base_states[hidden], hidden_graph, len(rows))
        displacement = teacher - teacher0
    hidden_h0 = torch.zeros(len(rows), h.size(1), device=DEVICE, dtype=h.dtype)
    hidden_h0.index_add_(0, hidden_graph, h[hidden])
    hidden_h0 = hidden_h0 / torch.bincount(hidden_graph, minlength=len(rows))[:, None]
    predicted = predictor(z, hidden_h0, z_std)
    latent = ((predicted - displacement) / z_std).square().mean(-1).mean()
    return recon, latent, teacher, displacement


@torch.no_grad()
def ae_validation(ae, norm, simulations, h0, edges, seed, epoch, folder):
    ae.eval()
    totals = {source: [0., 0] for source in SOURCES}
    for i, sim in enumerate(simulations):
        source = str(sim[0].source_name)
        for first in range(0, 201, 32):
            rows = [(i, t) for t in range(first, min(first + 32, 201))]
            packed = J.pack(simulations, rows)
            graph, index = packed["batch"], packed["edge_index"]
            node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
            edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
            hidden = torch.cat([hidden_for(simulations, row, seed, -1) for row in rows])
            reference = torch.cat([edges[i] for _ in rows])
            masked_node, masked_edge = S.masked_inputs(node, edge, reference, index, hidden)
            static = torch.cat([h0[i] for _ in rows])
            z, _ = B.encode(ae, masked_node, static, masked_edge, index, graph, len(rows))
            decoded = ae.decode(z, static, graph)
            target = (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]
            values = B.per_graph_hidden_mse(decoded, target, hidden, graph, len(rows))
            totals[source][0] += float(values.sum())
            totals[source][1] += len(rows)
    by_source = {s: {"hidden_position_mse": v[0] / v[1], "graphs": v[1]}
                 for s, v in totals.items()}
    score = sum(by_source[s]["hidden_position_mse"] for s in SOURCES) / 2
    output = {"epoch": epoch, "fixed_mask_epoch": -1, "score": score,
              "source": by_source}
    J.dump(folder / f"ae_validation_epoch_{epoch:03d}.json", output)
    return output


@torch.no_grad()
def cache_latents(ae, norm, simulations, h0, edges, frames, folder, name):
    ae.eval()
    R = H.frozen_modules()
    records = []
    for i, sim in enumerate(simulations):
        values = [unmasked_latent(ae, norm, simulations, h0, edges, (i, t)).cpu()
                  for t in range(frames)]
        z = torch.stack(values)
        static = h0[i].cpu()
        record = R.M.prepare_record(sim)
        record["h0"] = static
        if name == "validation":
            record["positions"] = record["positions"][:201]
        item = {"source": str(sim[0].source_name), "trajectory_id": int(sim[0].source_sim_id),
                "z": z, "context": static.mean(0), "record": record}
        if name == "train":
            item["h0"] = static
        records.append(item)
    J.save(folder / f"{name}_cache.pt", records)
    return records


def train_stats(train):
    z = torch.cat([r["z"] for r in train])
    dz = torch.cat([r["z"][1:] - r["z"][:-1] for r in train])
    c = torch.stack([r["context"] for r in train])
    return {"z_mean": z.mean(0), "z_std": z.std(0).clamp_min(1e-6),
            "dz_mean": dz.mean(0), "dz_std": dz.std(0).clamp_min(1e-6),
            "context_mean": c.mean(0), "context_std": c.std(0).clamp_min(1e-6),
            "fit_networks": len(train), "fit_frames": int(sum(len(r["z"]) for r in train))}


def ae_reconstruction(ae, norm, val, folder):
    R = H.frozen_modules()
    ae.eval().requires_grad_(False)
    paths = []
    with torch.no_grad():
        for item in val:
            record = item["record"]
            decoded = R.L.decode_many(ae.cpu(), {k: v.cpu() for k, v in norm.items()},
                                      record, item["z"])
            truth = R.M.physical_truth(record)
            paths.append((record, truth, R.M.physical_xy(record, decoded)))
    rows, summary = R.score_physical_paths(paths, HORIZONS)
    rows.to_csv(folder / "ae_reconstruction_per_network.csv", index=False)
    summary.to_csv(folder / "ae_reconstruction_source_horizon.csv", index=False)
    return {"per_network_sha256": J.sha(folder / "ae_reconstruction_per_network.csv"),
            "source_horizon_sha256": J.sha(folder / "ae_reconstruction_source_horizon.csv")}


@torch.no_grad()
def prop_validation(R, epoch, model, val, stats, ae, norm, folder):
    model.eval()
    paths = R.rollout_paths(model, val, stats, ae, norm)
    rows, summary = R.score_physical_paths(paths, HORIZONS)
    target = folder / "prop_validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True)
    rows.to_csv(target / "per_network.csv", index=False)
    summary.to_csv(target / "source_horizon.csv", index=False)
    h200 = summary[summary.horizon.eq(200)].set_index("source")
    finite_paths = {source: sum(bool(np.isfinite(pred).all()) for record, _, pred in paths
                                if record["source"] == source) for source in SOURCES}
    eligible = all(int(h200.loc[s, "total"]) == 40 and int(h200.loc[s, "true_valid"]) == 40
                   and int(h200.loc[s, "valid"]) == 40 and finite_paths[s] == 40
                   and np.isfinite(h200.loc[s, "p_ratio_r2"]) for s in SOURCES)
    return {"epoch": epoch, "eligible": eligible,
            "score": float(h200.p_ratio_r2.mean()) if eligible else None,
            "h200_counts": {s: {k: int(h200.loc[s, k]) for k in ("valid", "total", "true_valid")}
                            for s in SOURCES},
            "finite_paths": finite_paths,
            "per_network_sha256": J.sha(target / "per_network.csv"),
            "source_horizon_sha256": J.sha(target / "source_horizon.csv")}


@torch.no_grad()
def prop_state_diagnostic(R, model, val, stats):
    model.eval()
    starts = np.rint(np.linspace(2, 192, 16)).astype(int).tolist()
    by_source = {}
    for source in SOURCES:
        indices = [i for i, item in enumerate(val) if item["source"] == source]
        examples = [(i, t) for i in indices for t in starts]
        one_sum = h8_sum = 0.
        for start in range(0, len(examples), 64):
            part = examples[start:start + 64]
            one, h8 = H.losses(R, model, H.examples_batch(R, val, part, False), stats)
            one_sum += float(one) * len(part)
            h8_sum += float(h8) * len(part)
        by_source[source] = {"one_step": one_sum / len(examples),
                             "h8": h8_sum / len(examples)}
    return {"starts": starts, "by_source": by_source,
            "one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "h8": float(np.mean([v["h8"] for v in by_source.values()]))}


def fit_ae(arm, seed):
    verify_manifest()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    started = time.monotonic()
    torch.set_num_threads(6)
    folder = OUT / f"{arm}_s{seed}"
    recovery_path = folder / "ae_recovery.pt"
    if (folder / "ae_completed.json").exists():
        raise FileExistsError("AE already completed")
    if folder.exists() and any(folder.iterdir()) and not recovery_path.exists():
        raise FileExistsError(f"Existing AE artifacts have no recovery checkpoint: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    train, train_hash = J.load_raw(0, 59)
    val, val_hash = J.load_raw(60, 99)
    raw_hashes = {"train": train_hash, "validation": val_hash}
    if (folder / "raw_trajectory_hashes.json").exists():
        if json.loads((folder / "raw_trajectory_hashes.json").read_text()) != raw_hashes:
            raise ValueError("Raw training/validation inputs changed during recovery")
    else:
        J.dump(folder / "raw_trajectory_hashes.json", raw_hashes)
    ae, ema, predictor, norm = make_models(seed)
    h0_train, edge_train = prepared(ae, norm, train)
    h0_val, edge_val = prepared(ae, norm, val)
    old_stats = J.frozen_stats()
    benchmark = json.loads((OUT / "batch_benchmark.json").read_text())
    recipe(folder, arm, seed, "ae", {"raw_hashes_sha256": J.sha(folder / "raw_trajectory_hashes.json"),
                                    "old_train_statistics_sha256": J.P["warm_train_statistics_sha256"],
                                    "batch_benchmark_sha256": J.sha(OUT / "batch_benchmark.json"),
                                    "selected_microbatch": benchmark["selected_microbatch"]})
    rng = random.Random(seed)
    scale_rows = [(i, t) for i in range(120) for t in (0, 63, 127, 191, 255, 319, 383, 499)]
    rng.shuffle(scale_rows)
    scale_rows = scale_rows[:64]
    # Paired arms use the same predictor initialization and rows for each seed.
    ae.eval(); ema.eval(); predictor.eval()
    with torch.no_grad():
        reconstruction, latent, abs_targets, delta_targets = spatial_losses(
            ae, ema, predictor, norm, old_stats["z_std"], train, h0_train,
            edge_train, scale_rows, seed, 0, "spatial_jepa")
    scales = {"reconstruction": float(reconstruction), "latent": float(latent),
              "rows_sha256": hashlib.sha256(repr(scale_rows).encode()).hexdigest(),
              "absolute_target_variance": abs_targets.var(0).cpu().tolist(),
              "delta_target_variance": delta_targets.var(0).cpu().tolist()}
    if min(scales["reconstruction"], scales["latent"]) <= 0:
        raise ValueError("Nonpositive initial objective scale")
    if (folder / "initial_scales.json").exists():
        old_scales = json.loads((folder / "initial_scales.json").read_text())
        if any(abs(scales[k] - old_scales[k]) > 1e-6 * max(1, abs(old_scales[k]))
               for k in ("reconstruction", "latent")) or scales["rows_sha256"] != old_scales["rows_sha256"]:
            raise ValueError("Initial paired scales changed during recovery")
    else:
        J.dump(folder / "initial_scales.json", scales)
    optimizer = torch.optim.Adam([p for p in ae.parameters() if p.requires_grad] +
                                 list(predictor.parameters()), lr=1e-5, weight_decay=1e-5)
    benchmark = json.loads((OUT / "batch_benchmark.json").read_text())
    if benchmark["status"] != "passed" or benchmark["selected_microbatch"] not in (8, 16, 32, 64):
        raise ValueError("Spatial batch benchmark has not selected a safe microbatch")
    microbatch = benchmark["selected_microbatch"]
    source_rows = {source: [(i, t) for i in range(j * 60, (j + 1) * 60) for t in range(500)]
                   for j, source in enumerate(SOURCES)}
    best_score = math.inf
    best_epoch = None
    last_improvement = None
    history = []
    first_epoch = 0
    if recovery_path.exists():
        recovery = torch.load(recovery_path, map_location=DEVICE, weights_only=False)
        if recovery["recipe_sha256"] != J.sha(folder / "ae_recipe.json"):
            raise ValueError("AE recovery recipe changed")
        ae.load_state_dict(recovery["ae"])
        ema.load_state_dict(recovery["ema"])
        predictor.load_state_dict(recovery["predictor"])
        optimizer.load_state_dict(recovery["optimizer"])
        source_rows = recovery["source_rows"]
        best_score, best_epoch = recovery["best_score"], recovery["best_epoch"]
        last_improvement, history = recovery["last_improvement"], recovery["history"]
        torch.set_rng_state(recovery["torch_rng"].cpu())
        torch.cuda.set_rng_state_all(recovery["cuda_rng"])
        random.setstate(recovery["python_rng"])
        np.random.set_state(recovery["numpy_rng"])
        first_epoch = recovery["next_epoch"]
        if last_improvement is not None and history[-1]["epoch"] - last_improvement >= 20:
            first_epoch = 201
    for epoch in range(first_epoch, 201):
        if epoch:
            ae.train(); predictor.train(); ema.eval()
            for source in SOURCES:
                random.Random(seed * 1000003 + epoch * 2 + SOURCES.index(source)).shuffle(source_rows[source])
            totals = [0., 0.]
            steps = 0
            for cursor in range(0, 30000, 32):
                examples = source_rows[SOURCES[0]][cursor:cursor + 32] + source_rows[SOURCES[1]][cursor:cursor + 32]
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, len(examples), microbatch):
                    part = examples[start:start + microbatch]
                    recon, latent, _, _ = spatial_losses(ae, ema, predictor, norm,
                        old_stats["z_std"], train, h0_train, edge_train, part, seed, epoch, arm)
                    objective = recon / scales["reconstruction"]
                    if arm == "spatial_jepa":
                        objective = objective + latent / scales["latent"]
                    (objective * len(part) / len(examples)).backward()
                    totals[0] += float(recon.detach()) * len(part)
                    totals[1] += float(latent.detach()) * len(part)
                gradient = torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1., error_if_nonfinite=True)
                optimizer.step()
                J.update_ema(ae, ema)
                steps += 1
                if steps == 1 and epoch == 1:
                    J.dump(folder / "first_optimizer_receipt.json", {"gradient_norm": float(gradient),
                        "effective_batch": len(examples), "microbatch": microbatch,
                        "benchmark_sha256": J.sha(OUT / "batch_benchmark.json"),
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            train_loss = {"reconstruction": totals[0] / 60000, "regional": totals[1] / 60000}
        else:
            train_loss = None
        report = ae_validation(ae, norm, val, h0_val, edge_val, seed, epoch, folder) if epoch % 2 == 0 else None
        if report is not None and report["score"] < best_score * (1 - 1e-4):
            best_score, best_epoch, last_improvement = report["score"], epoch, epoch
            J.save(folder / "selected_ae.pt", {"ae_state_dict": copy.deepcopy(ae.state_dict()),
                "epoch": epoch, "validation_hidden_mse": best_score,
                "protocol_sha256": J.sha(CODE / "protocol.json")})
        history.append({"epoch": epoch, "train": train_loss, "validation": report,
                        "best_epoch": best_epoch, "best_score": best_score})
        J.dump(folder / "ae_history.json", history)
        J.save(recovery_path, {"next_epoch": epoch + 1, "ae": ae.state_dict(),
            "ema": ema.state_dict(), "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(), "source_rows": source_rows,
            "best_score": best_score, "best_epoch": best_epoch,
            "last_improvement": last_improvement, "history": history,
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "recipe_sha256": J.sha(folder / "ae_recipe.json")})
        print("AE", arm, seed, epoch, best_score, flush=True)
        if last_improvement is not None and epoch % 2 == 0 and epoch - last_improvement >= 20:
            break
    if best_epoch is None:
        raise RuntimeError("No finite AE validation checkpoint")
    selected = torch.load(folder / "selected_ae.pt", map_location=DEVICE, weights_only=False)
    ae.load_state_dict(selected["ae_state_dict"], strict=True)
    J.dump(folder / "ae_selected_frozen.json", {"selected_epoch": best_epoch,
        "validation_hidden_mse": best_score, "checkpoint_sha256": J.sha(folder / "selected_ae.pt"),
        "response_informed_selection": False})
    train_cache = cache_latents(ae, norm, train, h0_train, edge_train, 500, folder, "train")
    val_cache = cache_latents(ae, norm, val, h0_val, edge_val, 201, folder, "validation")
    stats = train_stats(train_cache)
    J.save(folder / "train_statistics.pt", stats)
    recon_receipt = ae_reconstruction(ae, norm, val_cache, folder)
    J.dump(folder / "ae_completed.json", {"status": "completed", "arm": arm, "seed": seed,
        "selected_epoch": best_epoch, "selected_ae_sha256": J.sha(folder / "selected_ae.pt"),
        "train_cache_sha256": J.sha(folder / "train_cache.pt"),
        "validation_cache_sha256": J.sha(folder / "validation_cache.pt"),
        "train_statistics_sha256": J.sha(folder / "train_statistics.pt"),
        "ae_reconstruction": recon_receipt, "wall_seconds": time.monotonic() - started})


def fit_propagator(arm, seed):
    verify_manifest()
    global DEVICE
    DEVICE = torch.device("cpu")
    J.DEVICE = DEVICE
    torch.set_num_threads(6)
    started = time.monotonic()
    folder = OUT / f"{arm}_s{seed}"
    receipt = json.loads((folder / "ae_completed.json").read_text())
    if receipt["status"] != "completed":
        raise ValueError("AE has not completed")
    if (folder / "prop_completed.json").exists():
        raise FileExistsError("Propagator already completed")
    for name in ("selected_ae", "train_cache", "validation_cache", "train_statistics"):
        path = folder / (name + (".pt"))
        key = name + "_sha256"
        if J.sha(path) != receipt[key]:
            raise ValueError(f"Frozen AE artifact changed: {name}")
    recipe(folder, arm, seed, "prop", {k: receipt[k] for k in receipt if k.endswith("sha256")})
    train = torch.load(folder / "train_cache.pt", map_location="cpu", weights_only=False)
    val = torch.load(folder / "validation_cache.pt", map_location="cpu", weights_only=False)
    stats = torch.load(folder / "train_statistics.pt", map_location="cpu", weights_only=False)
    ae, norm = J.warm_model()
    S.widen_node_input(ae)
    state = torch.load(folder / "selected_ae.pt", map_location="cpu", weights_only=False)
    ae.load_state_dict(state["ae_state_dict"], strict=True)
    ae.cpu().eval().requires_grad_(False)
    norm = {k: v.cpu() for k, v in norm.items()}
    R = H.frozen_modules()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = R.RollingHistoryGraphPropagator(attention=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    source_rows = {s: [(i, t) for i in range(j * 60, (j + 1) * 60) for t in range(2, 492)]
                   for j, s in enumerate(SOURCES)}
    best_score = None
    best_epoch = None
    last_improvement = None
    history = []
    for epoch in range(201):
        if epoch:
            for source in SOURCES:
                random.Random(seed * 1000003 + epoch * 2 + SOURCES.index(source)).shuffle(source_rows[source])
            model.train()
            totals = [0., 0.]
            for cursor in range(0, 29400, 32):
                examples = source_rows[SOURCES[0]][cursor:cursor + 32] + source_rows[SOURCES[1]][cursor:cursor + 32]
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, len(examples), 8):
                    part = examples[start:start + 8]
                    one, h8 = H.losses(R, model, H.examples_batch(R, train, part, True), stats)
                    (h8 * len(part) / len(examples)).backward()
                    totals[0] += float(one.detach()) * len(part)
                    totals[1] += float(h8.detach()) * len(part)
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if epoch == 1 and cursor == 0:
                    J.dump(folder / "prop_first_optimizer_receipt.json", {"gradient_norm": float(gradient),
                        "effective_batch": len(examples), "microbatch": 8,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            train_loss = {"one_step": totals[0] / 58800, "h8": totals[1] / 58800}
        else:
            train_loss = None
        if epoch % 2 == 0:
            diagnostic = prop_state_diagnostic(R, model, val, stats)
            response = prop_validation(R, epoch, model, val, stats, ae, norm, folder)
            response["state_diagnostic"] = diagnostic
            if response["eligible"] and (best_score is None or response["score"] > best_score + 1e-4):
                best_score, best_epoch, last_improvement = response["score"], epoch, epoch
                J.save(folder / "selected_prop.pt", {"model_state_dict": copy.deepcopy(model.state_dict()),
                    "epoch": epoch, "validation_h200_mean_r2": best_score,
                    "protocol_sha256": J.sha(CODE / "protocol.json")})
        else:
            response = None
        history.append({"epoch": epoch, "train": train_loss, "validation": response,
                        "best_epoch": best_epoch, "best_score": best_score})
        J.dump(folder / "prop_history.json", history)
        print("PROP", arm, seed, epoch, best_score, flush=True)
        if last_improvement is not None and epoch % 2 == 0 and epoch - last_improvement >= 20:
            break
    if best_epoch is None:
        J.dump(folder / "prop_completed.json", {"status": "selection_failure", "arm": arm,
            "seed": seed, "reason": "No eligible h200 validation checkpoint"})
        return
    J.dump(folder / "prop_selected_frozen.json", {"selected_epoch": best_epoch,
        "validation_h200_mean_r2": best_score, "checkpoint_sha256": J.sha(folder / "selected_prop.pt"),
        "response_informed_validation_selection": True, "heldout_evaluated": False})
    J.dump(folder / "prop_completed.json", {"status": "completed", "arm": arm, "seed": seed,
        "selected_epoch": best_epoch, "selected_prop_sha256": J.sha(folder / "selected_prop.pt"),
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("ae", "prop"), required=True)
    parser.add_argument("--arm", choices=P["arms"], required=True)
    parser.add_argument("--seed", type=int, choices=P["seeds"], required=True)
    args = parser.parse_args()
    (fit_ae if args.stage == "ae" else fit_propagator)(args.arm, args.seed)
