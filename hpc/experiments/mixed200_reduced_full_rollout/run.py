"""Matched full-trajectory position-only adaptation of the canonical AE/propagator."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.simulation import batch_delta_graphs

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_full_rollout"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
LOSS_FRAMES = tuple(PROTOCOL["train"]["position_frames"])
VAL_FRAMES = tuple(PROTOCOL["checkpoint"]["validation_frames"])


def pack(sims: list, rows: list[tuple[int, int]]) -> dict:
    return batch_delta_graphs(sims, rows, pos_dim=2, device="cpu",
                              node_feature_mode="normalized_delta", edge_mode="compact_stored")


def encode_seed(ae, norm: dict, packed: dict):
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    ref_edge = (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h0 = ae.encode_reference_graph(packed["ref_pos"], ref_edge, packed["edge_index"])
    z = ae.encode_latent(node, h0, edge, packed["edge_index"], packed["batch"])
    context = torch.stack([h0[packed["batch"] == j].mean(0) for j in range(len(z))])
    return z, h0, context


def step(prop, stats: dict, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    delta = prop((z - stats["z_mean"]) / stats["z_std"],
                 (context - stats["context_mean"]) / stats["context_std"])
    return z + delta * stats["dz_std"] + stats["dz_mean"]


def target(packed: dict, norm: dict) -> torch.Tensor:
    return (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]


def graph_mse(pred: torch.Tensor, true: torch.Tensor, batch: torch.Tensor,
              graphs: int) -> torch.Tensor:
    squared_xy = (pred - true).square().mean(-1)
    return torch.stack([squared_xy[batch == j].mean() for j in range(graphs)]).mean()


def train_batch(ae, prop, norm: dict, stats: dict, sims: list,
                indices: list[int]) -> torch.Tensor:
    rows = [(i, 1) for i in indices]
    seed_pack = pack(sims, rows)
    z, h0, context = encode_seed(ae, norm, seed_pack)
    targets = {frame: target(pack(sims, [(i, frame) for i in indices]), norm)
               for frame in LOSS_FRAMES}
    losses = []
    for frame in range(2, 201):
        z = step(prop, stats, z, context)
        if frame in targets:
            decoded = ae.decode(z, h0, seed_pack["batch"])
            losses.append(graph_mse(decoded, targets[frame], seed_pack["batch"], len(indices)))
    assert len(losses) == len(LOSS_FRAMES)
    return torch.stack(losses).mean()


def decode_positions(ae, norm: dict, record: dict, h0: torch.Tensor,
                     latents: torch.Tensor) -> torch.Tensor:
    nodes = len(h0)
    output = []
    for start in range(0, len(latents), 32):
        part = latents[start:start + 32]
        batch = torch.arange(len(part)).repeat_interleave(nodes)
        decoded = ae.decode(part, h0.repeat(len(part), 1), batch).reshape(len(part), nodes, 2)
        displacement = decoded * norm["target_std"] + norm["target_mean"]
        ref = record["positions"][0]
        scale = (ref.amax(0) - ref.amin(0)).clamp_min(1e-6)
        output.append(ref + displacement * scale)
    return torch.cat(output)


def predicted_latents(ae, prop, norm, stats, sim, frames: tuple[int, ...]):
    packed = pack([sim], [(0, 1)])
    z, h0, context = encode_seed(ae, norm, packed)
    saved = {}
    for frame in range(2, max(frames) + 1):
        z = step(prop, stats, z, context)
        if frame in frames:
            saved[frame] = z[0]
    return h0, torch.stack([saved[frame] for frame in frames])


@torch.no_grad()
def validate(ae, prop, norm, stats, sims):
    ae.eval(); prop.eval()
    by_source = {source: [] for source in PROTOCOL["sources"]}
    for sim in sims:
        record = M.prepare_record(sim)
        h0, latent = predicted_latents(ae, prop, norm, stats, sim, VAL_FRAMES)
        decoded = decode_positions(ae, norm, record, h0, latent)
        truth = record["positions"][list(VAL_FRAMES)]
        errors = ((decoded - truth) * record["half"]).square().mean((1, 2))
        by_source[record["source"]].append(float(errors.mean()))
    assert all(len(values) == 20 for values in by_source.values())
    source = {name: float(np.mean(values)) for name, values in by_source.items()}
    return float(np.mean(list(source.values()))), source


@torch.no_grad()
def evaluate(ae, prop, norm, stats, manifest, split, folder):
    ae.eval(); prop.eval()
    paths = {"latent": [], "ae_reconstruction": []}
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        h0, predicted = predicted_latents(ae, prop, norm, stats, sim,
                                         tuple(range(2, 201)))
        autonomous = torch.cat((record["positions"][:2],
                                decode_positions(ae, norm, record, h0, predicted)))
        recon_z = []
        for start in range(0, 201, 32):
            times = list(range(start, min(start + 32, 201)))
            z, _, _ = encode_seed(ae, norm, pack([sim], [(0, t) for t in times]))
            recon_z.append(z)
        reconstruction = decode_positions(ae, norm, record, h0, torch.cat(recon_z))
        truth = M.physical_truth(record)
        for mode, positions in (("latent", autonomous), ("ae_reconstruction", reconstruction)):
            predicted_xy = M.physical_xy(record, positions)
            if mode == "latent":
                predicted_xy[:2] = truth[:2]
            paths[mode].append((record, truth, predicted_xy))
    M.assert_baseline_truth_parity(paths["latent"])
    for mode, rows in paths.items():
        M.score_paths(folder / mode, mode, rows)


def check_gradients(ae, prop, norm, stats, sims, joint):
    """One real eight-graph full-rollout backward checks route and memory."""
    ae.train(); prop.train()
    loss = train_batch(ae, prop, norm, stats, sims, list(range(8)))
    loss.backward()
    assert torch.isfinite(loss)
    prop_norm = sum(float(p.grad.abs().sum()) for p in prop.parameters() if p.grad is not None)
    ae_norm = sum(float(p.grad.abs().sum()) for p in ae.parameters() if p.grad is not None)
    assert np.isfinite(prop_norm) and prop_norm > 0
    assert np.isfinite(ae_norm) and (ae_norm > 0 if joint else ae_norm == 0)
    prop.zero_grad(set_to_none=True); ae.zero_grad(set_to_none=True)
    return {"loss": float(loss.detach()), "prop_grad_l1": prop_norm,
            "ae_grad_l1": ae_norm,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main(arm: str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    assert M.sha(ROOT / PROTOCOL["baseline_ae"]) == PROTOCOL["baseline_ae_sha256"]
    assert M.sha(ROOT / PROTOCOL["baseline_prop"]) == PROTOCOL["baseline_prop_sha256"]
    _, manifest, split, train_sims, val_sims = M.load_inputs()
    ae, norm = M.load_ae()
    joint = arm == "joint_ae"
    ae.requires_grad_(joint)
    bundle = torch.load(ROOT / PROTOCOL["baseline_prop"], map_location="cpu", weights_only=False)
    stats = bundle["stats"]
    assert stats["fit_networks"] == 40 and stats["fit_start_range"] == [1, 491]
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle["model_state_dict"], strict=True)
    params = [{"params": list(prop.parameters()), "lr": PROTOCOL["train"]["adam_prop_lr"]}]
    if joint:
        params.append({"params": list(ae.parameters()), "lr": PROTOCOL["train"]["adam_joint_ae_lr"]})
    optimizer = torch.optim.Adam(params, weight_decay=PROTOCOL["train"]["weight_decay"])
    folder = OUT / arm
    folder.mkdir(exist_ok=False)
    check = check_gradients(ae, prop, norm, stats, train_sims, joint)
    M.dump(folder / "gradient_check.json", check)
    assert check["peak_rss_kib"] < 16 * 1024 * 1024
    M.dump(folder / "recipe.json", {"arm": arm, "job_id": os.environ.get("PBS_JOBID"),
        "seed": 123, "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "baseline_ae_sha256": PROTOCOL["baseline_ae_sha256"],
        "baseline_prop_sha256": PROTOCOL["baseline_prop_sha256"],
        "data_manifest_sha256": M.sha(ROOT / PROTOCOL["data_manifest"]),
        "split_sha256": M.sha(ROOT / PROTOCOL["split"]),
        "train_ids": split["train_ids_by_count"]["20"],
        "validation_ids": split["validation_ids"],
        "development_ids": split["development_ids"],
        "response_training_or_selection": False, "final_test_used": False})
    def save(epoch, score):
        torch.save({"ae_state_dict": copy.deepcopy(ae.state_dict()),
                    "prop_state_dict": copy.deepcopy(prop.state_dict()),
                    "stats": stats, "selected_epoch": epoch,
                    "validation_mse": score}, folder / "model.pt")
    best, source = validate(ae, prop, norm, stats, val_sims)
    assert np.isfinite(best)
    save(-1, best)
    history = [{"epoch": -1, "optimizer_steps": 0, "train_mse": float("nan"),
                "val_autonomous_physical_position_mse": best,
                **{f"val_{key}": value for key, value in source.items()}}]
    steps = 0
    order = list(range(40))
    for epoch in range(1, PROTOCOL["train"]["passes"] + 1):
        random.shuffle(order)
        ae.train(); prop.train()
        total = 0.0
        for start in range(0, 40, 8):
            loss = train_batch(ae, prop, norm, stats, train_sims, order[start:start + 8])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]],
                                           1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) / 5
        if epoch % 5 == 0:
            score, source = validate(ae, prop, norm, stats, val_sims)
            assert np.isfinite(score)
            history.append({"epoch": epoch, "optimizer_steps": steps, "train_mse": total,
                "val_autonomous_physical_position_mse": score,
                **{f"val_{key}": value for key, value in source.items()}})
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            print(arm, epoch, score, flush=True)
            if score < best * (1 - 1e-6):
                best = score
                save(epoch, score)
    chosen = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    ae.load_state_dict(chosen["ae_state_dict"])
    prop.load_state_dict(chosen["prop_state_dict"])
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": chosen["selected_epoch"], "selected_validation_mse": best,
        "optimizer_steps": steps, "passes": PROTOCOL["train"]["passes"],
        "checkpoint_sha256": M.sha(folder / "model.pt"),
        "fit_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims
    evaluate(ae, prop, norm, stats, manifest, split, folder)
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": M.sha(folder / "model.pt"),
        "primary_horizons": [50, 100, 150, 200],
        "modes": ["ae_reconstruction", "latent"], "final_test_used": False,
        "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=PROTOCOL["arms"], required=True)
    main(parser.parse_args().arm)
