"""Matched frozen-AE latent versus decoder-coordinate propagator fine-tune."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
KIN = ROOT / "notebooks/results/mixed200_kinematic_prop_v1/code_v2"
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_decoder_metric_prop_v1"
sys.path[:0] = [str(KIN), str(OLD / "code_v1")]
import run as baseline  # noqa: E402
from history_graph_propagator import RollingHistoryGraphPropagator  # noqa: E402
from kinematic_propagator import KinematicPropagator, next_latent  # noqa: E402
from lss.dynamics.experiment import seed_everything  # noqa: E402

spec = importlib.util.spec_from_file_location("frozen_kinematic_fit", KIN / "fit.py")
if spec is None or spec.loader is None:
    raise RuntimeError("frozen kinematic fit module unavailable")
kinematic_fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kinematic_fit)

P = json.loads((CODE / "protocol.json").read_text())
OFFSETS = tuple(P["supervised_offsets"])
SOURCES = tuple(P["sources"])
VAL_STARTS = tuple(int(t) for t in np.rint(np.linspace(2, 435, 32)).astype(int))
assert OFFSETS == (1, 4, 8, 16, 32, 64)
assert len(VAL_STARTS) == len(set(VAL_STARTS)) == 32


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs():
    if sha(OLD / "cache/receipt.json") != P["prepared_cache_receipt_sha256"]:
        raise ValueError("prepared cache receipt changed")
    if sha(OLD / "code_v1/manifest.json") != P["old_code_manifest_sha256"]:
        raise ValueError("old scoring code changed")
    if sha(KIN / "manifest.json") != P["kinematic_code_manifest_sha256"]:
        raise ValueError("frozen kinematic code changed")
    for name, digest in json.loads((KIN / "manifest.json").read_text()).items():
        if sha(KIN / name) != digest:
            raise ValueError(f"frozen kinematic file changed: {name}")
    for name, digest in json.loads((OLD / "code_v1/manifest.json").read_text()).items():
        if sha(OLD / "code_v1" / name) != digest:
            raise ValueError(f"frozen scorer file changed: {name}")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"paired study file changed: {name}")
    older = OLD / "history_mean_s123"
    for path, key in ((older / "best_response.pt", "old_selected_checkpoint_sha256"),
                      (older / "selected_frozen.json", "old_selected_frozen_sha256"),
                      (older / "validation_history.json", "old_validation_history_sha256"),
                      (older / "validation/epoch_004/per_network.csv",
                       "old_selected_validation_per_network_sha256"),
                      (older / "validation/epoch_004/source_horizon_summary.csv",
                       "old_selected_validation_summary_sha256")):
        if sha(path) != P[key]:
            raise ValueError(f"frozen old artifact changed: {path}")
    if sha(ROOT / baseline.P["frozen_ae"]) != P["frozen_ae_sha256"]:
        raise ValueError("frozen AE changed")


def warm_start(checkpoint: dict, stats: dict):
    if int(checkpoint["epoch"]) != P["old_selected_epoch"]:
        raise ValueError("old selected epoch changed")
    for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"):
        if not torch.equal(checkpoint["stats"][key], stats[key]):
            raise ValueError(f"old selected statistic changed: {key}")
    old_model = RollingHistoryGraphPropagator(attention=False)
    new_model = KinematicPropagator("delta_long64")
    if set(old_model.state_dict()) != set(new_model.state_dict()):
        raise ValueError("warm-start state keys differ")
    if any(old_model.state_dict()[key].shape != new_model.state_dict()[key].shape
           for key in old_model.state_dict()):
        raise ValueError("warm-start state shapes differ")
    old_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    new_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    old_model.eval()
    new_model.eval()
    window = torch.tensor([[[.1, -.2], [.2, -.1], [.3, .0]]])
    context = torch.zeros((1, 16))
    old_next = baseline.step(old_model, window,
                             (context - stats["context_mean"]) / stats["context_std"],
                             stats, None, None)
    new_next = next_latent(new_model, window, context, stats)
    if not torch.allclose(old_next, new_next, rtol=0, atol=1e-6):
        raise ValueError("warm-start delta map differs")
    return new_model


@torch.no_grad()
def decoded_targets(ae, records):
    """Cache only frozen-AE reconstructions of training/validation latents."""
    targets = []
    for record in records:
        h0 = record["h0"] if "h0" in record else record["record"]["h0"]
        nodes = h0.shape[0]
        pieces = []
        for first in range(0, 500, 32):
            part = record["z"][first:first + 32]
            batch = torch.arange(len(part)).repeat_interleave(nodes)
            decoded = ae.decode(part, h0.repeat(len(part), 1), batch)
            pieces.append(decoded.reshape(len(part), nodes, 2).detach())
        targets.append(torch.cat(pieces, 0))
    return targets


def make_batch(records, target_cache, examples):
    indices = [i for i, _ in examples]
    start = [t for _, t in examples]
    window = torch.stack([records[i]["z"][t - 2:t + 1] for i, t in examples])
    truth = torch.stack([records[i]["z"][t + 1:t + 65] for i, t in examples])
    context = torch.stack([records[i]["context"] for i in indices])
    h0 = [records[i]["h0"] if "h0" in records[i]
          else records[i]["record"]["h0"] for i in indices]
    if window.shape != (len(examples), 3, 2) or truth.shape != (len(examples), 64, 2):
        raise ValueError("invalid 64-step batch shape")
    if any(target_cache[i].shape != (500, len(h), 2) for i, h in zip(indices, h0)):
        raise ValueError("decoded target shape differs from graph")
    return window, truth, context, h0, indices, start, target_cache


def decoder_error(ae, predicted, h0, indices, start, target_cache, offset):
    counts = [len(h) for h in h0]
    batch = torch.repeat_interleave(torch.arange(len(h0)), torch.tensor(counts))
    node_context = torch.cat(h0)
    predicted_nodes = ae.decode(predicted, node_context, batch)
    target_nodes = torch.cat([target_cache[i][t + offset] for i, t in zip(indices, start)])
    if predicted_nodes.shape != target_nodes.shape or predicted_nodes.shape != (sum(counts), 2):
        raise ValueError("standardized decoded target/prediction shape mismatch")
    squared_per_node = (predicted_nodes - target_nodes).square().mean(dim=1)
    sums = torch.zeros(len(counts), dtype=squared_per_node.dtype).index_add(
        0, batch, squared_per_node)
    return (sums / torch.tensor(counts, dtype=sums.dtype)).mean()


def losses(model, ae, stats, data, *, include_decoder):
    window, truth, context, h0, indices, start, target_cache = data
    predictions = {}
    first = None
    for offset in range(1, 65):
        following = next_latent(model, window, context, stats)
        if offset == 1:
            first = ((following - truth[:, 0]) / stats["dz_std"]).square().mean()
        if offset in OFFSETS:
            predictions[offset] = following
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    latent = torch.stack([
        ((predictions[offset] - truth[:, offset - 1]) / stats["dz_std"]).square().mean()
        for offset in OFFSETS]).mean()
    decoder = (torch.stack([
        decoder_error(ae, predictions[offset], h0, indices, start, target_cache, offset)
        for offset in OFFSETS]).mean() if include_decoder else None)
    return first, latent, decoder, predictions[64]


@torch.no_grad()
def validation_diagnostics(model, ae, stats, val, target_cache):
    model.eval()
    by_source = {}
    for source in SOURCES:
        examples = [(i, t) for i, row in enumerate(val) if row["source"] == source
                    for t in VAL_STARTS]
        sums = {key: 0.0 for key in ("one_step_latent", "six_offset_latent", "six_offset_decoder")}
        for first in range(0, len(examples), 16):
            part = examples[first:first + 16]
            one, latent, decoded, _ = losses(
                model, ae, stats, make_batch(val, target_cache, part), include_decoder=True)
            for key, value in zip(sums, (one, latent, decoded)):
                sums[key] += float(value) * len(part)
        by_source[source] = {key: value / len(examples) for key, value in sums.items()}
    return {"by_source": by_source,
            "equal_source": {key: float(np.mean([by_source[s][key] for s in SOURCES]))
                             for key in by_source[SOURCES[0]]}}


def compare_frozen_epoch_zero(folder: Path):
    reference = pd.read_csv(OLD / "history_mean_s123/validation/epoch_004/per_network.csv")
    current = pd.read_csv(folder / "validation/epoch_000/per_network.csv")
    keys = ["source", "trajectory_id", "horizon"]
    paired = current.merge(reference, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
    if len(paired) != len(current) or len(paired) != len(reference):
        raise ValueError("epoch0 validation network/horizon rows differ")
    maximum = 0.0
    for column in ("true_p_ratio", "pred_p_ratio", "true_axial_span", "pred_axial_span",
                   "true_transverse_span", "pred_transverse_span"):
        a = paired[f"{column}_new"].to_numpy(float)
        b = paired[f"{column}_old"].to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise ValueError(f"epoch0 validity differs: {column}")
        maximum = max(maximum, float(np.nanmax(np.abs(a - b))))
    if maximum > 1e-5:
        raise ValueError(f"epoch0 physical response changed: max difference {maximum}")
    return maximum


def run(arm: str):
    if arm not in P["arms"]:
        raise ValueError("arm outside frozen protocol")
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    verify_inputs()
    train, val, base_stats, prepared = baseline.load_prepared()
    checkpoint = torch.load(OLD / "history_mean_s123/best_response.pt",
                            map_location="cpu", weights_only=False)
    model = warm_start(checkpoint, base_stats)
    initial_state_sha256 = baseline.state_hash(model.state_dict())
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    stats = checkpoint["stats"]
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    seed_everything(P["seed"])
    train_targets = decoded_targets(ae, train)
    val_targets = decoded_targets(ae, val)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    examples = [(i, t) for i in range(len(train)) for t in range(2, 436)]
    folder = OUT / f"{arm}_s123"
    folder.mkdir(parents=True, exist_ok=False)
    baseline.M.dump(folder / "recipe.json", {
        "arm": arm, "seed": 123, "job_id": os.environ["PBS_JOBID"],
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "old_selected_checkpoint_sha256": P["old_selected_checkpoint_sha256"],
        "old_selected_epoch": P["old_selected_epoch"],
        "initial_state_sha256": initial_state_sha256,
        "parameter_count": parameter_count,
        "prepared_cache_sha256": prepared["files_sha256"],
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "training_order_seed": P["seed"],
        "training_starts": [2, 435], "training_batch_graphs": 16,
        "offsets": list(OFFSETS), "validation_starts": list(VAL_STARTS),
        "response_selection_only": True, "final_test_used": False})
    history, checks = [], []
    best_score = best_epoch = first_eligible = last_improvement = None
    steps = 0
    order_hash = hashlib.sha256()

    def check(epoch):
        nonlocal best_score, best_epoch, first_eligible, last_improvement
        diagnostics = validation_diagnostics(model, ae, stats, val, val_targets)
        response = kinematic_fit.response_check(
            model, val, stats, ae, norm, folder, epoch, steps)
        response["diagnostics"] = diagnostics
        response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
        if epoch == 0:
            response["epoch0_old_validation_max_abs_difference"] = compare_frozen_epoch_zero(folder)
            if not response["eligible"]:
                raise ValueError("old checkpoint lost full-validity validation eligibility")
            if abs(response["score"] - P["old_selected_validation_equal_source_h200_r2"]) > 1e-5:
                raise ValueError("epoch0 old selected score changed")
        if response["eligible"]:
            if first_eligible is None:
                first_eligible = epoch
            if best_score is None or response["score"] > best_score + 1e-4:
                best_score, best_epoch, last_improvement = response["score"], epoch, epoch
                torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                            "stats": stats, "epoch": epoch, "optimizer_steps": steps,
                            "criterion": "validation_h200_equal_source_p_ratio_r2_full40_each",
                            "value": best_score}, folder / "best_response.pt")
        if first_eligible is not None:
            scheduler.step(response["score"] if response["eligible"] else -1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        checks.append(response)
        baseline.M.dump(folder / "validation_history.json", checks)
        return response

    initial = check(0)
    if not initial["eligible"] or initial["epoch0_old_validation_max_abs_difference"] > 1e-5:
        raise ValueError("warm-start baseline failed validation gate")
    history.append({"epoch": 0, "optimizer_steps": 0, "train_loss": None,
                    "epoch_training_order_sha256": None,
                    "selected_validation_score": best_score})
    stopped = False
    for epoch in range(1, P["maximum_epochs"] + 1):
        random.shuffle(examples)
        epoch_order = hashlib.sha256()
        for i, t in examples:
            item_bytes = i.to_bytes(2, "little") + t.to_bytes(2, "little")
            epoch_order.update(item_bytes)
            order_hash.update(item_bytes)
        model.train()
        total = 0.0
        for first in range(0, len(examples), P["training_batch_graphs"]):
            part = examples[first:first + P["training_batch_graphs"]]
            tick = time.monotonic() if steps == 0 else None
            data = make_batch(train, train_targets, part)
            one, latent, decoded, final_pred = losses(
                model, ae, stats, data, include_decoder=arm == "decoder_metric")
            loss = latent if arm == "latent_metric" else decoded
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite training loss")
            if steps == 0:
                probe = torch.autograd.grad(loss, final_pred, retain_graph=True)[0]
                if not bool(torch.isfinite(probe).all()) or float(probe.norm()) <= 0:
                    raise FloatingPointError("no finite decoder/latent input gradient")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                        error_if_nonfinite=True)
            if any(parameter.grad is not None for parameter in ae.parameters()):
                raise RuntimeError("frozen AE received parameter gradients")
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
            if steps == 1:
                baseline.M.dump(folder / "first_batch_resource.json", {
                    "loss": float(loss.detach()), "one_step_latent": float(one.detach()),
                    "six_offset_latent": float(latent.detach()),
                    "six_offset_decoder": float(decoded.detach()) if decoded is not None else None,
                    "grad_norm_before_clip": float(grad_norm),
                    "input_gradient_norm": float(probe.norm()),
                    "input_gradient_through_frozen_ae": arm == "decoder_metric",
                    "frozen_ae_parameter_gradients_none": True,
                    "target_shapes_verified": True,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "wall_seconds": time.monotonic() - tick, "batch_graphs": len(part)})
        result = check(epoch) if epoch % 2 == 0 else None
        history.append({"epoch": epoch, "optimizer_steps": steps,
                        "train_loss": total / len(examples),
                        "epoch_training_order_sha256": epoch_order.hexdigest(),
                        "selected_validation_score": best_score,
                        "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        print(arm, epoch, steps, best_score, flush=True)
        if result is not None and first_eligible is not None and epoch - last_improvement >= 20:
            stopped = True
            break
    torch.save({"model_state_dict": model.state_dict(), "stats": stats,
                "epoch": epoch, "optimizer_steps": steps,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict()}, folder / "last.pt")
    selected_path = folder / "best_response.pt"
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    replay = KinematicPropagator("delta_long64")
    replay.load_state_dict(selected["model_state_dict"], strict=True)
    if selected["epoch"] != best_epoch or abs(selected["value"] - best_score) > 1e-12:
        raise ValueError("selected checkpoint epoch/score mismatch")
    completed_path = folder / "fit_completed.json"
    baseline.M.dump(completed_path, {
        "status": "completed", "arm": arm, "seed": 123, "job_id": os.environ["PBS_JOBID"],
        "selected_epoch": best_epoch, "selected_validation_score": best_score,
        "initial_state_sha256": initial_state_sha256,
        "parameter_count": parameter_count,
        "last_epoch": epoch, "optimizer_steps": steps,
        "early_stopped": stopped, "budget_limited": epoch == P["maximum_epochs"] and not stopped,
        "training_order_sha256": order_hash.hexdigest(),
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "best_response_sha256": sha(selected_path),
        "last_sha256": sha(folder / "last.pt"),
        "wall_seconds": time.monotonic() - started,
        "test_response_used": False})
    baseline.M.dump(folder / "selected_frozen.json", {
        "status": "frozen_before_any_held_out_evaluation",
        "job_id": os.environ["PBS_JOBID"], "arm": arm, "seed": 123,
        "selected_epoch": best_epoch, "selected_validation_score": best_score,
        "selected_checkpoint_sha256": sha(selected_path),
        "fit_completed_sha256": sha(completed_path),
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "strict_state_load_verified": True, "test_response_used": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=P["arms"])
    run(parser.parse_args().arm)
