#!/usr/bin/env python3
"""Matched AE20 one-step latent propagator and frozen physical evaluation.

This module deliberately owns the response-informed propagator selection only.
The AE is frozen before entry, validation responses select the propagator, and
held-out IDs are not loaded until the selected-propagator receipt is durable.
"""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import directional_side_indices_from_box
from lss.graph import clone_graph
from lss.dynamics.propagator import DeltaLatentDynamicsMLP
from lss.dynamics.training import decode_latent_to_graph

from hpc.experiments.paper_jepa_lowt_rollout_v1 import core as C
from hpc.experiments.paper_jepa_lowt_v1.one import frozen_evaluator


SEED = 123
STUDY = "twenty"
FRAMES = 500
TRANSITIONS = 499
BATCH = 32
MAX_EPOCHS = 200
PATIENCE_EPOCHS = 20
IMPROVEMENT = 1e-4
DEVICE_BATCH = 64


def _folder() -> Path:
    return C.selected_folder(STUDY, SEED) / "propagator"


def _source(sim) -> str:
    value = str(sim[0].source_name)
    if value not in C.SOURCES:
        raise ValueError(f"Undeclared source {value}")
    return value


def _identity(sim) -> tuple[str, int]:
    return _source(sim), int(sim[0].source_sim_id)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


@torch.no_grad()
def cache_latents(ae, norm, simulations, *, batch_size: int = DEVICE_BATCH) -> dict:
    """Encode every observed frame and static mean-reference context in batches."""
    if any(len(sim) != FRAMES for sim in simulations):
        raise ValueError("The matched propagator requires exactly 500 frames per simulation")
    h0, edges = C.SPATIAL.prepared(ae, norm, simulations)
    latent_parts = []
    for first in range(0, len(simulations), batch_size):
        indices = list(range(first, min(first + batch_size, len(simulations))))
        time_parts = []
        for frame in range(FRAMES):
            rows = [(index, frame) for index in indices]
            time_parts.append(C.SPATIAL.unmasked_latents_many(
                ae, norm, simulations, h0, rows).detach().cpu())
        latent_parts.append(torch.stack(time_parts, dim=1))
    z = torch.cat(latent_parts, dim=0).contiguous()
    context = torch.stack([value.mean(0) for value in h0]).detach().cpu().contiguous()
    if z.shape != (len(simulations), FRAMES, 2):
        raise ValueError(f"Latent cache shape changed: {tuple(z.shape)}")
    if context.shape != (len(simulations), 16):
        raise ValueError(f"Static context shape changed: {tuple(context.shape)}")
    if not torch.isfinite(z).all() or not torch.isfinite(context).all():
        raise ValueError("Nonfinite latent/context cache")
    return {
        "z": z, "context": context,
        "identity": [_identity(sim) for sim in simulations],
        "nodes": [len(sim[0].x) for sim in simulations],
    }


def fit_train_stats(cache: dict) -> dict[str, torch.Tensor]:
    """Original transition-weighted population moments, using training only."""
    z = cache["z"][:, :-1].reshape(-1, 2)
    dz = (cache["z"][:, 1:] - cache["z"][:, :-1]).reshape(-1, 2)
    context = cache["context"][:, None, :].expand(-1, TRANSITIONS, -1).reshape(-1, 16)
    stats = {}
    for name, values in (("z", z), ("dz", dz), ("context", context)):
        stats[f"{name}_mean"] = values.mean(0, keepdim=True)
        stats[f"{name}_std"] = values.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    expected = {"z_mean": (1, 2), "z_std": (1, 2), "dz_mean": (1, 2),
                "dz_std": (1, 2), "context_mean": (1, 16), "context_std": (1, 16)}
    if {key: tuple(value.shape) for key, value in stats.items()} != expected:
        raise ValueError("Propagator statistic shapes changed")
    if not all(torch.isfinite(value).all() for value in stats.values()):
        raise ValueError("Nonfinite training statistic")
    return stats


def _to(stats: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in stats.items()}


def _normalized_inputs(cache: dict, stats: dict, device):
    z = cache["z"].to(device)
    context = cache["context"].to(device)
    return ((z - stats["z_mean"]) / stats["z_std"],
            (z[:, 1:] - z[:, :-1] - stats["dz_mean"]) / stats["dz_std"],
            (context - stats["context_mean"]) / stats["context_std"])


def _shuffled_batches(cache: dict):
    """Reproduce the original shuffled batches and within-batch source means."""
    rows = [(i, t) for i in range(len(cache["identity"])) for t in range(TRANSITIONS)]
    random.shuffle(rows)
    for first in range(0, len(rows), BATCH):
        batch = rows[first:first + BATCH]
        yield {source: [row for row in batch if cache["identity"][row[0]][0] == source]
               for source in C.SOURCES}


def train_epoch(model, optimizer, cache: dict, stats: dict, device) -> dict:
    """Train normalized one-step dz MSE with the original equal-source formula."""
    model.train()
    z, dz, context = _normalized_inputs(cache, stats, device)
    sums = {source: 0.0 for source in C.SOURCES}
    counts = {source: 0 for source in C.SOURCES}
    total, batches = 0.0, 0
    for by_source in _shuffled_batches(cache):
        source_losses = []
        for source in C.SOURCES:
            indices = by_source[source]
            if not indices:
                continue
            sim_index = torch.tensor([row[0] for row in indices], device=device)
            frame = torch.tensor([row[1] for row in indices], device=device)
            prediction = model(z[sim_index, frame], context[sim_index])
            loss = (prediction - dz[sim_index, frame]).square().mean(-1).mean()
            source_losses.append(loss)
            sums[source] += float(loss.detach()) * len(indices)
            counts[source] += len(indices)
        loss = torch.stack(source_losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if not math.isfinite(float(norm)):
            raise ValueError("Nonfinite propagator gradient")
        optimizer.step()
        total += float(loss.detach())
        batches += 1
    expected = 20 * TRANSITIONS
    if any(counts[source] != expected for source in C.SOURCES):
        raise ValueError(f"Training transition coverage changed: {counts}")
    return {"loss": total / batches,
            **{f"{source}_loss": sums[source] / counts[source] for source in C.SOURCES},
            "transitions_per_source": expected, "batches": batches}


@torch.no_grad()
def rollout_latents(model, cache: dict, stats: dict, device) -> torch.Tensor:
    """Autonomously advance from observed frame zero; no future cache access."""
    model.eval()
    z = cache["z"][:, 0].to(device)
    context = (cache["context"].to(device) - stats["context_mean"]) / stats["context_std"]
    result = [z.detach().cpu()]
    for _ in range(TRANSITIONS):
        z_norm = (z - stats["z_mean"]) / stats["z_std"]
        dz_norm = model(z_norm, context)
        z = z + dz_norm * stats["dz_std"] + stats["dz_mean"]
        result.append(z.detach().cpu())
    output = torch.stack(result, dim=1)
    if output.shape != (len(cache["identity"]), FRAMES, 2):
        raise ValueError("Autonomous latent rollout shape changed")
    return output


@torch.no_grad()
def validation_one_step_losses(model, cache: dict, stats: dict, device) -> dict:
    """Report normalized-dz and raw next-state MSE beside rollout response."""
    model.eval()
    z, target_dz, context = _normalized_inputs(cache, stats, device)
    by_source = {}
    for source in C.SOURCES:
        simulation_indices = [i for i, ident in enumerate(cache["identity"]) if ident[0] == source]
        if len(simulation_indices) != 20:
            raise ValueError(f"Validation source count changed: {source}")
        normalized_sse = raw_sse = 0.0
        elements = 0
        for first in range(0, len(simulation_indices) * TRANSITIONS, 2048):
            flat = torch.arange(first, min(first + 2048, len(simulation_indices) * TRANSITIONS), device=device)
            local_sim = torch.div(flat, TRANSITIONS, rounding_mode="floor")
            frame = flat.remainder(TRANSITIONS)
            sim_index = torch.tensor(simulation_indices, device=device)[local_sim]
            prediction = model(z[sim_index, frame], context[sim_index])
            target = target_dz[sim_index, frame]
            normalized_sse += float((prediction - target).square().sum())
            current = z[sim_index, frame] * stats["z_std"] + stats["z_mean"]
            pred_next = current + prediction * stats["dz_std"] + stats["dz_mean"]
            true_next = current + target * stats["dz_std"] + stats["dz_mean"]
            raw_sse += float((pred_next - true_next).square().sum())
            elements += 2 * len(flat)
        by_source[source] = {"normalized_dz_mse": normalized_sse / elements,
                             "raw_next_z_mse": raw_sse / elements,
                             "transitions": len(simulation_indices) * TRANSITIONS}
    return {
        "equal_source_normalized_dz_mse": float(np.mean([
            by_source[source]["normalized_dz_mse"] for source in C.SOURCES])),
        "equal_source_raw_next_z_mse": float(np.mean([
            by_source[source]["raw_next_z_mse"] for source in C.SOURCES])),
        "source": by_source,
    }


@torch.no_grad()
def decode_many(ae, norm, simulations, h0, z: torch.Tensor) -> list:
    """Decode a batch using only each simulation's frame-zero static reference."""
    device = next(ae.parameters()).device
    z = z.to(device)
    if z.shape != (len(simulations), 2):
        raise ValueError("Batched decoder expected one 2D latent per simulation")
    node_counts = [len(sim[0].x) for sim in simulations]
    static = torch.cat(h0)
    graph = torch.cat([torch.full((count,), i, dtype=torch.long, device=device)
                       for i, count in enumerate(node_counts)])
    decoded = ae.decode(z, static, graph)
    decoded = decoded * norm["target_std"].to(device) + norm["target_mean"].to(device)
    pieces = decoded.split(node_counts)
    outputs = []
    for sim, target in zip(simulations, pieces):
        reference = sim[0]
        model_reference = reference.x[:, :2].to(device).float()
        scale = (model_reference.amax(0) - model_reference.amin(0)).clamp_min(1e-6)
        prediction = clone_graph(reference).to(device)
        prediction.x = prediction.x.clone().float()
        prediction.x[:, :2] = model_reference + target[:, :2] * scale
        outputs.append(prediction.cpu())
    return outputs


def _r2(true: list[float], pred: list[float]) -> float:
    true_array, pred_array = np.asarray(true, float), np.asarray(pred, float)
    finite = np.isfinite(true_array) & np.isfinite(pred_array)
    if finite.sum() < 2:
        return math.nan
    values = true_array[finite]
    denominator = float(np.square(values - values.mean()).sum())
    return 1.0 - float(np.square(pred_array[finite] - values).sum()) / denominator if denominator > 0 else math.nan


def _physical_setup(simulations, evaluator):
    setup = []
    for sim in simulations:
        physical_reference, error = evaluator.pref(sim[0])
        if error > 2e-5:
            raise ValueError("Frozen physical inversion parity failed")
        sides = directional_side_indices_from_box(physical_reference, quantile=.10)
        setup.append((physical_reference, sides))
    return setup


def _ratios(graphs, simulations, setup, evaluator) -> list[float]:
    values = []
    for graph, sim, (physical_reference, sides) in zip(graphs, simulations, setup):
        physical = evaluator.physical(graph, sim[0])
        values.append(evaluator.pratio(physical_reference, physical, sides))
    return values


@torch.no_grad()
def validate(model, ae, norm, simulations, cache, stats, evaluator) -> dict:
    """Folded physical endpoint selection plus the all-frame finite-position gate."""
    predicted_z = rollout_latents(model, cache, stats, next(model.parameters()).device)
    h0, _ = C.SPATIAL.prepared(ae, norm, simulations)
    setup = _physical_setup(simulations, evaluator)
    true = _ratios([sim[-1] for sim in simulations], simulations, setup, evaluator)
    predicted = None
    all_finite = torch.isfinite(predicted_z).all().item()
    for frame in range(FRAMES):
        graphs = decode_many(ae, norm, simulations, h0, predicted_z[:, frame])
        all_finite = all_finite and all(torch.isfinite(graph.x[:, :2]).all().item() for graph in graphs)
        if frame == TRANSITIONS:
            predicted = _ratios(graphs, simulations, setup, evaluator)
    rows, source_scores, source_valid = [], {}, {}
    for source in C.SOURCES:
        indices = [i for i, ident in enumerate(cache["identity"]) if ident[0] == source]
        valid = [i for i in indices if math.isfinite(true[i]) and math.isfinite(predicted[i])]
        if len(indices) != 20:
            raise ValueError(f"Validation source cohort changed: {source} {len(indices)}")
        source_valid[source] = len(valid)
        source_scores[source] = _r2([true[i] for i in indices], [predicted[i] for i in indices])
        for i in indices:
            rows.append({"source": source, "trajectory_id": cache["identity"][i][1],
                         "true_p_ratio": true[i], "pred_p_ratio": predicted[i],
                         "valid": math.isfinite(true[i]) and math.isfinite(predicted[i])})
    score = float(np.mean([source_scores[source] for source in C.SOURCES]))
    eligible = bool(all_finite and all(source_valid[source] == 20 for source in C.SOURCES)
                    and math.isfinite(score))
    return {"score": score, "source_r2": source_scores,
            "valid_per_source": source_valid,
            "total_per_source": 20, "all_500_predicted_positions_finite": bool(all_finite),
            "eligible_for_selection": eligible, "rows": rows}


def _write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pd.DataFrame(rows).to_csv(pending, index=False)
    pending.replace(path)


def _json_finite(value):
    """Represent ineligible nonfinite diagnostics explicitly in strict JSON."""
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _recovery_payload(epoch, model, optimizer, stats, history, best, best_epoch,
                      bad_epochs, eligible_seen):
    return {"epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "stats": stats,
            "history": history, "best_score": best, "best_epoch": best_epoch,
            "bad_epochs": bad_epochs, "eligible_seen": eligible_seen,
            "rng_state": _rng_state(),
            "protocol_sha256": C.sha(C.CODE / "protocol.json")}


def fit(ae, norm, receipt, train, validation, train_cache, validation_cache, device):
    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    # Integration tests run immediately before fit and intentionally exercise
    # random model initialization and poisoned future values.  Reset here so
    # the production propagator itself is exactly model seed 123.
    _seed_all(SEED)
    stats_cpu = fit_train_stats(train_cache)
    stats = _to(stats_cpu, device)
    model = DeltaLatentDynamicsMLP(2, 64, context_dim=16, graph_context_dim=16,
                                   context_include_temperature=False,
                                   context_pool_mode="mean").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    recovery = folder / "recovery.pt"
    evaluator = frozen_evaluator()
    if recovery.exists():
        state = torch.load(recovery, map_location=device, weights_only=False)
        if state["protocol_sha256"] != C.sha(C.CODE / "protocol.json"):
            raise ValueError("Recovery protocol changed")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        stats_cpu = state["stats"]
        stats = _to(stats_cpu, device)
        history, best, best_epoch = state["history"], state["best_score"], state["best_epoch"]
        eligible_seen = bool(state["eligible_seen"])
        bad_epochs, start = state["bad_epochs"], int(state["epoch"]) + 1
        _restore_rng(state["rng_state"])
        if (eligible_seen and int(state["epoch"]) % 2 == 0
                and int(state["epoch"]) - int(best_epoch) >= PATIENCE_EPOCHS):
            start = MAX_EPOCHS + 1
    else:
        assessment = validate(model, ae, norm, validation, validation_cache, stats, evaluator)
        assessment["one_step"] = validation_one_step_losses(
            model, validation_cache, stats, device)
        eligible_seen = bool(assessment["eligible_for_selection"])
        best = assessment["score"] if eligible_seen else None
        best_epoch = 0 if eligible_seen else None
        bad_epochs, start = 0, 1
        history = [{"epoch": 0, "validation": _json_finite({
            key: value for key, value in assessment.items() if key != "rows"})}]
        if eligible_seen:
            C.save(folder / "best.pt", {"epoch": 0, "model_state_dict": model.state_dict(),
                                        "stats": stats_cpu, "validation": assessment,
                                        "protocol_sha256": C.sha(C.CODE / "protocol.json")})
        _write_csv(folder / "validation_epoch_000.csv", assessment["rows"])
        C.save(recovery, _recovery_payload(0, model, optimizer, stats_cpu, history,
                                           best, best_epoch, bad_epochs, eligible_seen))
    for epoch in range(start, MAX_EPOCHS + 1):
        training = train_epoch(model, optimizer, train_cache, stats, device)
        row = {"epoch": epoch, "train": training}
        if epoch % 2 == 0:
            assessment = validate(model, ae, norm, validation, validation_cache, stats, evaluator)
            assessment["one_step"] = validation_one_step_losses(
                model, validation_cache, stats, device)
            row["validation"] = _json_finite({
                key: value for key, value in assessment.items() if key != "rows"})
            _write_csv(folder / f"validation_epoch_{epoch:03d}.csv", assessment["rows"])
            if assessment["eligible_for_selection"] and (
                    not eligible_seen or assessment["score"] > best + IMPROVEMENT):
                eligible_seen = True
                best, best_epoch, bad_epochs = assessment["score"], epoch, 0
                C.save(folder / "best.pt", {"epoch": epoch,
                    "model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats_cpu,
                    "validation": assessment,
                    "protocol_sha256": C.sha(C.CODE / "protocol.json")})
            elif eligible_seen:
                bad_epochs = epoch - best_epoch
        history.append(row)
        C.dump(folder / "history.json", history)
        C.save(recovery, _recovery_payload(epoch, model, optimizer, stats_cpu, history,
                                           best, best_epoch, bad_epochs, eligible_seen))
        best_text = "none" if best is None else f"{best:.8g}"
        print(f"propagator epoch={epoch} best={best_text} best_epoch={best_epoch}", flush=True)
        if (epoch % 2 == 0 and eligible_seen
                and epoch - best_epoch >= PATIENCE_EPOCHS):
            break
    if not eligible_seen or not (folder / "best.pt").exists():
        raise RuntimeError("No propagator checkpoint passed the predeclared validation eligibility gate")
    best_state = torch.load(folder / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"], strict=True)
    selected = folder / "selected_propagator.pt"
    C.save(selected, best_state)
    selection = {
        "status": "selected_propagator_frozen_before_heldout_open",
        "selected_epoch": int(best_state["epoch"]), "selected_score": float(best_state["validation"]["score"]),
        "selected_propagator_sha256": C.sha(selected), "ae_selected_sha256": receipt["selected_ae_sha256"],
        "protocol_sha256": C.sha(C.CODE / "protocol.json"), "response_informed_selection": True,
        "selection_split": "validation_ids_20_39", "heldout_opened": False,
        "source_r2": best_state["validation"]["source_r2"],
        "valid_per_source": best_state["validation"]["valid_per_source"],
        "total_per_source": best_state["validation"]["total_per_source"],
        "all_500_predicted_positions_finite": best_state["validation"]["all_500_predicted_positions_finite"],
        "max_epochs": MAX_EPOCHS, "patience_epochs": PATIENCE_EPOCHS,
        "absolute_improvement": IMPROVEMENT, "earliest_ties": True,
    }
    C.dump(folder / "prop_selected_frozen.json", selection)
    return model, _to(best_state["stats"], device), selection


@torch.no_grad()
def evaluate_heldout(model, ae, norm, heldout, cache, stats, selection, evaluator):
    """Write separate AE-reconstruction and autonomous physical response evidence."""
    if selection["heldout_opened"] or selection["status"] != "selected_propagator_frozen_before_heldout_open":
        raise ValueError("Heldout boundary receipt is invalid")
    folder = _folder()
    predicted_z = rollout_latents(model, cache, stats, next(model.parameters()).device)
    observed_z = cache["z"]
    h0, _ = C.SPATIAL.prepared(ae, norm, heldout)
    setup = _physical_setup(heldout, evaluator)
    rows, latent_rows = [], []
    for frame in range(FRAMES):
        truth_graphs = [sim[frame] for sim in heldout]
        true_ratio = _ratios(truth_graphs, heldout, setup, evaluator)
        recon_graphs = decode_many(ae, norm, heldout, h0, observed_z[:, frame])
        rollout_graphs = decode_many(ae, norm, heldout, h0, predicted_z[:, frame])
        for mode, graphs, latents in (("ae_reconstruction", recon_graphs, observed_z[:, frame]),
                                      ("autonomous_delta_mlp", rollout_graphs, predicted_z[:, frame])):
            pred_ratio = _ratios(graphs, heldout, setup, evaluator)
            for i, (graph, latent) in enumerate(zip(graphs, latents)):
                finite = bool(torch.isfinite(graph.x[:, :2]).all())
                rows.append({"mode": mode, "source": cache["identity"][i][0],
                    "trajectory_id": cache["identity"][i][1], "frame": frame,
                    "true_p_ratio": true_ratio[i], "pred_p_ratio": pred_ratio[i],
                    "p_ratio_valid": finite and math.isfinite(true_ratio[i]) and math.isfinite(pred_ratio[i]),
                    "positions_finite": finite, "z0": float(latent[0]), "z1": float(latent[1])})
        for i in range(len(heldout)):
            latent_rows.append({"source": cache["identity"][i][0],
                "trajectory_id": cache["identity"][i][1], "frame": frame,
                "ae_z0": float(observed_z[i, frame, 0]), "ae_z1": float(observed_z[i, frame, 1]),
                "rollout_z0": float(predicted_z[i, frame, 0]),
                "rollout_z1": float(predicted_z[i, frame, 1])})
    table = pd.DataFrame(rows)
    summaries = []
    for (mode, source, frame), part in table.groupby(["mode", "source", "frame"], sort=True):
        valid = part.p_ratio_valid.to_numpy(bool)
        valid_part = part.loc[valid]
        summaries.append({"mode": mode, "source": source, "frame": int(frame),
            "p_ratio_r2": _r2(valid_part.true_p_ratio.tolist(), valid_part.pred_p_ratio.tolist()),
            "valid": int(valid.sum()), "total": int(len(part)),
            "all_positions_finite": bool(part.positions_finite.all()), "seed": SEED})
    _write_csv(folder / "heldout_per_network.csv", rows)
    _write_csv(folder / "heldout_raw_latents.csv", latent_rows)
    _write_csv(folder / "heldout_source_horizon_summary.csv", summaries)
    endpoint = [row for row in summaries if row["frame"] == TRANSITIONS]
    if len(endpoint) != 2 * len(C.SOURCES) or any(row["total"] != 80 for row in endpoint):
        raise ValueError("Heldout endpoint cohort total changed")
    completed = dict(selection)
    completed.update({"status": "completed", "heldout_opened": True,
        "heldout_ids": [40, 119], "heldout_per_network_sha256": C.sha(folder / "heldout_per_network.csv"),
        "heldout_raw_latents_sha256": C.sha(folder / "heldout_raw_latents.csv"),
        "heldout_summary_sha256": C.sha(folder / "heldout_source_horizon_summary.csv"),
        "host": platform.node(), "environment": sys.executable, "torch": torch.__version__,
        "seed_count": 1, "seed_sd_reported": False})
    C.dump(folder / "completed.json", completed)
    return completed


def _load_frozen_propagator(device, receipt):
    folder = _folder()
    selection = json.loads((folder / "prop_selected_frozen.json").read_text())
    if selection["status"] != "selected_propagator_frozen_before_heldout_open":
        raise ValueError("Frozen propagator selection receipt has wrong status")
    if selection["protocol_sha256"] != C.sha(C.CODE / "protocol.json"):
        raise ValueError("Frozen propagator protocol changed")
    if selection["ae_selected_sha256"] != receipt["selected_ae_sha256"]:
        raise ValueError("Frozen propagator AE dependency changed")
    path = folder / "selected_propagator.pt"
    C.checked(path, selection["selected_propagator_sha256"])
    state = torch.load(path, map_location=device, weights_only=False)
    if int(state["epoch"]) != int(selection["selected_epoch"]):
        raise ValueError("Frozen propagator selected epoch changed")
    model = DeltaLatentDynamicsMLP(2, 64, context_dim=16, graph_context_dim=16,
                                   context_include_temperature=False,
                                   context_pool_mode="mean").to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, _to(state["stats"], device), selection


@torch.no_grad()
def integration_tests(ae, norm, train, train_cache, evaluator) -> dict:
    """Genuine data-backed parity, statistic, and autonomy-boundary tests."""
    stats = fit_train_stats(train_cache)
    z_rows = train_cache["z"][:, :-1].reshape(-1, 2)
    dz_rows = (train_cache["z"][:, 1:] - train_cache["z"][:, :-1]).reshape(-1, 2)
    assert torch.equal(stats["z_mean"], z_rows.mean(0, keepdim=True))
    assert torch.equal(stats["dz_std"], dz_rows.std(0, keepdim=True, unbiased=False).clamp_min(1e-6))
    subset = train[:2]
    h0, _ = C.SPATIAL.prepared(ae, norm, subset)
    latents = train_cache["z"][:2, 17]
    batch = decode_many(ae, norm, subset, h0, latents)
    class FrameZeroOnly:
        def __init__(self, reference):
            self.reference = reference
        def __len__(self):
            return FRAMES
        def __getitem__(self, index):
            if index != 0:
                raise AssertionError("Autonomous decoder read a future observed frame")
            return self.reference
    guarded_sims = [FrameZeroOnly(sim[0]) for sim in subset]
    guarded_batch = decode_many(ae, norm, guarded_sims, h0, latents)
    static_decode_error = max(float((left.x[:, :2] - right.x[:, :2]).abs().max())
                              for left, right in zip(batch, guarded_batch))
    if static_decode_error != 0:
        raise ValueError("Static-only autonomous decode changed under future-frame guard")
    scalar = [decode_latent_to_graph(ae, sim, z.to(next(ae.parameters()).device), 17,
        pos_dim=2, ae_target_mode="normalized_delta", normalizers=norm,
        device=next(ae.parameters()).device) for sim, z in zip(subset, latents)]
    decode_error = max(float((left.x[:, :2] - right.x[:, :2]).abs().max())
                       for left, right in zip(batch, scalar))
    if decode_error > 2e-6:
        raise ValueError(f"Batched decoder parity failed: {decode_error}")
    setup = _physical_setup(subset, evaluator)
    ours = _ratios(batch, subset, setup, evaluator)
    frozen = [evaluator.pratio(pref, evaluator.physical(graph, sim[0]), sides)
              for graph, sim, (pref, sides) in zip(batch, subset, setup)]
    metric_error = max(abs(left - right) for left, right in zip(ours, frozen))
    model = DeltaLatentDynamicsMLP(2, 64, context_dim=16, graph_context_dim=16).to(next(ae.parameters()).device)
    device_stats = _to(stats, next(model.parameters()).device)
    baseline = rollout_latents(model, train_cache, device_stats, next(model.parameters()).device)
    poisoned = dict(train_cache)
    poisoned["z"] = train_cache["z"].clone()
    poisoned["z"][:, 1:] = torch.randn_like(poisoned["z"][:, 1:]) * 1e9
    guarded = rollout_latents(model, poisoned, device_stats, next(model.parameters()).device)
    if not torch.equal(baseline, guarded):
        raise ValueError("Autonomous rollout accessed future observed frames")
    return {"train_stat_shapes": {key: list(value.shape) for key, value in stats.items()},
            "population_sd_exact": True, "batched_decode_max_abs_error": decode_error,
            "frozen_physical_metric_max_abs_error": metric_error,
            "static_decoder_future_guard_max_abs_error": static_decode_error,
            "future_frame_poison_guard": True}


def run() -> dict:
    """Train, freeze, then evaluate the matched seed-123 propagator."""
    completed_path = _folder() / "completed.json"
    if completed_path.exists():
        completed = json.loads(completed_path.read_text())
        if completed.get("status") != "completed":
            raise ValueError("Malformed propagator completion receipt")
        for key, name in (("heldout_per_network_sha256", "heldout_per_network.csv"),
                          ("heldout_raw_latents_sha256", "heldout_raw_latents.csv"),
                          ("heldout_summary_sha256", "heldout_source_horizon_summary.csv")):
            C.checked(_folder() / name, completed[key])
        C.checked(_folder() / "selected_propagator.pt",
                  completed["selected_propagator_sha256"])
        return completed
    if not torch.cuda.is_available():
        raise RuntimeError("The declared propagator run requires serialized GPU execution")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _seed_all(SEED)
    device = torch.device("cuda")
    ae, norm, receipt = C.load_selected(STUDY, SEED, device=device)
    if (_folder() / "prop_selected_frozen.json").exists():
        model, stats, selection = _load_frozen_propagator(device, receipt)
        heldout = C.load_split(STUDY, "heldout")
        heldout_cache = cache_latents(ae, norm, heldout)
        return evaluate_heldout(model, ae, norm, heldout, heldout_cache, stats,
                                selection, frozen_evaluator())
    C.dump(_folder() / "prop_recipe.json", {
        "seed": SEED, "model": "DeltaLatentDynamicsMLP", "latent_dim": 2,
        "hidden_size": 64, "context_dim": 16, "graph_context_dim": 16,
        "context_pool": "mean", "temperature_context": False, "source_context": False,
        "objective": "one_step_normalized_dz_mse", "source_reduction": "equal_within_batch",
        "transitions_per_simulation": TRANSITIONS, "batch_size": BATCH,
        "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 1e-5,
        "gradient_clip": 1.0, "validation_every_epochs": 2,
        "selection": "equal-source mean folded physical endpoint p-ratio R2 at horizon499",
        "absolute_improvement": IMPROVEMENT, "earliest_ties": True,
        "patience_epochs": PATIENCE_EPOCHS, "max_epochs": MAX_EPOCHS,
        "ae_selected_sha256": receipt["selected_ae_sha256"],
        "protocol_sha256": C.sha(C.CODE / "protocol.json"),
        "script_sha256": C.sha(Path(__file__)),
    })
    train, validation = C.load_split(STUDY, "train"), C.load_split(STUDY, "validation")
    train_cache, validation_cache = cache_latents(ae, norm, train), cache_latents(ae, norm, validation)
    tests = integration_tests(ae, norm, train, train_cache, frozen_evaluator())
    C.dump(_folder() / "integration_tests.json", tests)
    model, stats, selection = fit(ae, norm, receipt, train, validation,
                                  train_cache, validation_cache, device)
    # This is the first read of heldout IDs; the selected receipt already exists.
    heldout = C.load_split(STUDY, "heldout")
    heldout_cache = cache_latents(ae, norm, heldout)
    return evaluate_heldout(model, ae, norm, heldout, heldout_cache, stats,
                            selection, frozen_evaluator())


if __name__ == "__main__":
    raise SystemExit("propagate.run() is called by the parent trainer after the AE is frozen")
