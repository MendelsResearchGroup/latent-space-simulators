"""Frozen-AE kinematic propagator fits; validation responses select checkpoints."""
from __future__ import annotations

import argparse
import copy
import hashlib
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
OLD_CODE = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
sys.path.insert(0, str(OLD_CODE))
import run as baseline
from lss.dynamics.experiment import seed_everything
from kinematic_propagator import KinematicPropagator, fit_kinematic_stats, next_latent

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_kinematic_prop_v1"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(PROTOCOL["sources"])
HORIZONS = (100, 150, 200)


def batch(records, examples, horizon):
    window = torch.stack([records[i]["z"][t-2:t+1] for i, t in examples])
    truth = torch.stack([records[i]["z"][t+1:t+1+horizon] for i, t in examples])
    context = torch.stack([records[i]["context"] for i, _ in examples])
    return window, truth, context


def losses(model, data, stats):
    window, truth, context = data
    errors = []
    for j in range(truth.shape[1]):
        following = next_latent(model, window, context, stats)
        errors.append(((following - truth[:, j]) / stats["dz_std"]).square().mean())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def validate_state(model, val, stats, horizon):
    model.eval()
    result = {}
    val_starts = tuple(np.rint(np.linspace(2, 499-horizon, 32)).astype(int).tolist())
    for source in SOURCES:
        examples = [(i, t) for i, row in enumerate(val) if row["source"] == source for t in val_starts]
        sums = [0.0, 0.0]
        for first in range(0, len(examples), 64):
            piece = examples[first:first+64]
            values = losses(model, batch(val, piece, horizon), stats)
            for k in range(2):
                sums[k] += float(values[k]) * len(piece)
        result[source] = {"one_step": sums[0]/len(examples), "unroll": sums[1]/len(examples)}
    return {"by_source": result,
            "one_step": float(np.mean([result[s]["one_step"] for s in SOURCES])),
            "unroll": float(np.mean([result[s]["unroll"] for s in SOURCES]))}


@torch.no_grad()
def response_check(model, val, stats, ae, norm, folder, epoch, steps):
    model.eval()
    window = torch.stack([r["z"][:3] for r in val])
    context = torch.stack([r["context"] for r in val])
    future = []
    for _ in range(3, 201):
        following = next_latent(model, window, context, stats)
        future.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    predicted = torch.stack(future, 1)
    paths = []
    for i, item in enumerate(val):
        record = item["record"]
        decoded = baseline.L.decode_many(ae, norm, record, predicted[i])
        positions = torch.cat((record["positions"][:3], decoded), 0)
        truth = baseline.M.physical_truth(record)
        physical = baseline.M.physical_xy(record, positions)
        physical[:3] = truth[:3]
        paths.append((record, truth, physical))
    rows, summary = baseline.score_physical_paths(paths, HORIZONS)
    target = folder / "validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / "per_network.csv", index=False)
    summary.to_csv(target / "source_horizon_summary.csv", index=False)
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "epoch": epoch, "optimizer_steps": steps}, target / "checkpoint.pt")
    h200 = summary[summary.horizon.eq(200)].set_index("source")
    eligible = set(h200.index) == set(SOURCES) and all(
        int(h200.loc[s, "total"]) == 40 and int(h200.loc[s, "true_valid"]) == 40 and
        int(h200.loc[s, "valid"]) == 40 and np.isfinite(h200.loc[s, "p_ratio_r2"])
        for s in SOURCES)
    return {"epoch": epoch, "eligible": bool(eligible),
            "score": float(h200.p_ratio_r2.mean()) if eligible else None,
            "h200": {s: {"r2": float(h200.loc[s, "p_ratio_r2"]),
                           "valid": int(h200.loc[s, "valid"]), "total": int(h200.loc[s, "total"])}
                     for s in SOURCES},
            "per_network_sha256": baseline.M.sha(target / "per_network.csv"),
            "summary_sha256": baseline.M.sha(target / "source_horizon_summary.csv"),
            "checkpoint_sha256": baseline.M.sha(target / "checkpoint.pt")}


def main(arm, seed):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if arm not in PROTOCOL["arms"] or seed not in PROTOCOL["seeds"]:
        raise ValueError("arm/seed outside frozen protocol")
    # The frozen loader verifies the old cache receipt, source IDs, and all three cache hashes.
    train, val, base_stats, prep = baseline.load_prepared()
    if baseline.M.sha(baseline.OUT / "cache/receipt.json") != PROTOCOL["prepared_cache_receipt_sha256"]:
        raise ValueError("prepared cache receipt changed")
    if baseline.M.sha(OLD_CODE / "manifest.json") != PROTOCOL["old_code_manifest_sha256"]:
        raise ValueError("old code manifest changed")
    if baseline.M.sha(ROOT / baseline.P["frozen_ae"]) != baseline.P["frozen_ae_sha256"]:
        raise ValueError("frozen AE hash changed")
    stats = fit_kinematic_stats(train, base_stats)
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    seed_everything(seed)
    model = KinematicPropagator(arm)
    initial_state_sha256 = baseline.state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    horizon = 64 if arm == "delta_long64" else 16
    last_start = 435 if horizon == 64 else 483
    examples = [(i, t) for i in range(len(train)) for t in range(2, last_start+1)]
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    baseline.M.dump(folder / "recipe.json", {
        "arm": arm, "seed": seed, "job_id": os.environ["PBS_JOBID"],
        "protocol_sha256": baseline.M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": baseline.M.sha(CODE / "manifest.json"),
        "old_code_manifest_sha256": baseline.M.sha(OLD_CODE / "manifest.json"),
        "old_cache_receipt_sha256": baseline.M.sha(baseline.OUT / "cache/receipt.json"),
        "cache_sha256": prep["files_sha256"], "frozen_ae_sha256": prep["frozen_ae_sha256"],
        "initial_state_sha256": initial_state_sha256,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_ids": [0, 59], "validation_ids": [60, 99],
        "observed_frames": [0, 1, 2], "training_starts": [2, last_start],
        "validation_starts": [int(t) for t in np.rint(np.linspace(2, last_start, 32)).astype(int)],
        "loss_horizon": horizon,
        "fit_only_statistics": {k: stats[k].tolist() for k in ("a_mean", "a_std", "mean_step_norm")},
        "response_in_validation_selection_only": True, "final_test_used": False})
    history, checks = [], []
    best_score = first_eligible = best_epoch = last_improvement = None
    steps = 0
    ordering = hashlib.sha256()

    def check(epoch):
        nonlocal best_score, first_eligible, best_epoch, last_improvement
        state = validate_state(model, val, stats, horizon)
        if epoch == 0 or epoch % 2 == 0:
            response = response_check(model, val, stats, ae, norm, folder, epoch, steps)
            response["state_losses"] = state
            response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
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
        return state

    state = check(0)
    history.append({"epoch": 0, "optimizer_steps": 0, "train_unroll_loss": None,
                    "val_one_step_loss": state["one_step"], "val_unroll_loss": state["unroll"]})
    stopped = False
    for epoch in range(1, 201):
        random.shuffle(examples)
        for i, t in examples:
            ordering.update(i.to_bytes(2, "little"))
            ordering.update(t.to_bytes(2, "little"))
        model.train()
        total = 0.0
        for first in range(0, len(examples), 64):
            piece = examples[first:first+64]
            tick = time.monotonic() if steps == 0 else None
            _, loss = losses(model, batch(train, piece, horizon), stats)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(piece)
            if steps == 1:
                baseline.M.dump(folder / "first_batch_resource.json", {
                    "loss": float(loss.detach()), "grad_norm_before_clip": float(grad_norm),
                    "ae_gradients_none": all(p.grad is None for p in ae.parameters()),
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "wall_seconds": time.monotonic()-tick, "batch_graphs": len(piece)})
        state = check(epoch)
        history.append({"epoch": epoch, "optimizer_steps": steps,
                        "train_unroll_loss": total/len(examples),
                        "val_one_step_loss": state["one_step"], "val_unroll_loss": state["unroll"],
                        "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        print(arm, seed, epoch, steps, best_score, flush=True)
        if first_eligible is not None and epoch % 2 == 0 and epoch-last_improvement >= 20:
            stopped = True
            break
    torch.save({"model_state_dict": model.state_dict(), "stats": stats,
                "epoch": epoch, "optimizer_steps": steps,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict()}, folder / "last.pt")
    completed = {"status": "completed" if best_score is not None else "selection_failure",
        "job_id": os.environ["PBS_JOBID"], "arm": arm, "seed": seed,
        "first_eligible_epoch": first_eligible, "selected_epoch": best_epoch,
        "selected_validation_score": best_score, "last_epoch": epoch,
        "optimizer_steps": steps, "early_stopped": stopped,
        "budget_limited": epoch == 200 and not stopped,
        "initial_state_sha256": initial_state_sha256,
        "training_order_sha256": ordering.hexdigest(),
        "validation_history_sha256": baseline.M.sha(folder / "validation_history.json"),
        "last_sha256": baseline.M.sha(folder / "last.pt"),
        "wall_seconds": time.monotonic()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if best_score is not None:
        completed["best_response_sha256"] = baseline.M.sha(folder / "best_response.pt")
    baseline.M.dump(folder / "fit_completed.json", completed)
    if best_score is None:
        raise RuntimeError("no validation checkpoint had 40/40 valid p estimates in each source")
    selected_sha = baseline.M.sha(folder / "best_response.pt")
    chosen = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
    if chosen["epoch"] != best_epoch or chosen["value"] != best_score:
        raise ValueError("selected checkpoint metadata mismatch")
    model.load_state_dict(chosen["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    if baseline.M.sha(folder / "best_response.pt") != selected_sha:
        raise ValueError("selected checkpoint changed")
    baseline.M.dump(folder / "selected_frozen.json", {
        "status": "frozen_before_any_new_test", "arm": arm, "seed": seed,
        "job_id": os.environ["PBS_JOBID"], "selected_epoch": best_epoch,
        "selection_validation_h200_mean_r2": best_score,
        "selected_checkpoint_sha256": completed["best_response_sha256"],
        "validation_history_sha256": completed["validation_history_sha256"],
        "fit_completed_sha256": baseline.M.sha(folder / "fit_completed.json"),
        "test_response_used": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=PROTOCOL["arms"])
    parser.add_argument("seed", type=int, choices=PROTOCOL["seeds"])
    args = parser.parse_args()
    main(args.arm, args.seed)
