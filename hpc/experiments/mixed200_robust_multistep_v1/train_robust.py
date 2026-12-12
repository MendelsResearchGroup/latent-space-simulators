"""Warm-started fixed-H192 attention-GRU fit with frozen radial robust loss."""
from __future__ import annotations

import argparse
import csv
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
OLD_CODE = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
sys.path.insert(0, str(OLD_CODE))
import run as baseline
MULTI_CODE = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
spec = importlib.util.spec_from_file_location("frozen_matched_multistep_fit", MULTI_CODE / "fit.py")
if spec is None or spec.loader is None:
    raise ImportError("Frozen matched multistep fit unavailable")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_robust_multistep_v1"
P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
DELTA = P["delta"]


def radial_pseudo_huber(raw_per_window: torch.Tensor) -> torch.Tensor:
    if raw_per_window.ndim != 1:
        raise ValueError("Expected one nonnegative raw MSE per window")
    return 2 * raw_per_window / (torch.sqrt(1 + raw_per_window / DELTA**2) + 1)


def training_losses(model, data, stats):
    _, truth, _, _, _ = data
    error = (F.unroll(model, data, stats, 192, truncated=True) - truth) / stats["dz_std"]
    raw_per_window = error.square().mean(dim=(1, 2))
    return radial_pseudo_huber(raw_per_window).mean(), raw_per_window.mean()


def audit_delta() -> None:
    audit = ROOT / "notebooks/results/mixed200_training_loss_audit_v1"
    paths = ((audit / "per_window.csv", "audit_per_window_sha256"),
             (audit / "completed.json", "audit_completed_sha256"),
             (audit / "code_v1/manifest.json", "audit_code_manifest_sha256"))
    for path, key in paths:
        if baseline.M.sha(path) != P[key]:
            raise ValueError(f"Train-only delta evidence changed: {path}")
    receipt = json.loads((audit / "completed.json").read_text())
    if receipt["status"] != "completed" or not receipt["training_only"] or \
            receipt["validation_or_test_loaded"] or receipt["rows_per_seed"] != 1200:
        raise ValueError("Train-only audit receipt invalid")
    with (audit / "per_window.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2400 or any(float(row["raw192_mse"]) < 0 for row in rows):
        raise ValueError("Train-only delta sample changed")
    delta = float(np.quantile(np.sqrt([float(row["raw192_mse"]) for row in rows]),
                              .75, method="linear"))
    if delta != DELTA:
        raise ValueError("Frozen robust delta differs from train-only quantile")


def main(arm: str, seed: int) -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if arm not in P["arms"] or seed not in P["seeds"]:
        raise ValueError("Arm/seed outside frozen protocol")
    if F.OLD_CODE != OLD_CODE or F.P["fixed_horizon"] != P["training_horizon"] or \
            F.P["training_batch_graphs"] != P["training_batch_graphs"] or \
            F.HVAL != P["validation_diagnostic_horizon"] or \
            F.SOURCES != SOURCES or \
            F.VAL_STARTS != tuple(P["validation_diagnostic_starts"]):
        raise ValueError("Frozen matched helper constants differ from robust recipe")
    audit_delta()
    train, val, stats, cache = baseline.load_prepared()
    if baseline.M.sha(baseline.OUT / "cache/receipt.json") != P["prepared_cache_receipt_sha256"] or \
            baseline.M.sha(OLD_CODE / "manifest.json") != P["old_code_manifest_sha256"] or \
            baseline.M.sha(ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1/manifest.json") != P["matched_multistep_code_manifest_sha256"] or \
            baseline.M.sha(ROOT / baseline.P["frozen_ae"]) != P["frozen_ae_sha256"]:
        raise ValueError("Frozen cache/code/AE hash mismatch")
    warm_meta = P["warm_checkpoints"][str(seed)]
    warm_path = ROOT / warm_meta["path"]
    old_frozen = json.loads((warm_path.parent / "selected_frozen.json").read_text())
    if baseline.M.sha(warm_path) != warm_meta["sha256"] or \
            old_frozen["selected_checkpoint_sha256"] != warm_meta["sha256"] or \
            old_frozen["selected_epoch"] != warm_meta["selected_epoch"]:
        raise ValueError("Seed-matched selected warm checkpoint mismatch")
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"):
        if not torch.equal(stats[key], warm["stats"][key]):
            raise ValueError(f"Warm training statistic mismatch: {key}")
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    F.seed_everything(seed)
    model = F.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(warm["model_state_dict"], strict=True)
    initial_state_sha = baseline.state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=6,
        threshold=1e-4, threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    recipe = {"arm": arm, "seed": seed, "job_id": os.environ["PBS_JOBID"],
        "protocol_sha256": baseline.M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": baseline.M.sha(CODE / "manifest.json"),
        "old_code_manifest_sha256": P["old_code_manifest_sha256"],
        "prepared_cache_receipt_sha256": P["prepared_cache_receipt_sha256"],
        "cache_sha256": cache["files_sha256"], "frozen_ae_sha256": P["frozen_ae_sha256"],
        "matched_multistep_code_manifest_sha256": P["matched_multistep_code_manifest_sha256"],
        "audit_per_window_sha256": P["audit_per_window_sha256"],
        "audit_completed_sha256": P["audit_completed_sha256"],
        "audit_code_manifest_sha256": P["audit_code_manifest_sha256"],
        "robust_delta": DELTA, "robust_loss": P["loss"],
        "warm_checkpoint_sha256": warm_meta["sha256"], "warm_selected_epoch": warm_meta["selected_epoch"],
        "initial_state_sha256": initial_state_sha,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "external_latent_dim": 2, "internal_gru_state_dim": 64,
        "train_ids": [0, 59], "validation_ids": [60, 99],
        "observed_frames": [0, 1, 2],
        "training_starts": [2, 307], "training_examples": len(F.training_examples(train, 192)),
        "validation_diagnostic_starts": list(F.VAL_STARTS),
        "response_in_validation_selection_only": True, "final_test_used": False}
    json.dumps(recipe)
    baseline.M.dump(folder / "recipe.json", recipe)
    examples_by_horizon = {h: F.training_examples(train, h) for h in (16,64,192)}
    if {h: len(values) for h,values in examples_by_horizon.items()} != {16:57840,64:52080,192:36720} or \
            P["training_examples"] != 36720 or P["training_horizon"] != 192:
        raise ValueError("Predeclared training window counts changed")
    history, checks = [], []
    best_score = best_epoch = last_improvement = None
    first_eligible = None
    steps = 0
    epoch_order_digests = []

    def check(epoch: int):
        nonlocal best_score, best_epoch, last_improvement, first_eligible
        state = F.validate_state(model, val, stats)
        response = baseline.response_check(epoch, steps, model, val, stats, ae, norm, folder)
        response["state_losses"] = state
        summary = pd.read_csv(folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv")
        h200 = summary[summary.horizon.eq(200)].set_index("source")
        response["h200"] = {s: {"r2": float(h200.loc[s, "p_ratio_r2"]),
                                   "valid": int(h200.loc[s, "valid"]),
                                   "total": int(h200.loc[s, "total"])} for s in SOURCES}
        response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
        if epoch == 0:
            F.assert_epoch0_parity(folder, seed, response)
        if response["eligible"]:
            if first_eligible is None:
                first_eligible = epoch
            if best_score is None or response["score"] > best_score + 1e-4:
                best_score, best_epoch, last_improvement = response["score"], epoch, epoch
                baseline.save_checkpoint(folder / "best_response.pt", model, stats, epoch, steps,
                    "validation_h200_equal_source_p_ratio_r2_full40_each", best_score)
        scheduler.step(response["score"] if response["eligible"] else -1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        checks.append(response)
        baseline.M.dump(folder / "validation_history.json", checks)
        return state

    state = check(0)
    history.append({"epoch": 0, "horizon": 0, "optimizer_steps": 0,
                    "train_robust_objective": None, "train_raw_mse": None,
                    "val_one_step_raw": state["one_step_raw"],
                    "val_raw192": state["raw192"],
                    "lr": optimizer.param_groups[0]["lr"], "epoch_training_order_sha256": None})
    stopped = False
    for epoch in range(1, P["maximum_epochs"]+1):
        stage_h = 192
        examples = examples_by_horizon[stage_h]
        random.shuffle(examples)
        epoch_digest = hashlib.sha256()
        for i, t in examples:
            epoch_digest.update(i.to_bytes(2, "little"))
            epoch_digest.update(t.to_bytes(2, "little"))
        model.train()
        robust_total = raw_total = 0.0
        for start in range(0, len(examples), P["training_batch_graphs"]):
            piece = examples[start:start+P["training_batch_graphs"]]
            tick = time.monotonic() if steps == 0 else None
            objective, raw = training_losses(model, F.make_batch(train, piece, stage_h, train=True), stats)
            if not bool(torch.isfinite(objective)) or not bool(torch.isfinite(raw)):
                raise FloatingPointError("Nonfinite robust/raw training loss")
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            robust_total += float(objective.detach()) * len(piece)
            raw_total += float(raw.detach()) * len(piece)
            if steps == 1:
                baseline.M.dump(folder / "first_batch_resource.json", {
                    "robust_objective": float(objective.detach()), "raw_mse": float(raw.detach()),
                    "grad_norm_before_clip": float(grad_norm),
                    "ae_gradients_none": all(p.grad is None for p in ae.parameters()),
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "wall_seconds": time.monotonic()-tick, "batch_graphs": len(piece),
                    "free_rollout_steps": stage_h})
        state = check(epoch) if epoch % 2 == 0 else None
        history.append({"epoch": epoch, "horizon": stage_h, "optimizer_steps": steps,
            "train_robust_objective": robust_total/len(examples),
            "train_raw_mse": raw_total/len(examples),
            "val_one_step_raw": state["one_step_raw"] if state else None,
            "val_raw192": state["raw192"] if state else None,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_training_order_sha256": epoch_digest.hexdigest()})
        epoch_order_digests.append(epoch_digest.hexdigest())
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        # A killed PBS job can restart from the last fully completed epoch.
        # Store all schedule/order/RNG state; the recovery branch is introduced
        # only if an interruption actually occurs.
        recovery = {"completed_epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "stats": stats,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "examples_by_horizon": examples_by_horizon,
            "epoch_order_digests": epoch_order_digests,
            "best_score": best_score, "best_epoch": best_epoch,
            "last_improvement": last_improvement, "first_eligible": first_eligible,
            "optimizer_steps": steps,
            "training_history_sha256": baseline.M.sha(folder / "training_history.csv"),
            "validation_history_sha256": baseline.M.sha(folder / "validation_history.json"),
            "best_response_sha256": baseline.M.sha(folder / "best_response.pt")}
        recovery_tmp = folder / "recovery_epoch.pt.tmp"
        torch.save(recovery, recovery_tmp)
        os.replace(recovery_tmp, folder / "recovery_epoch.pt")
        print(arm, seed, epoch, stage_h, steps, best_score, flush=True)
        if epoch % 2 == 0 and epoch - last_improvement >= 30:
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
        "budget_limited": epoch == P["maximum_epochs"] and not stopped,
        "initial_state_sha256": initial_state_sha,
        "training_order_sha256": hashlib.sha256(
            "".join(epoch_order_digests).encode()).hexdigest(),
        "recovery_epoch_sha256": baseline.M.sha(folder / "recovery_epoch.pt"),
        "validation_history_sha256": baseline.M.sha(folder / "validation_history.json"),
        "last_sha256": baseline.M.sha(folder / "last.pt"),
        "wall_seconds": time.monotonic()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if best_score is not None:
        completed["best_response_sha256"] = baseline.M.sha(folder / "best_response.pt")
    baseline.M.dump(folder / "fit_completed.json", completed)
    if best_score is None:
        raise RuntimeError("No eligible validation checkpoint")
    chosen = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
    if chosen["epoch"] != best_epoch or chosen["value"] != best_score:
        raise ValueError("Selected checkpoint metadata mismatch")
    model.load_state_dict(chosen["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    if baseline.M.sha(folder / "best_response.pt") != completed["best_response_sha256"]:
        raise ValueError("Selected checkpoint changed")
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
    parser.add_argument("arm", choices=P["arms"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    main(args.arm, args.seed)
