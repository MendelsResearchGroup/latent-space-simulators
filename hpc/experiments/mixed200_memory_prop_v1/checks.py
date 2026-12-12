"""Focused cache, recurrence, gradient, and epoch-zero response checks."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import fit
from history_graph_propagator import RollingHistoryGraphPropagator
from memory_propagator import MemoryPropagator, next_latent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    train, val, stats, prep = fit.baseline.load_prepared()
    warm_path = fit.baseline.OUT / "history_mean_s123/best_response.pt"
    if fit.baseline.M.sha(warm_path) != fit.P["warm_checkpoint_sha256"]:
        raise ValueError("warm checkpoint hash changed")
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    old = RollingHistoryGraphPropagator(attention=False)
    old.load_state_dict(warm["model_state_dict"], strict=True)
    old.eval()
    rolling = MemoryPropagator("rolling_reset")
    persistent = MemoryPropagator("persistent_memory")
    for model in (rolling, persistent):
        model.load_state_dict(warm["model_state_dict"], strict=True)
        model.eval()
    window = torch.stack([r["z"][:3] for r in val[:16]])
    context = torch.stack([r["context"] for r in val[:16]])
    old_window, new_window, persistent_window = window.clone(), window.clone(), window.clone()
    hidden = None
    max_roll_difference = max_first_persistent_difference = 0.0
    with torch.no_grad():
        for step in range(20):
            standardized_context = (context - stats["context_mean"]) / stats["context_std"]
            old_next = fit.baseline.step(old, old_window, standardized_context, stats, None, None)
            new_next, _ = next_latent(rolling, new_window, context, None, stats)
            persistent_next, hidden = next_latent(persistent, persistent_window, context, hidden, stats)
            max_roll_difference = max(max_roll_difference, float((old_next-new_next).abs().max()))
            if step == 0:
                max_first_persistent_difference = float((old_next-persistent_next).abs().max())
            old_window = torch.cat((old_window[:, 1:], old_next[:, None]), 1)
            new_window = torch.cat((new_window[:, 1:], new_next[:, None]), 1)
            persistent_window = torch.cat((persistent_window[:, 1:], persistent_next[:, None]), 1)
    if max_roll_difference > 1e-6 or max_first_persistent_difference > 1e-6:
        raise ValueError("warm-start recurrence parity failed")

    data = fit.batch(train, [(i, 2) for i in range(16)])
    first_batch = {}
    for name, model in (("rolling_reset", rolling), ("persistent_memory", persistent)):
        model.zero_grad(set_to_none=True)
        tick = time.monotonic()
        one, total = fit.losses(model, data, stats)
        if not bool(torch.isfinite(one) and torch.isfinite(total)):
            raise FloatingPointError("nonfinite full200 loss")
        total.backward()
        gradients_finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        if not gradients_finite:
            raise FloatingPointError("nonfinite full200 parameter gradients")
        first_batch[name] = {"one_step_loss": float(one.detach()),
                             "unroll200_loss": float(total.detach()),
                             "gradients_finite": gradients_finite,
                             "wall_seconds": time.monotonic()-tick,
                             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

    # Differentiate only the last autonomous output through the hidden state
    # created from all three observed frames; no detach or later truth is used.
    persistent.zero_grad(set_to_none=True)
    window, _, context = data
    following, hidden = next_latent(persistent, window, context, None, stats)
    hidden.retain_grad()
    initial_hidden = hidden
    window = torch.cat((window[:, 1:], following[:, None]), 1)
    for _ in range(1, 200):
        following, hidden = next_latent(persistent, window, context, hidden, stats)
        window = torch.cat((window[:, 1:], following[:, None]), 1)
    following.square().mean().backward()
    hidden_grad = float(initial_hidden.grad.norm()) if initial_hidden.grad is not None else None
    if hidden_grad is None or not np.isfinite(hidden_grad) or hidden_grad <= 0:
        raise ValueError("final output did not backpropagate through carried initial hidden")

    ae, norm = fit.baseline.D.load_ae(fit.ROOT / fit.baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        replay = fit.response_check(rolling, val, stats, ae, norm, folder, 0, 0)
        current = pd.read_csv(folder / "validation/epoch_000/per_network.csv")
    historical = pd.read_csv(fit.baseline.OUT / "history_mean_s123/validation/epoch_004/per_network.csv")
    merged = historical.merge(current, on=["source", "trajectory_id", "horizon"], suffixes=("_old", "_new"), validate="one_to_one")
    if len(merged) != len(historical) or len(merged) != 80*3:
        raise ValueError("validation row set changed")
    differences = []
    for column in ("true_p_ratio", "pred_p_ratio"):
        a = merged[f"{column}_old"].to_numpy(float)
        b = merged[f"{column}_new"].to_numpy(float)
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise ValueError(f"validation {column} validity changed")
        differences.append(float(np.max(np.abs(a[np.isfinite(a)]-b[np.isfinite(b)]))))
    max_p_difference = max(differences)
    if max_p_difference > 1e-5:
        raise ValueError("rolling epoch0 validation physical score parity failed")
    receipt = {"status": "passed", "training_records": len(train), "validation_records": len(val),
        "prepared_cache_sha256": prep["files_sha256"],
        "warm_checkpoint_sha256": sha(warm_path),
        "rolling_20_step_max_raw_z_difference": max_roll_difference,
        "persistent_first_step_max_raw_z_difference": max_first_persistent_difference,
        "first_batch": first_batch,
        "persistent_final_output_initial_hidden_grad_norm": hidden_grad,
        "rolling_epoch0_validation_max_p_difference": max_p_difference,
        "rolling_epoch0_h200": replay["h200"],
        "ae_gradients_none": all(p.grad is None for p in ae.parameters()),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": time.monotonic()-started,
        "test_response_used": False}
    fit.OUT.mkdir(parents=True, exist_ok=True)
    (fit.OUT / "checks_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
