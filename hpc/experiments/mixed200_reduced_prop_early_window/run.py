"""Fixed-update early-start h1-k8 propagator pilot with terminal evaluation."""
from __future__ import annotations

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

import common as M
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_prop_early_window"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
ARM = {"history": 1, "loss_horizon": 8}
TOTAL_STEPS = 36840
CHECK_EVERY = 614


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = imported("frozen_h1k8_runner", ROOT / PROTOCOL["prop_frozen_code"] / "run.py")


def state_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    for stem in ("frozen_ae", "historical_prop", "baseline_terminal", "data_manifest", "split"):
        assert M.sha(ROOT / PROTOCOL[stem]) == PROTOCOL[f"{stem}_sha256"]
    assert M.sha(ROOT / PROTOCOL["baseline_cache"] / "cache_manifest.json") == PROTOCOL["baseline_cache_manifest_sha256"]
    folder = OUT / "h1_k8_early_terminal"
    folder.mkdir(parents=True, exist_ok=False)
    train, val, cache_receipt = P.load_cache()
    ae, norm = M.load_ae()
    stats = P.statistics(train)  # Deliberately unchanged: full original train start range 1..491.
    assert stats["fit_start_range"] == [1, 491] and stats["fit_networks"] == 40
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    initial_state_sha256 = state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in range(1, 193)]
    assert len(rows) == 7680 and len(rows) // 32 == 240
    M.dump(folder / "recipe.json", {
        "job_id": os.environ.get("PBS_JOBID"), "seed": 123,
        "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "baseline_terminal_sha256": PROTOCOL["baseline_terminal_sha256"],
        "cache_manifest_sha256": M.sha(ROOT / PROTOCOL["baseline_cache"] / "cache_manifest.json"),
        "cache_files_sha256": cache_receipt["files_sha256"],
        "train_ids": cache_receipt["train_ids"],
        "validation_ids": cache_receipt["validation_ids"],
        "development_ids": cache_receipt["development_ids"],
        "training_starts": [1, 192], "last_training_target_frame": 200,
        "original_normalizer_starts": stats["fit_start_range"],
        "examples_per_pass": len(rows), "batches_per_full_pass": 240,
        "complete_passes": 153, "partial_last_pass_batches": 120,
        "optimizer_steps_expected": TOTAL_STEPS, "batch_size": 32,
        "validation_every_steps": CHECK_EVERY, "validation_checks_expected": 60,
        "initial_model_state_sha256": initial_state_sha256,
        "terminal_only_checkpoint": True, "response_training_or_selection": False,
        "final_test_used": False})
    history = []
    steps = 0
    full_passes = 0
    partial_last_pass_batches = 0
    for pass_index in range(154):
        random.shuffle(rows)
        model.train()
        batches_this_pass = 0
        for start in range(0, len(rows), 32):
            if steps == TOTAL_STEPS:
                break
            part = rows[start:start + 32]
            loss = P.training_loss(model, ARM, stats, train, part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            batches_this_pass += 1
            if steps % CHECK_EVERY == 0:
                position_mse, source_scores = P.validate(model, 1, stats, val, ae, norm)
                assert np.isfinite(position_mse) and all(np.isfinite(v) for v in source_scores.values())
                history.append({"optimizer_steps": steps, "pass_index": pass_index,
                    "batches_in_current_pass": batches_this_pass,
                    "train_standardized_free_run_mse_last_batch": float(loss.detach()),
                    "val_autonomous_physical_position_mse": position_mse,
                    **{f"val_{source}": score for source, score in source_scores.items()}})
                pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
                print("early_window", steps, position_mse, flush=True)
                model.train()
        if batches_this_pass == 240:
            full_passes += 1
        else:
            assert pass_index == 153 and batches_this_pass == 120
            partial_last_pass_batches = batches_this_pass
    assert steps == TOTAL_STEPS and full_passes == 153 and partial_last_pass_batches == 120
    assert len(history) == 60 and history[-1]["optimizer_steps"] == TOTAL_STEPS
    torch.save({"model_state_dict": model.state_dict(), "stats": stats,
        "selected_optimizer_step": TOTAL_STEPS, "completed_full_passes": full_passes,
        "partial_last_pass_batches": partial_last_pass_batches,
        "selection_rule": "predeclared terminal step only"}, folder / "terminal.pt")
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "optimizer_steps": steps, "complete_passes": full_passes,
        "partial_last_pass_batches": partial_last_pass_batches,
        "validation_checks": len(history), "initial_model_state_sha256": initial_state_sha256,
        "terminal_model_state_sha256": state_digest(model),
        "terminal_checkpoint_sha256": M.sha(folder / "terminal.pt"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val
    P.evaluate(folder, model, 1, stats, ae, norm)
    old = ROOT / "notebooks/results/mixed200_reduced_prop_focus/ae_reconstruction/development"
    M.dump(folder / "ae_reconstruction_reuse.json", {
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "source": str(old.relative_to(ROOT)),
        "summary_sha256": M.sha(old / "source_horizon_summary.csv"),
        "per_network_prefix_sha256": M.sha(old / "per_network_prefix.csv")})
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": M.sha(folder / "terminal.pt"),
        "development_ids": list(range(80, 120)), "sources": PROTOCOL["sources"],
        "primary_horizons": [100, 150, 200], "final_test_used": False,
        "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
