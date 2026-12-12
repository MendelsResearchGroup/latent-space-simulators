"""Three matched terminal-only frozen-AE latent free-run loss horizons."""
from __future__ import annotations

import argparse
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
OUT = ROOT / "notebooks/results/mixed200_reduced_terminal_horizons"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
STARTS = tuple(range(1, 400))
HORIZONS = (100, 150, 200)


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = imported("frozen_prop_focus_runner", ROOT / PROTOCOL["prop_frozen_code"] / "run.py")


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs() -> None:
    assert M.sha(ROOT / PROTOCOL["frozen_ae"]) == PROTOCOL["frozen_ae_sha256"]
    assert M.sha(ROOT / PROTOCOL["prop_frozen_code"] / "manifest.json") == PROTOCOL["prop_code_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["prop_frozen_code"] / "run.py") == PROTOCOL["prop_run_sha256"]
    assert M.sha(ROOT / PROTOCOL["matched_frozen_code"] / "manifest.json") == PROTOCOL["matched_code_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["base_frozen_code"] / "manifest.json") == PROTOCOL["base_code_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["baseline_cache"] / "cache_manifest.json") == PROTOCOL["baseline_cache_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["ae_reconstruction_summary"]) == PROTOCOL["ae_reconstruction_summary_sha256"]
    assert M.sha(ROOT / PROTOCOL["ae_reconstruction_summary"].replace("source_horizon_summary.csv", "per_network_prefix.csv")) == PROTOCOL["ae_reconstruction_prefix_sha256"]
    assert M.sha(ROOT / PROTOCOL["data_manifest"]) == PROTOCOL["data_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["split"]) == PROTOCOL["split_sha256"]
    split = json.loads((ROOT / PROTOCOL["split"]).read_text())
    assert split["sources"] == PROTOCOL["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120


def main(arm: str) -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    verify_inputs()
    seed = int(PROTOCOL["seed"])
    M.seed_everything(seed)
    horizon = int(PROTOCOL["arms"][arm])
    assert horizon in (8, 32, 100) and max(STARTS) + horizon <= 499
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=False)
    train, validation, cache_receipt = P.load_cache()
    ae, norm = M.load_ae()
    stats = P.statistics(train)  # frozen baseline: train-only starts 1..491
    assert stats["fit_start_range"] == [1, 491] and stats["fit_networks"] == 40
    torch.manual_seed(seed)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    initial_state_sha256 = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    assert len(rows) == 15960 and len(rows) // 32 + 1 == 499
    random.seed(seed)
    order_digest = hashlib.sha256()
    M.dump(folder / "recipe.json", {"arm": arm, "loss_horizon": horizon,
        "seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "prop_code_manifest_sha256": PROTOCOL["prop_code_manifest_sha256"],
        "cache_manifest_sha256": PROTOCOL["baseline_cache_manifest_sha256"],
        "cache_files_sha256": cache_receipt["files_sha256"],
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "initial_state_sha256": initial_state_sha256,
        "initialization_note": "explicit_torch_reseed123_before_propagator; not historical_k8_bitexact",
        "training_order_note": "explicit_python_reseed123_before_first_shuffle; identical_across_arms",
        "train_ids": cache_receipt["train_ids"],
        "validation_ids": cache_receipt["validation_ids"],
        "development_ids": cache_receipt["development_ids"],
        "training_starts_inclusive": [1, 399], "train_passes": 60,
        "examples_per_pass": len(rows), "updates_per_pass": 499,
        "batch_graphs": 32, "physical_validation_frames": [50, 100, 200],
        "checkpoint_rule": "terminal_pass59_only",
        "response_training_or_selection": False, "final_test_used": False})
    history = []
    steps = 0
    loss_arm = {"history": 1, "loss_horizon": horizon}
    for epoch in range(60):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, "little"))
            order_digest.update(t.to_bytes(2, "little"))
        model.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            batch = rows[offset:offset + 32]
            loss = P.training_loss(model, loss_arm, stats, train, batch)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(batch)
        assert steps == (epoch + 1) * 499
        physical, source = P.validate(model, 1, stats, validation, ae, norm)
        assert np.isfinite(physical) and all(np.isfinite(value) for value in source.values())
        history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_standardized_free_run_mse": total / len(rows),
            "val_autonomous_physical_position_mse_diagnostic_only": physical,
            **{f"val_{name}": value for name, value in source.items()}})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(arm, epoch, steps, physical, flush=True)
    assert steps == 29940 and len(history) == 60
    checkpoint = folder / "terminal.pt"
    torch.save({"model_state_dict": model.state_dict(), "stats": stats,
                "selected_epoch": 59, "optimizer_steps": steps,
                "selection_rule": "predeclared_terminal",
                "final_diagnostic_physical_validation_mse": history[-1]["val_autonomous_physical_position_mse_diagnostic_only"]},
               checkpoint)
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "loss_horizon": horizon, "seed": seed,
        "checkpoint_rule": "predeclared_terminal_pass59", "selected_epoch": 59,
        "passes": 60, "optimizer_steps": steps, "updates_per_pass": 499,
        "examples_per_pass": len(rows), "training_order_sha256": order_digest.hexdigest(),
        "initial_state_sha256": initial_state_sha256,
        "checkpoint_sha256": M.sha(checkpoint),
        "validation_checks_diagnostic_only": len(history),
        "validation_networks_per_source": 20,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, validation
    M.HORIZONS = HORIZONS
    P.evaluate(folder, model, 1, stats, ae, norm)
    source_summary = folder / "latent/development/source_horizon_summary.csv"
    summary = pd.read_csv(source_summary)
    assert len(summary) == 2 * len(HORIZONS)
    assert set(summary.horizon) == set(HORIZONS)
    assert summary.groupby(["source", "horizon"]).size().eq(1).all()
    assert summary.total.eq(40).all()
    M.dump(folder / "ae_reconstruction_reuse.json", {
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "source": PROTOCOL["ae_reconstruction_summary"],
        "summary_sha256": PROTOCOL["ae_reconstruction_summary_sha256"],
        "per_network_prefix_sha256": PROTOCOL["ae_reconstruction_prefix_sha256"]})
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "loss_horizon": horizon, "seed": seed,
        "checkpoint_rule": "predeclared_terminal_pass59",
        "checkpoint_sha256": M.sha(checkpoint),
        "source_summary_sha256": M.sha(source_summary),
        "development_ids": list(range(80, 120)),
        "sources": PROTOCOL["sources"], "primary_horizons": HORIZONS,
        "final_test_used": False, "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(PROTOCOL["arms"]), required=True)
    main(parser.parse_args().arm)
