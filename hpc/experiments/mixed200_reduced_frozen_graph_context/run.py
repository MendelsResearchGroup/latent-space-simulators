"""Paired frozen-AE static-context test with matched 96-input propagators."""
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
import latent as L
from lss.dynamics.propagator import make_latent_propagator

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_frozen_graph_context"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
HORIZONS = (100, 150, 200)
STARTS = tuple(range(1, 492))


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
    for path_key, hash_key in (("prop_frozen_code", "prop_code_manifest_sha256"),
                               ("matched_frozen_code", "matched_code_manifest_sha256"),
                               ("base_frozen_code", "base_code_manifest_sha256")):
        folder = ROOT / PROTOCOL[path_key]
        assert M.sha(folder / "manifest.json") == PROTOCOL[hash_key]
        for name, digest in json.loads((folder / "manifest.json").read_text()).items():
            assert M.sha(folder / name) == digest
    for stem in ("baseline_cache_manifest", "frozen_feature_cache", "ae_reconstruction_summary",
                 "data_manifest", "split"):
        path = (ROOT / PROTOCOL["baseline_cache"] / "cache_manifest.json") if stem == "baseline_cache_manifest" else ROOT / PROTOCOL[stem]
        assert M.sha(path) == PROTOCOL[f"{stem}_sha256"]
    audit = json.loads((ROOT / PROTOCOL["frozen_feature_receipt"]).read_text())
    assert audit["frozen_feature_cache_sha256"] == PROTOCOL["frozen_feature_cache_sha256"]
    assert audit["frozen_ae_sha256"] == PROTOCOL["frozen_ae_sha256"]
    assert audit["development_or_response_labels_used"] is False
    split = json.loads((ROOT / PROTOCOL["split"]).read_text())
    assert split["sources"] == PROTOCOL["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120


def features() -> dict[tuple[str, int], torch.Tensor]:
    rows = torch.load(ROOT / PROTOCOL["frozen_feature_cache"], map_location="cpu", weights_only=False)
    assert len(rows) == 160
    lookup = {}
    for row in rows:
        source, ident = row["source"], int(row["trajectory_id"])
        assert source in PROTOCOL["sources"] and 0 <= ident < 80
        assert row["split"] == ("training" if ident < 60 else "validation")
        feature = row["mean_prepool"].float()
        assert feature.shape == (96,) and bool(torch.isfinite(feature).all())
        key = source, ident
        assert key not in lookup
        lookup[key] = feature
    assert set(lookup) == {(source, ident) for source in PROTOCOL["sources"]
                           for ident in range(80)}
    return lookup


def with_context(items: list[dict], arm: str, lookup: dict) -> list[dict]:
    copied = []
    for item in items:
        key = item["source"], int(item["trajectory_id"])
        if arm == "frame0_prepool96":
            context = lookup[key].clone()
        else:
            old = item["context"]
            assert old.shape == (16,)
            context = torch.cat((old, torch.zeros(80, dtype=old.dtype)))
        assert context.shape == (96,) and bool(torch.isfinite(context).all())
        copied.append({**item, "context": context})
    return copied


@torch.no_grad()
def extract_development_feature(ae, norm: dict, sim: list, expected_z0: torch.Tensor) -> tuple[torch.Tensor, float]:
    captures = []
    def prehook(_module, args):
        assert len(args) == 1
        captures.append(args[0].detach().clone())
    handle = ae.pool.register_forward_pre_hook(prehook)
    try:
        z0 = L.encode_times(ae, norm, sim, [0])[0]
    finally:
        handle.remove()
    assert len(captures) == 1 and captures[0].shape == (len(sim[0].x), 96)
    error = float((z0 - expected_z0).abs().max())
    assert error < 1e-5
    return captures[0].mean(0), error


@torch.no_grad()
def evaluate(folder: Path, arm: str, model, stats: dict, ae, norm: dict,
             manifest: dict, split: dict) -> dict:
    cache = ROOT / PROTOCOL["baseline_cache"]
    receipt = json.loads((cache / "cache_manifest.json").read_text())
    assert M.sha(cache / "development.pt") == receipt["files_sha256"]["development"]
    development = torch.load(cache / "development.pt", map_location="cpu", weights_only=False)
    assert len(development) == 80
    sims = M.development_sims(manifest, split) if arm == "frame0_prepool96" else None
    model.eval(); ae.eval()
    paths, errors = [], []
    for item in development:
        record = item["record"]
        key = item["source"], int(item["trajectory_id"])
        assert key == (record["source"], record["trajectory_id"])
        if sims is None:
            context = torch.cat((item["context"], torch.zeros(80, dtype=item["context"].dtype)))
        else:
            sim = next(sims)
            assert key == (str(sim[0].source_name), int(sim[0].source_sim_id))
            context, error = extract_development_feature(ae, norm, sim, item["z"][0])
            errors.append(error)
        assert context.shape == (96,)
        previous, current = item["z"][0], item["z"][1]
        predicted = []
        for _ in range(2, 201):
            following = P.step(model, 1, stats, previous.unsqueeze(0),
                               current.unsqueeze(0), context.unsqueeze(0)).squeeze(0)
            previous, current = current, following
            predicted.append(following)
        decoded = L.decode_many(ae, norm, record, torch.stack(predicted))
        positions = torch.cat((record["positions"][:2], decoded), dim=0)
        truth = M.physical_truth(record)
        prediction = M.physical_xy(record, positions)
        prediction[:2] = truth[:2]
        paths.append((record, truth, prediction))
    if sims is not None:
        assert len(errors) == 80
        assert next(sims, None) is None
    M.assert_baseline_truth_parity(paths)
    M.HORIZONS = HORIZONS
    M.score_paths(folder / "latent", "latent", paths)
    return {"development_feature_count": len(errors),
            "frame0_latent_cache_parity_max_abs": max(errors) if errors else None}


def main(arm: str) -> None:
    assert arm == PROTOCOL["recovery_arm"]
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    verify_inputs()
    M.seed_everything(123)
    train_old, val_old, receipt = P.load_cache()
    lookup = features()
    split = json.loads((ROOT / PROTOCOL["split"]).read_text())
    for source in PROTOCOL["sources"]:
        assert [r["trajectory_id"] for r in train_old if r["source"] == source] == split["train_ids_by_count"]["20"]
        assert [r["trajectory_id"] for r in val_old if r["source"] == source] == split["validation_ids"]
    train, val = with_context(train_old, arm, lookup), with_context(val_old, arm, lookup)
    assert len(train) == len(val) == 40
    baseline_stats = P.statistics(train_old)
    stats = P.statistics(train)
    for name in ("z_mean", "z_std", "dz_mean", "dz_std"):
        assert torch.equal(stats[name], baseline_stats[name])
    assert stats["fit_start_range"] == [1, 491] and stats["fit_networks"] == 40
    normalization_audit = None
    if arm == "mean_h0_padded96":
        mean_delta = float((stats["context_mean"][:16] - baseline_stats["context_mean"]).abs().max())
        std_delta = float((stats["context_std"][:16] - baseline_stats["context_std"]).abs().max())
        assert mean_delta <= 1e-7 and std_delta <= 1e-7
        assert bool((stats["context_mean"][16:] == 0).all())
        assert bool((stats["context_std"][16:] > 0).all())
        stats["context_mean"] = torch.cat((baseline_stats["context_mean"], torch.zeros(80)))
        stats["context_std"] = torch.cat((baseline_stats["context_std"], torch.ones(80)))
        assert torch.equal(stats["context_mean"][:16], baseline_stats["context_mean"])
        assert torch.equal(stats["context_std"][:16], baseline_stats["context_std"])
        normalization_audit = {"padded_reduction_mean_first16_max_abs": mean_delta,
            "padded_reduction_std_first16_max_abs": std_delta,
            "repair": "exact_old16_train_stats_plus_80_zero_means_and_unit_stds"}
    assert stats["context_mean"].shape == stats["context_std"].shape == (96,)
    ae, norm = M.load_ae()
    ae.eval().requires_grad_(False)
    torch.manual_seed(123)
    model = make_latent_propagator(2, 64, model_type="delta_mlp",
        context_dim=96, graph_context_dim=96, context_pool_mode="mean")
    initial_state_sha256 = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    assert len(rows) == 19640
    random.seed(123)
    order_digest = hashlib.sha256()
    folder = OUT / PROTOCOL["output_subdir"]
    folder.mkdir(parents=True, exist_ok=False)
    M.dump(folder / "recipe.json", {"arm": arm, "seed": 123,
        "job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "frozen_feature_cache_sha256": PROTOCOL["frozen_feature_cache_sha256"],
        "baseline_cache_manifest_sha256": PROTOCOL["baseline_cache_manifest_sha256"],
        "cache_files_sha256": receipt["files_sha256"],
        "train_ids": receipt["train_ids"], "validation_ids": receipt["validation_ids"],
        "development_ids": receipt["development_ids"],
        "initial_state_sha256": initial_state_sha256,
        "normalization_audit": normalization_audit,
        "context_dimension": 96, "training_starts_inclusive": [1, 491],
        "train_passes": 60, "examples_per_pass": len(rows),
        "updates_per_pass": 614, "batch_graphs": 32,
        "checkpoint_rule": "predeclared_terminal_pass59",
        "validation_physical_position_only_diagnostic": True,
        "response_training_or_selection": False, "final_test_used": False})
    history, steps = [], 0
    loss_arm = {"history": 1, "loss_horizon": 8}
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
        assert steps == (epoch + 1) * 614
        physical, source = P.validate(model, 1, stats, val, ae, norm)
        assert np.isfinite(physical) and all(np.isfinite(x) for x in source.values())
        history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_standardized_free_run_mse": total / len(rows),
            "val_autonomous_physical_position_mse_diagnostic_only": physical,
            **{f"val_{name}": value for name, value in source.items()}})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(arm, epoch, steps, physical, flush=True)
    assert steps == 36840 and len(history) == 60
    checkpoint = folder / "terminal.pt"
    torch.save({"model_state_dict": model.state_dict(), "stats": stats,
                "selected_epoch": 59, "optimizer_steps": steps,
                "selection_rule": "predeclared_terminal"}, checkpoint)
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "seed": 123, "selected_epoch": 59,
        "optimizer_steps": steps, "passes": 60, "examples_per_pass": len(rows),
        "initial_state_sha256": initial_state_sha256,
        "training_order_sha256": order_digest.hexdigest(),
        "checkpoint_sha256": M.sha(checkpoint),
        "validation_checks_diagnostic_only": len(history),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val, train_old, val_old, lookup
    manifest = json.loads((ROOT / PROTOCOL["data_manifest"]).read_text())
    evaluation = evaluate(folder, arm, model, stats, ae, norm, manifest, split)
    summary = pd.read_csv(folder / "latent/development/source_horizon_summary.csv")
    assert len(summary) == 2 * len(HORIZONS) and summary.total.eq(40).all()
    M.dump(folder / "ae_reconstruction_reuse.json", {
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "source": PROTOCOL["ae_reconstruction_summary"],
        "summary_sha256": PROTOCOL["ae_reconstruction_summary_sha256"]})
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "seed": 123, "primary": "terminal_pass59",
        "checkpoint_sha256": M.sha(checkpoint),
        "summary_sha256": M.sha(folder / "latent/development/source_horizon_summary.csv"),
        "sources": PROTOCOL["sources"], "development_ids": list(range(80, 120)),
        "primary_horizons": HORIZONS, "evaluation": evaluation,
        "final_test_used": False, "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=PROTOCOL["arms"], required=True)
    main(parser.parse_args().arm)
