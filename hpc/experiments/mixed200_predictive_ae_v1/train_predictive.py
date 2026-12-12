"""Matched 2D predictive-AE experiment; one arm and order seed per fit."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate as E  # Pinned AE-validation evaluator and physical scorer.
import run as S       # Pinned AE source-gradient train-only raw loader.


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
PREDICTIVE_PATH = Path(os.environ["LSS_PREDICTIVE_MODULE"]).resolve()
spec = importlib.util.spec_from_file_location(
    "lss.dynamics.predictive_autoencoder", PREDICTIVE_PATH)
if spec is None or spec.loader is None:
    raise ValueError("Frozen predictive module unavailable")
predictive = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = predictive
spec.loader.exec_module(predictive)
expand_warm_ae = predictive.expand_warm_ae
make_first_order_propagator = predictive.make_first_order_propagator
pack_history = predictive.pack_history
rollout_latents = predictive.rollout_latents
joint_losses = predictive.joint_losses
route_gradients = predictive.route_gradients
SOURCES = tuple(P["sources"])
HORIZONS = tuple(P["validation_horizons"])
RESULTS = ROOT / "notebooks/results/mixed200_predictive_ae_v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_torch(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".pending")
    torch.save(value, temp)
    temp.replace(path)


def verify_inputs():
    hashes = {}
    for label, item in P["frozen_inputs"].items():
        actual = sha(ROOT / item["path"])
        if actual != item["sha256"]:
            raise ValueError(f"Frozen input changed: {label}")
        hashes[label] = actual
    if Path(E.__file__).resolve() != ROOT / P["frozen_inputs"]["evaluator"]["path"] or \
       Path(S.__file__).resolve() != ROOT / P["frozen_inputs"]["source_loader"]["path"]:
        raise ValueError("Wrong frozen evaluator/raw loader imported")
    if sha(PREDICTIVE_PATH) != P["predictive_module_sha256"]:
        raise ValueError("Frozen predictive module changed")
    from lss import data as repository_data
    from lss.dynamics import canonical, autoencoder, propagator, simulation
    actual_modules = {"repository_data_loader": repository_data,
                      "canonical": canonical, "autoencoder": autoencoder,
                      "propagator": propagator, "simulation": simulation}
    for label, module in actual_modules.items():
        item = P["frozen_inputs"][label]
        if Path(module.__file__).resolve() != ROOT / item["path"]:
            raise ValueError(f"Wrong frozen package module imported: {label}")
    manifest = json.loads((ROOT / P["frozen_inputs"]["raw_manifest"]["path"]).read_text())
    if manifest["status"] != "complete" or set(manifest["datasets"]) != set(SOURCES) or \
            any(len(manifest["datasets"][source]["records"]) != 200 for source in SOURCES):
        raise ValueError("Pinned raw manifest schema changed")
    return manifest, hashes


def encode_history_times(ae, norm, sim, target, times):
    parts = []
    for start in range(0, len(times), 32):
        indices = times[start:start + 32]
        z, _, _ = pack_history(ae, norm, [sim], [target], [(0, t) for t in indices])
        parts.append(z)
    return torch.cat(parts)


def complete_finite_path(positions: torch.Tensor) -> bool:
    if positions.ndim != 3 or positions.shape[0] != 201 or positions.shape[-1] != 2:
        raise ValueError("Expected complete 201-frame two-coordinate position path")
    return bool(torch.isfinite(positions).all())


@torch.no_grad()
def validate(ae, prop, norm, stats, simulations, targets, baseline_rows,
             folder: Path, epoch: int):
    ae.eval()
    prop.eval()
    paths = {"ae_reconstruction": [], "autonomous_rollout": []}
    losses = {mode: {source: [] for source in SOURCES} for mode in paths}
    finite_paths = {mode: {source: 0 for source in SOURCES} for mode in paths}
    for sim, target in zip(simulations, targets):
        record = E.M.prepare_record(sim)
        record["positions"] = record["positions"][:201]
        record["h0"] = E.L.static_reference(ae, norm, sim)
        z_all = encode_history_times(ae, norm, sim, target, list(range(201)))
        reconstruction = E.L.decode_many(ae, norm, record, z_all)
        # Autonomous branch encodes only the actual observed prefix 0,1,2.
        z_prefix = encode_history_times(ae, norm, sim, target, [0, 1, 2])
        if not torch.allclose(z_all[:3], z_prefix, atol=2e-6, rtol=0):
            raise ValueError("Prefix encoding depends on future observations")
        context = prop.context_projection(record["h0"])
        predicted = rollout_latents(prop, stats, z_prefix[2:3], context, 198)[:, 0]
        decoded = E.L.decode_many(ae, norm, record, predicted)
        autonomous = torch.cat([record["positions"][:3], decoded], dim=0)
        if tuple(autonomous.shape) != tuple(record["positions"].shape):
            raise ValueError("Autonomous physical path shape mismatch")
        truth = E.M.physical_truth(record)
        for mode, positions in (("ae_reconstruction", reconstruction),
                                ("autonomous_rollout", autonomous)):
            finite_paths[mode][record["source"]] += int(complete_finite_path(positions))
            scale = (record["positions"][0].amax(0) -
                     record["positions"][0].amin(0)).clamp_min(1e-6)
            standardized = ((positions - record["positions"]) /
                            scale / norm["target_std"]).square().mean(-1)
            losses[mode][record["source"]].append(float(standardized.mean()))
            paths[mode].append((record, truth, E.M.physical_xy(record, positions)))
    reports = {}
    for mode, items in paths.items():
        rows, summary = E.score_physical_paths(items, HORIZONS)
        E.check_truth(rows, baseline_rows)
        row_path = folder / f"validation_epoch_{epoch:03d}_{mode}_per_network.csv"
        summary_path = folder / f"validation_epoch_{epoch:03d}_{mode}_source_horizon.csv"
        rows.to_csv(row_path, index=False)
        summary.to_csv(summary_path, index=False)
        source_scores, counts = {}, {}
        for source in SOURCES:
            row = summary[(summary.source == source) & (summary.horizon == 200)].iloc[0]
            sub = rows[(rows.source == source) & (rows.horizon == 200)]
            if len(sub) != 40 or set(sub.trajectory_id) != set(range(60, 100)):
                raise ValueError("Validation h200 identities changed")
            score = float(row.p_ratio_r2)
            source_scores[source] = score if math.isfinite(score) else None
            counts[source] = {"true_valid": int(row.true_valid),
                              "pred_valid": int(sub.pred_valid.astype(bool).sum()),
                              "valid": int(row.valid), "total": int(row.total)}
        reports[mode] = {
            "h200_r2": source_scores, "h200_counts": counts,
            "standardized_position_mse": {
                s: (float(np.mean(v)) if len(v) == 40 and
                    all(math.isfinite(value) for value in v) else None)
                for s, v in losses[mode].items()},
            "standardized_position_mse_finite_counts": {
                s: {"finite": sum(math.isfinite(value) for value in v),
                    "total": len(v)} for s, v in losses[mode].items()},
            "complete_finite_position_paths": {
                s: {"finite": finite_paths[mode][s], "total": len(losses[mode][s])}
                for s in SOURCES},
            "per_network_sha256": sha(row_path),
            "source_horizon_sha256": sha(summary_path)}
    rollout = reports["autonomous_rollout"]
    eligible = all(rollout["h200_counts"][s] ==
                   {"true_valid": 40, "pred_valid": 40, "valid": 40, "total": 40}
                   and rollout["h200_r2"][s] is not None
                   and rollout["complete_finite_position_paths"][s] ==
                   {"finite": 40, "total": 40} for s in SOURCES)
    report = {"epoch": epoch, "eligible": eligible,
              "selection_mean_h200_r2": (float(np.mean(list(rollout["h200_r2"].values())))
                                         if eligible else None), "modes": reports}
    atomic_json(folder / f"validation_epoch_{epoch:03d}.json", report)
    return report


def checkpoint(ae, prop, norm, stats, arm, seed, epoch, score, validation_sha):
    return {"ae_state_dict": copy.deepcopy(ae.state_dict()),
            "propagator_state_dict": copy.deepcopy(prop.state_dict()),
            "normalizers": {k: v.clone() for k, v in norm.items()},
            "latent_statistics": {k: v.clone() if isinstance(v, torch.Tensor) else v
                                  for k, v in stats.items()},
            "arm": arm, "order_seed": seed, "initial_ae_seed": 123,
            "selected_epoch": epoch, "selected_validation_score": score,
            "selected_validation_sha256": validation_sha,
            "response_informed_validation_selection": True,
            "test_response_used": False}


def main(arm: str, seed: int):
    if arm not in P["arms"] or seed not in P["order_seeds"]:
        raise ValueError("Unlisted arm/seed")
    torch.set_num_threads(8)
    began = time.monotonic()
    folder = RESULTS / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fit_completed.json").exists():
        raise FileExistsError("Already completed")
    manifest, frozen_hashes = verify_inputs()
    train, train_hashes = S.load_source_ids(manifest, 0, 59)
    val, val_hashes = S.load_source_ids(manifest, 60, 99)
    if len(train) != 120 or len(val) != 80:
        raise ValueError("Training/validation network count changed")
    atomic_json(folder / "raw_trajectory_hashes.json",
                {"train": train_hashes, "validation": val_hashes})
    train_targets = E.D.C.BASE.target_cache(train, "raw", 499)
    val_targets = E.D.C.BASE.target_cache(val, "raw", 499)
    old_ae, norm = E.D.load_ae(ROOT / P["frozen_inputs"]["warm_ae"]["path"], 2)
    if E.norm_sha(norm) != P["frozen_normalizer_sha256"]:
        raise ValueError("Warm AE normalizer changed")
    ae = expand_warm_ae(old_ae)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    prop = make_first_order_propagator()
    stats = torch.load(ROOT / P["frozen_inputs"]["latent_stats"]["path"],
                       map_location="cpu", weights_only=False)
    if not all(tuple(stats[k].shape) == (2,) for k in
               ("z_mean", "z_std", "dz_mean", "dz_std")):
        raise ValueError("Pinned latent statistic shapes changed")
    for k in ("z_std", "dz_std"):
        if not torch.isfinite(stats[k]).all() or not (stats[k] > 0).all():
            raise ValueError("Invalid frozen latent scaling")
    ae_optimizer = torch.optim.Adam(ae.parameters(), lr=1e-5, weight_decay=1e-5)
    prop_optimizer = torch.optim.Adam(prop.parameters(), lr=1e-4, weight_decay=1e-5)
    baseline_rows = pd.read_csv(ROOT / E.PROTOCOL["frozen_inputs"]["baseline_ae_rows"]["path"])
    recovery = folder / "recovery.pt"
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=False)
        if state["arm"] != arm or state["order_seed"] != seed or \
                state["protocol_sha256"] != sha(HERE / "protocol.json") or \
                state["code_manifest_sha256"] != sha(HERE / "manifest.json") or \
                state["history_sha256"] != sha(folder / "history.json"):
            raise ValueError("Recovery recipe identity changed")
        if state["best_epoch"] is not None:
            path = folder / f"selected_epoch_{state['best_epoch']:03d}.pt"
            if sha(path) != state["selected_checkpoint_sha256"]:
                raise ValueError("Selected checkpoint changed during recovery")
            record_path = folder / f"validation_epoch_{state['best_epoch']:03d}.json"
            if sha(record_path) != state["selected_validation_record_sha256"]:
                raise ValueError("Selected validation record changed during recovery")
        elif state["selected_checkpoint_sha256"] is not None or \
                state["selected_validation_record_sha256"] is not None:
            raise ValueError("Ineligible recovery has a selected artifact")
        ae.load_state_dict(state["ae_state_dict"], strict=True)
        prop.load_state_dict(state["prop_state_dict"], strict=True)
        ae_optimizer.load_state_dict(state["ae_optimizer_state_dict"])
        prop_optimizer.load_state_dict(state["prop_optimizer_state_dict"])
        torch.set_rng_state(state["torch_rng_state"])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        completed_epoch = int(state["completed_epoch"])
        best_epoch, best_score = state["best_epoch"], state["best_score"]
        checks_without_gain, steps, history = (state["checks_without_gain"],
                                               state["optimizer_steps"], state["history"])
    else:
        completed_epoch, best_epoch, best_score = 0, None, None
        checks_without_gain, steps, history = 0, 0, []
        initial = validate(ae, prop, norm, stats, val, val_targets,
                           baseline_rows, folder, 0)
        old = pd.read_csv(ROOT / E.PROTOCOL["frozen_inputs"]["baseline_ae_summary"]["path"])
        for source in SOURCES:
            expected = float(old[(old.source == source) & (old.horizon == 200)].iloc[0].p_ratio_r2)
            got = initial["modes"]["ae_reconstruction"]["h200_r2"][source]
            if got is None or abs(got - expected) > 1e-4:
                raise ValueError(f"Expanded AE epoch0 physical replay changed: {source}")
        if initial["eligible"]:
            best_epoch, best_score = 0, initial["selection_mean_h200_r2"]
            atomic_torch(folder / "selected_epoch_000.pt", checkpoint(
                ae, prop, norm, stats, arm, seed, 0, best_score,
                sha(folder / "validation_epoch_000.json")))
        history.append({"epoch": 0, "validation": initial, "optimizer_steps": 0,
                        "best_epoch": best_epoch, "best_score": best_score})
        atomic_json(folder / "history.json", {"rows": history})
    for epoch in range(completed_epoch + 1, 201):
        if best_epoch is not None and epoch - 1 - best_epoch >= 20:
            break
        ae.train()
        prop.train()
        source_rows = {}
        for src_index, source in enumerate(SOURCES):
            rows = [(i, t) for i in range(src_index * 60, (src_index + 1) * 60)
                    for t in range(490)]
            random.Random(seed * 1000003 + epoch * 2 + src_index).shuffle(rows)
            source_rows[source] = rows
        order_digest = hashlib.sha256()
        for source in SOURCES:
            for i, t in source_rows[source]:
                order_digest.update(i.to_bytes(2, "little") + t.to_bytes(2, "little"))
        total_current = total_future = 0.0
        first_batch = None
        for batch_index in range(1838):
            rows = []
            for source in SOURCES:
                rows.extend(source_rows[source][batch_index * 16:(batch_index + 1) * 16])
            started = time.monotonic() if batch_index == 0 else 0.0
            current, future = joint_losses(ae, prop, norm, stats, train,
                                           train_targets, rows)
            ae_optimizer.zero_grad(set_to_none=True)
            prop_optimizer.zero_grad(set_to_none=True)
            gradient = route_gradients(current, future, ae, prop, arm=arm)
            ae_optimizer.step()
            prop_optimizer.step()
            steps += 1
            total_current += float(current.detach()) * len(rows)
            total_future += float(future.detach()) * len(rows)
            if batch_index == 0:
                first_batch = {"current_loss": float(current.detach()),
                               "future_loss": float(future.detach()),
                               **gradient, "seconds": time.monotonic() - started,
                               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               "graphs_per_source": len(rows) // 2}
        checked = epoch % 2 == 0
        report = validate(ae, prop, norm, stats, val, val_targets,
                          baseline_rows, folder, epoch) if checked else None
        if report is not None and report["eligible"]:
            score = report["selection_mean_h200_r2"]
            if best_epoch is None or score > best_score + 1e-4:
                best_epoch, best_score, checks_without_gain = epoch, score, 0
                atomic_torch(folder / f"selected_epoch_{epoch:03d}.pt", checkpoint(
                    ae, prop, norm, stats, arm, seed, epoch, score,
                    sha(folder / f"validation_epoch_{epoch:03d}.json")))
            else:
                checks_without_gain += 1
        elif report is not None and best_epoch is not None:
            checks_without_gain += 1
        if best_epoch is not None and checks_without_gain >= 6:
            for optimizer in (ae_optimizer, prop_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-6, group["lr"] * .5)
            checks_without_gain = 0
        history.append({"epoch": epoch, "optimizer_steps": steps,
                        "order_sha256": order_digest.hexdigest(),
                        "current_raw_mse": total_current / 58800,
                        "future_raw_mse": total_future / 58800,
                        "first_batch": first_batch,
                        "validation": report, "best_epoch": best_epoch,
                        "best_score": best_score,
                        "ae_lr": ae_optimizer.param_groups[0]["lr"],
                        "prop_lr": prop_optimizer.param_groups[0]["lr"]})
        atomic_json(folder / "history.json", {"rows": history})
        selected_checkpoint_sha = (sha(folder / f"selected_epoch_{best_epoch:03d}.pt")
                                   if best_epoch is not None else None)
        selected_record_sha = (sha(folder / f"validation_epoch_{best_epoch:03d}.json")
                               if best_epoch is not None else None)
        atomic_torch(recovery, {
            "arm": arm, "order_seed": seed, "protocol_sha256": sha(HERE / "protocol.json"),
            "code_manifest_sha256": sha(HERE / "manifest.json"),
            "history_sha256": sha(folder / "history.json"),
            "completed_epoch": epoch, "ae_state_dict": ae.state_dict(),
            "prop_state_dict": prop.state_dict(),
            "ae_optimizer_state_dict": ae_optimizer.state_dict(),
            "prop_optimizer_state_dict": prop_optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "best_epoch": best_epoch, "best_score": best_score,
            "checks_without_gain": checks_without_gain,
            "optimizer_steps": steps, "history": history,
            "selected_checkpoint_sha256": selected_checkpoint_sha,
            "selected_validation_record_sha256": selected_record_sha})
        print("EPOCH", arm, seed, epoch, steps, best_epoch, best_score, flush=True)
    if best_epoch is None:
        if E.norm_sha(norm) != P["frozen_normalizer_sha256"]:
            raise ValueError("Frozen AE normalizer changed before failure receipt")
        atomic_json(folder / "selection_failure.json", {
            "status": "selection_failure", "reason": "no eligible h200 40/40 validation checkpoint",
            "completed_epoch": history[-1]["epoch"], "history_sha256": sha(folder / "history.json"),
            "protocol_sha256": sha(HERE / "protocol.json"),
            "code_manifest_sha256": sha(HERE / "manifest.json"),
            "recovery_sha256": sha(recovery),
            "frozen_normalizer_sha256": E.norm_sha(norm)})
        raise RuntimeError("No eligible checkpoint; explicit selection failure")
    selected_path = folder / f"selected_epoch_{best_epoch:03d}.pt"
    if E.norm_sha(norm) != P["frozen_normalizer_sha256"]:
        raise ValueError("Frozen AE normalizer changed before completion")
    selected_copy = folder / "selected_joint.pt.pending"
    shutil.copyfile(selected_path, selected_copy)
    selected_copy.replace(folder / "selected_joint.pt")
    selected_validation_path = folder / f"validation_epoch_{best_epoch:03d}.json"
    atomic_json(folder / "selected_frozen.json", {
        "selected_epoch": best_epoch, "selected_score": best_score,
        "selected_joint_sha256": sha(folder / "selected_joint.pt"),
        "selected_validation_sha256": sha(selected_validation_path),
        "selected_ae_reconstruction_h200":
            json.loads(selected_validation_path.read_text())["modes"]["ae_reconstruction"]["h200_r2"],
        "selected_autonomous_h200":
            json.loads(selected_validation_path.read_text())["modes"]["autonomous_rollout"]["h200_r2"],
        "test_response_used": False})
    atomic_json(folder / "fit_completed.json", {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "order_seed": seed,
        "completed_epoch": history[-1]["epoch"],
        "termination_reason": ("validation_patience_20" if
            history[-1]["epoch"] - best_epoch >= 20 else "max_200_epochs"),
        "optimizer_steps": steps, "best_epoch": best_epoch,
        "selected_joint_sha256": sha(folder / "selected_joint.pt"),
        "selected_frozen_sha256": sha(folder / "selected_frozen.json"),
        "history_sha256": sha(folder / "history.json"),
        "raw_trajectory_hashes_sha256": sha(folder / "raw_trajectory_hashes.json"),
        "protocol_sha256": sha(HERE / "protocol.json"),
        "code_manifest_sha256": sha(HERE / "manifest.json"),
        "recovery_sha256": sha(recovery),
        "frozen_normalizer_sha256": E.norm_sha(norm),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": time.monotonic() - began,
        "frozen_inputs_sha256": frozen_hashes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=P["arms"])
    parser.add_argument("order_seed", type=int, choices=P["order_seeds"])
    args = parser.parse_args()
    main(args.arm, args.order_seed)
