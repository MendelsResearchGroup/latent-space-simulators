"""Exact full-200 rerun with terminal weights captured before best reload."""
from __future__ import annotations

import argparse
import copy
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
OUT = ROOT / "notebooks/results/mixed200_reduced_full_rollout_terminal"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = imported("frozen_full200_runner", ROOT / PROTOCOL["frozen_prior_code"] / "run.py")


def equal_weights(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[key], second[key]) for key in first)


def parity_history(arm: str, new: pd.DataFrame) -> dict:
    old_path = ROOT / PROTOCOL["prior_result"] / arm / "history.csv"
    assert M.sha(old_path) == PROTOCOL["prior_history_sha256"][arm]
    old = pd.read_csv(old_path)
    assert list(new.columns) == list(old.columns)
    assert new.shape == old.shape and len(new) == 41
    assert new.epoch.equals(old.epoch) and new.optimizer_steps.equals(old.optimizer_steps)
    differences, within_tolerance = {}, {}
    for name in new.columns.difference(["epoch", "optimizer_steps"]):
        left, right = new[name].to_numpy(float), old[name].to_numpy(float)
        assert np.array_equal(np.isnan(left), np.isnan(right))
        differences[name] = float(np.nanmax(np.abs(left - right)))
        tolerance = 1e-8 if name == "train_mse" else 1e-10
        within_tolerance[name] = differences[name] <= tolerance
    return {"historical_history_sha256": PROTOCOL["prior_history_sha256"][arm],
            "maximum_absolute_difference_by_column": differences,
            "within_tolerance_by_column": within_tolerance,
            "history_rows": len(new)}


def verify_inputs() -> None:
    for stem in ("baseline_ae", "baseline_prop", "data_manifest", "split"):
        assert M.sha(ROOT / PROTOCOL[stem]) == PROTOCOL[f"{stem}_sha256"]
    for path_key, hash_key in (("frozen_prior_code", "frozen_prior_code_manifest_sha256"),
                               ("matched_frozen_code", "matched_code_manifest_sha256"),
                               ("base_frozen_code", "base_code_manifest_sha256")):
        folder = ROOT / PROTOCOL[path_key]
        assert M.sha(folder / "manifest.json") == PROTOCOL[hash_key]
        for name, digest in json.loads((folder / "manifest.json").read_text()).items():
            assert M.sha(folder / name) == digest
    assert M.sha(ROOT / PROTOCOL["frozen_prior_code"] / "run.py") == PROTOCOL["frozen_prior_run_sha256"]
    for arm in PROTOCOL["arms"]:
        folder = ROOT / PROTOCOL["prior_result"] / arm
        assert M.sha(folder / "model.pt") == PROTOCOL["prior_initial_checkpoint_sha256"]
        assert json.loads((folder / "fit_completed.json").read_text())["selected_epoch"] == -1
        for mode, key in (("latent", "prior_initial_rollout_summary_sha256"),
                          ("ae_reconstruction", "prior_initial_ae_reconstruction_summary_sha256")):
            assert M.sha(folder / mode / "development/source_horizon_summary.csv") == PROTOCOL[key]


def save_checkpoint(path: Path, ae, prop, stats: dict, epoch: int, score: float,
                    rule: str) -> None:
    torch.save({"ae_state_dict": copy.deepcopy(ae.state_dict()),
                "prop_state_dict": copy.deepcopy(prop.state_dict()),
                "stats": stats, "selected_epoch": epoch,
                "validation_mse": score, "selection_rule": rule}, path)


def main(arm: str) -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    verify_inputs()
    _, manifest, split, train_sims, val_sims = M.load_inputs()
    ae, norm = M.load_ae()
    joint = arm == "joint_ae"
    ae.requires_grad_(joint)
    bundle = torch.load(ROOT / PROTOCOL["baseline_prop"], map_location="cpu", weights_only=False)
    stats = bundle["stats"]
    assert stats["fit_networks"] == 40 and stats["fit_start_range"] == [1, 491]
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle["model_state_dict"], strict=True)
    groups = [{"params": list(prop.parameters()), "lr": PROTOCOL["train"]["adam_prop_lr"]}]
    if joint:
        groups.append({"params": list(ae.parameters()), "lr": PROTOCOL["train"]["adam_joint_ae_lr"]})
    optimizer = torch.optim.Adam(groups, weight_decay=PROTOCOL["train"]["weight_decay"])
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=False)
    gradient_check = R.check_gradients(ae, prop, norm, stats, train_sims, joint)
    M.dump(folder / "gradient_check.json", gradient_check)
    assert gradient_check["peak_rss_kib"] < 16 * 1024 * 1024
    M.dump(folder / "recipe.json", {"arm": arm, "job_id": os.environ.get("PBS_JOBID"),
        "seed": 123, "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "frozen_prior_code_manifest_sha256": PROTOCOL["frozen_prior_code_manifest_sha256"],
        "baseline_ae_sha256": PROTOCOL["baseline_ae_sha256"],
        "baseline_prop_sha256": PROTOCOL["baseline_prop_sha256"],
        "data_manifest_sha256": PROTOCOL["data_manifest_sha256"],
        "split_sha256": PROTOCOL["split_sha256"],
        "train_ids": split["train_ids_by_count"]["20"],
        "validation_ids": split["validation_ids"],
        "development_ids": split["development_ids"],
        "primary_checkpoint": "predeclared_terminal_pass200",
        "diagnostic_checkpoint": "original_position_validation_selected",
        "response_training_or_selection": False, "final_test_used": False})
    best, source = R.validate(ae, prop, norm, stats, val_sims)
    assert np.isfinite(best)
    selected_path = folder / "physical_selected_diagnostic.pt"
    save_checkpoint(selected_path, ae, prop, stats, -1, best, "original_physical_validation")
    history = [{"epoch": -1, "optimizer_steps": 0, "train_mse": float("nan"),
                "val_autonomous_physical_position_mse": best,
                **{f"val_{key}": value for key, value in source.items()}}]
    steps = 0
    order = list(range(40))
    for epoch in range(1, PROTOCOL["train"]["passes"] + 1):
        random.shuffle(order)
        ae.train(); prop.train()
        total = 0.0
        for offset in range(0, 40, 8):
            loss = R.train_batch(ae, prop, norm, stats, train_sims, order[offset:offset + 8])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]],
                1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) / 5
        if epoch % 5 == 0:
            score, source = R.validate(ae, prop, norm, stats, val_sims)
            assert np.isfinite(score)
            history.append({"epoch": epoch, "optimizer_steps": steps, "train_mse": total,
                "val_autonomous_physical_position_mse": score,
                **{f"val_{key}": value for key, value in source.items()}})
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            print(arm, epoch, score, flush=True)
            if score < best * (1 - 1e-6):
                best = score
                save_checkpoint(selected_path, ae, prop, stats, epoch, score,
                                "original_physical_validation")
    assert steps == 1000 and len(history) == 41
    terminal_path = folder / "terminal.pt"
    save_checkpoint(terminal_path, ae, prop, stats, 200, history[-1]["val_autonomous_physical_position_mse"],
                    "predeclared_terminal")
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    historical = torch.load(ROOT / PROTOCOL["prior_result"] / arm / "model.pt",
                            map_location="cpu", weights_only=False)
    exact_ae = equal_weights(selected["ae_state_dict"], historical["ae_state_dict"])
    exact_prop = equal_weights(selected["prop_state_dict"], historical["prop_state_dict"])
    parity = parity_history(arm, pd.DataFrame(history))
    parity.update({"selected_epoch": selected["selected_epoch"], "selected_ae_tensors_bitexact": exact_ae,
                   "selected_prop_tensors_bitexact": exact_prop,
                   "historical_initial_checkpoint_sha256": PROTOCOL["prior_initial_checkpoint_sha256"]})
    M.dump(folder / "historical_parity.json", parity)
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "terminal_epoch": 200, "optimizer_steps": steps, "passes": 200,
        "primary_checkpoint_sha256": M.sha(terminal_path),
        "diagnostic_selected_checkpoint_sha256": M.sha(selected_path),
        "diagnostic_selected_epoch": selected["selected_epoch"],
        "initial_val_physical_mse": history[0]["val_autonomous_physical_position_mse"],
        "terminal_val_physical_mse": history[-1]["val_autonomous_physical_position_mse"],
        "history_parity": parity,
        "fit_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims
    primary = folder / "terminal"
    primary.mkdir()
    R.evaluate(ae, prop, norm, stats, manifest, split, primary)
    prior = ROOT / PROTOCOL["prior_result"] / arm
    M.dump(folder / "historical_initial_reference.json", {
        "historical_checkpoint_sha256": PROTOCOL["prior_initial_checkpoint_sha256"],
        "new_selected_matches_historical_initial": selected["selected_epoch"] == -1 and exact_ae and exact_prop,
        "historical_latent_summary": str((prior / "latent/development/source_horizon_summary.csv").relative_to(ROOT)),
        "historical_latent_summary_sha256": PROTOCOL["prior_initial_rollout_summary_sha256"],
        "historical_ae_summary": str((prior / "ae_reconstruction/development/source_horizon_summary.csv").relative_to(ROOT)),
        "historical_ae_summary_sha256": PROTOCOL["prior_initial_ae_reconstruction_summary_sha256"]})
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "primary": "terminal_pass200", "diagnostic": "physical_selected_and_historical_initial_reference",
        "primary_checkpoint_sha256": M.sha(terminal_path),
        "terminal_ae_summary_sha256": M.sha(primary / "ae_reconstruction/development/source_horizon_summary.csv"),
        "terminal_rollout_summary_sha256": M.sha(primary / "latent/development/source_horizon_summary.csv"),
        "primary_horizons": [50, 100, 150, 200],
        "final_test_used": False, "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=PROTOCOL["arms"], required=True)
    main(parser.parse_args().arm)
