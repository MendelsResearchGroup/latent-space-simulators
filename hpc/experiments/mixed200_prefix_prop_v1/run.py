"""Cold-start prefix-limited attention propagator fits using frozen 500-frame helpers."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_prefix_prop_v1"
P = json.loads((CODE / "protocol.json").read_text())
REFERENCE = ROOT / P["reference_code"]

spec = importlib.util.spec_from_file_location("frozen_rich_prop_run_for_prefix", REFERENCE / "run.py")
assert spec and spec.loader
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def verify_inputs() -> None:
    for name, relative, expected in (
        ("frozen_ae", P["frozen_ae"], P["frozen_ae_sha256"]),
        ("reference_code", P["reference_code"] + "/manifest.json", P["reference_code_manifest_sha256"]),
        ("reference_run", P["reference_code"] + "/run.py", P["reference_run_sha256"]),
        ("reference_protocol", P["reference_code"] + "/protocol.json", P["reference_protocol_sha256"]),
        ("reference_architecture", P["reference_code"] + "/history_graph_propagator.py", P["reference_architecture_sha256"]),
        ("training_cache", P["reference_training_cache"], P["reference_training_cache_sha256"]),
        ("validation_cache", P["reference_validation_cache"], P["reference_validation_cache_sha256"]),
        ("statistics_cache", P["reference_statistics_cache"], P["reference_statistics_cache_sha256"]),
    ):
        actual = R.M.sha(ROOT / relative)
        assert actual == expected, (name, actual, expected)
    reference_manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for filename, expected in reference_manifest.items():
        assert R.M.sha(REFERENCE / filename) == expected, filename
    assert R.M.sha((ROOT / R.P["frozen_helpers"]["matched_common"]).parent / "manifest.json") == R.P["frozen_matched_code_manifest_sha256"]
    assert R.M.sha(ROOT / "notebooks/results/mixed200_ae_denoise/code_v1/manifest.json") == R.P["frozen_base_code_manifest_sha256"]


def prefix_statistics(train: list[dict], length: int) -> dict:
    """Old rich-propagator statistics formula, with only the frame bound changed."""
    assert length in (200, 300, 500) and len(train) == 120
    assert all(r["z"].shape == (500, 2) and r["h0"].shape[1] == 16 for r in train)
    z = torch.cat([r["z"][1:length] for r in train])
    dz = torch.cat([r["z"][2:length] - r["z"][1:length - 1] for r in train])
    context = torch.stack([r["context"] for r in train])
    stats = {"z_mean": z.mean(0), "z_std": z.std(0, unbiased=False).clamp_min(1e-6),
             "dz_mean": dz.mean(0), "dz_std": dz.std(0, unbiased=False).clamp_min(1e-6),
             "context_mean": context.mean(0),
             "context_std": context.std(0, unbiased=False).clamp_min(1e-6),
             "fit_networks": len(train), "z_frames": [1, length - 1],
             "dz_target_frames": [2, length - 1]}
    assert len(z) == 120 * (length - 1) and len(dz) == 120 * (length - 2)
    return stats


def load_data(length: int):
    verify_inputs()
    train_full = torch.load(ROOT / P["reference_training_cache"], map_location="cpu", weights_only=False)
    val = torch.load(ROOT / P["reference_validation_cache"], map_location="cpu", weights_only=False)
    old_stats = torch.load(ROOT / P["reference_statistics_cache"], map_location="cpu", weights_only=False)
    assert len(train_full) == 120 and len(val) == 80
    for source in P["sources"]:
        assert [r["trajectory_id"] for r in train_full if r["source"] == source] == list(range(60))
        assert [r["trajectory_id"] for r in val if r["source"] == source] == list(range(60, 100))
    old_recomputed = prefix_statistics(train_full, 500)
    assert all(torch.equal(old_recomputed[key], old_stats[key]) for key in
               ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"))
    assert all(old_recomputed[key] == old_stats[key] for key in
               ("fit_networks", "z_frames", "dz_target_frames"))
    stats = prefix_statistics(train_full, length)
    train = [{**r, "z": r["z"][:length]} for r in train_full]
    assert all(r["z"].shape == (length, 2) for r in train)
    assert all(r["z"].shape == (500, 2) and r["record"]["positions"].shape[0] == 201 for r in val)
    return train, val, stats


def main(length: int, seed: int) -> None:
    started = time.monotonic()
    assert length in P["prefix_lengths"] and seed in P["seeds"]
    assert R.M.sha(CODE / "manifest.json") == json.loads((CODE / "manifest_receipt.json").read_text())["manifest_sha256"]
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    train, val, stats = load_data(length)
    ae, norm = R.D.load_ae(ROOT / P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    R.seed_everything(seed)
    model = R.RollingHistoryGraphPropagator(attention=True)
    initial_hash = R.state_hash(model.state_dict())
    assert initial_hash == P["reference_initial_state_sha256"][str(seed)]
    assert sum(parameter.numel() for parameter in model.parameters()) == 68514
    old = R.P
    optimizer = torch.optim.Adam(model.parameters(), lr=old["optimizer"]["lr"],
                                 weight_decay=old["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=old["scheduler_factor"],
        patience=old["scheduler_patience_checks"],
        threshold=old["score_improvement_absolute"], threshold_mode="abs",
        min_lr=old["scheduler_min_lr"])
    folder = OUT / f"prefix{length}_s{seed}"
    folder.mkdir(exist_ok=False)
    torch.save(stats, folder / "prefix_statistics.pt")
    R.M.dump(folder / "recipe.json", {
        "prefix_length": length, "seed": seed, "arm": "history_attention",
        "job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": R.M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": R.M.sha(CODE / "manifest.json"),
        "frozen_reference_manifest_sha256": P["reference_code_manifest_sha256"],
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "reference_training_cache_sha256": P["reference_training_cache_sha256"],
        "reference_validation_cache_sha256": P["reference_validation_cache_sha256"],
        "reference_initial_state_sha256": initial_hash,
        "prefix_statistics_sha256": R.M.sha(folder / "prefix_statistics.pt"),
        "train_ids": list(range(60)), "validation_ids": list(range(60, 100)),
        "training_starts": [2, length - 17],
        "training_windows_total": 120 * (length - 18),
        "observed_frames": [0, 1, 2],
        "validation_starts": list(R.VAL_STARTS),
        "stats": {key: value for key, value in stats.items() if not isinstance(value, torch.Tensor)},
        "response_in_validation_selection_only": True, "final_test_used": False})
    rows = [(i, t) for i in range(120) for t in range(2, length - 16)]
    assert len(rows) == 120 * (length - 18)
    assert rows[0] == (0, 2) and rows[-1] == (119, length - 17)
    assert rows[-1][1] + 16 == length - 1
    order_digest = hashlib.sha256()
    response_history, training_history = [], []
    best_score = best_k16 = best_epoch = last_improvement_epoch = first_eligible_epoch = None
    steps = 0
    stopped_early = False

    def check(epoch: int):
        nonlocal best_score, best_epoch, last_improvement_epoch, first_eligible_epoch
        latent = R.validate_latent(model, val, stats)
        if epoch == 0 or epoch % 2 == 0:
            response = R.response_check(epoch, steps, model, val, stats, ae, norm, folder)
            response["one_step_loss"] = latent["one_step"]
            response["k16_loss"] = latent["k16"]
            response["one_step_by_source"] = {s: latent["by_source"][s]["one_step"] for s in P["sources"]}
            response["k16_by_source"] = {s: latent["by_source"][s]["k16"] for s in P["sources"]}
            response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
            if response["eligible"]:
                if first_eligible_epoch is None:
                    first_eligible_epoch = epoch
                if best_score is None or response["score"] > best_score + old["score_improvement_absolute"]:
                    best_score = response["score"]
                    best_epoch = last_improvement_epoch = epoch
                    R.save_checkpoint(folder / "best_response.pt", model, stats, epoch, steps,
                                      "validation_h200_source_mean_p_ratio_r2_full_40_each", best_score)
            if first_eligible_epoch is not None:
                scheduler.step(response["score"] if response["eligible"] else -1e12)
            response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
            response_history.append(response)
            R.M.dump(folder / "validation_history.json", response_history)
        return latent

    latent = check(0)
    best_k16 = latent["k16"]
    R.save_checkpoint(folder / "best_k16_diagnostic.pt", model, stats, 0, steps,
                      "validation_equal_source_k16_latent_mse_diagnostic", best_k16)
    training_history.append({"epoch": 0, "optimizer_steps": 0, "train_k16_loss": None,
                             "val_one_step_loss": latent["one_step"], "val_k16_loss": latent["k16"],
                             "lr": optimizer.param_groups[0]["lr"]})
    for epoch in range(1, old["maximum_epochs"] + 1):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, "little"))
            order_digest.update(t.to_bytes(2, "little"))
        model.train()
        total = 0.0
        for start in range(0, len(rows), old["training_batch_graphs"]):
            part = rows[start:start + old["training_batch_graphs"]]
            batch = R.make_batch(train, part, attention=True, train=True)
            tick = time.monotonic() if steps == 0 else None
            _, loss = R.losses(model, batch, stats)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                old["optimizer"]["grad_clip_norm"], error_if_nonfinite=True)
            assert bool(torch.isfinite(grad_norm))
            assert all(parameter.grad is None for parameter in ae.parameters())
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
            if steps == 1:
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                assert peak < 14 * 1024 * 1024, peak
                R.M.dump(folder / "first_batch_resource.json", {
                    "status": "passed", "loss": float(loss.detach()),
                    "gradient_norm_before_clip": float(grad_norm),
                    "ae_parameter_gradients_all_none": True,
                    "wall_seconds": time.monotonic() - tick,
                    "peak_rss_kib": peak, "batch_graphs": len(part),
                    "free_rollout_steps": 16})
        latent = check(epoch)
        if latent["k16"] < best_k16 - 1e-12:
            best_k16 = latent["k16"]
            R.save_checkpoint(folder / "best_k16_diagnostic.pt", model, stats, epoch, steps,
                              "validation_equal_source_k16_latent_mse_diagnostic", best_k16)
        training_history.append({"epoch": epoch, "optimizer_steps": steps,
                                 "train_k16_loss": total / len(rows),
                                 "val_one_step_loss": latent["one_step"],
                                 "val_k16_loss": latent["k16"],
                                 "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(training_history).to_csv(folder / "training_history.csv", index=False)
        print(length, seed, epoch, steps, latent["k16"], best_score, flush=True)
        if first_eligible_epoch is not None and epoch % 2 == 0 and epoch - last_improvement_epoch >= old["early_stop_patience_epochs"]:
            stopped_early = True
            break
    last_epoch = training_history[-1]["epoch"]
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "epoch": last_epoch, "optimizer_steps": steps,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict()}, folder / "last.pt")
    fit = {"status": "completed" if best_score is not None else "selection_failure",
           "job_id": os.environ.get("PBS_JOBID"), "arm": "history_attention",
           "prefix_length": length, "seed": seed,
           "first_eligible_epoch": first_eligible_epoch,
           "selected_epoch": best_epoch, "selected_validation_score": best_score,
           "last_epoch": last_epoch, "optimizer_steps": steps,
           "early_stopped": stopped_early,
           "budget_limited": last_epoch == old["maximum_epochs"] and not stopped_early,
           "response_checks": len(response_history),
           "validation_history_sha256": R.M.sha(folder / "validation_history.json"),
           "prefix_statistics_sha256": R.M.sha(folder / "prefix_statistics.pt"),
           "best_response_sha256": R.M.sha(folder / "best_response.pt") if best_score is not None else None,
           "best_k16_diagnostic_sha256": R.M.sha(folder / "best_k16_diagnostic.pt"),
           "last_sha256": R.M.sha(folder / "last.pt"),
           "training_order_sha256": order_digest.hexdigest(),
           "initial_state_sha256": initial_hash,
           "wall_seconds": time.monotonic() - started,
           "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    R.M.dump(folder / "fit_completed.json", fit)
    if best_score is None:
        raise RuntimeError("no validation checkpoint had 40/40 valid p estimates in each source")
    selected_sha = R.M.sha(folder / "best_response.pt")
    chosen = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
    assert chosen["epoch"] == best_epoch and chosen["value"] == best_score
    model.load_state_dict(chosen["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    assert R.M.sha(folder / "best_response.pt") == selected_sha
    R.M.dump(folder / "selected_frozen.json", {
        "status": "frozen_before_final_test", "job_id": os.environ.get("PBS_JOBID"),
        "arm": "history_attention", "prefix_length": length, "seed": seed,
        "selected_epoch": best_epoch, "selection_validation_h200_mean_r2": best_score,
        "selected_checkpoint_sha256": selected_sha,
        "validation_history_sha256": R.M.sha(folder / "validation_history.json"),
        "fit_completed_sha256": R.M.sha(folder / "fit_completed.json"),
        "test_response_used": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("length", type=int, choices=P["prefix_lengths"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    main(args.length, args.seed)
