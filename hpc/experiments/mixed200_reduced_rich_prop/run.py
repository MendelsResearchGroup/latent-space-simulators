"""Six frozen-AE propagator fits with validation-response checkpoint selection."""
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

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

import common as M
import latent as L
from history_graph_propagator import RollingHistoryGraphPropagator
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.experiment import seed_everything
from scoring import score_physical_paths

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
HORIZONS = (100, 150, 200)
STARTS = tuple(range(2, 484))
VAL_STARTS = tuple(np.rint(np.linspace(2, 483, 32)).astype(int).tolist())
assert len(STARTS) == 482 and len(VAL_STARTS) == len(set(VAL_STARTS)) == 32


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported("rich_prop_frozen_dimension", ROOT / P["frozen_helpers"]["dimension_run"])


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_prepared():
    receipt_path = OUT / "cache/receipt.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "completed" and receipt["frozen_ae_sha256"] == P["frozen_ae_sha256"]
    assert receipt["protocol_sha256"] == M.sha(CODE / "protocol.json")
    assert receipt["code_manifest_sha256"] == M.sha(CODE / "manifest.json")
    assert receipt["frozen_matched_code_manifest_sha256"] == P["frozen_matched_code_manifest_sha256"]
    assert receipt["frozen_base_code_manifest_sha256"] == P["frozen_base_code_manifest_sha256"]
    for name, digest in receipt["files_sha256"].items():
        assert M.sha(OUT / "cache" / f"{name}.pt") == digest
    train = torch.load(OUT / "cache/training.pt", map_location="cpu", weights_only=False)
    val = torch.load(OUT / "cache/validation.pt", map_location="cpu", weights_only=False)
    stats = torch.load(OUT / "cache/statistics.pt", map_location="cpu", weights_only=False)
    assert len(train) == 120 and len(val) == 80 and stats["fit_networks"] == 120
    for source in SOURCES:
        assert [r["trajectory_id"] for r in train if r["source"] == source] == list(range(60))
        assert [r["trajectory_id"] for r in val if r["source"] == source] == list(range(60, 100))
    assert all(r["z"].shape == (500, 2) and r["h0"].shape[1] == 16 for r in train)
    assert all(r["z"].shape == (500, 2) and r["record"]["h0"].shape[1] == 16 for r in val)
    return train, val, stats, receipt


def tokens_for(records: list[dict], indices: list[int], *, train: bool):
    values = [records[i]["h0"] if train else records[i]["record"]["h0"] for i in indices]
    lengths = torch.tensor([len(x) for x in values], dtype=torch.long)
    padded = pad_sequence(values, batch_first=True)
    mask = torch.arange(padded.shape[1])[None, :] >= lengths[:, None]
    assert padded.shape[2] == 16 and not bool(mask.all(1).any())
    return padded, mask


def make_batch(records: list[dict], examples: list[tuple[int, int]], *, attention: bool, train: bool):
    indices = [i for i, _ in examples]
    window = torch.stack([records[i]["z"][t - 2:t + 1] for i, t in examples])
    truth = torch.stack([records[i]["z"][t + 1:t + 17] for i, t in examples])
    context = torch.stack([records[i]["context"] for i in indices])
    tokens, mask = tokens_for(records, indices, train=train) if attention else (None, None)
    assert window.shape == (len(examples), 3, 2) and truth.shape == (len(examples), 16, 2)
    return window, truth, context, tokens, mask


def context_features(model, context, tokens, mask, stats):
    standardized = (context - stats["context_mean"]) / stats["context_std"]
    encoded = model.encode_tokens(tokens, mask) if isinstance(model, RollingHistoryGraphPropagator) and model.attention else None
    return standardized, encoded


def step(model, window, standardized_context, stats, encoded_tokens, mask):
    standardized_window = (window - stats["z_mean"]) / stats["z_std"]
    if isinstance(model, RollingHistoryGraphPropagator):
        delta = model(standardized_window, standardized_context,
                      encoded_tokens=encoded_tokens, padding_mask=mask)
    else:
        delta = model(standardized_window[:, -1], standardized_context)
    following = window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]
    return following


def losses(model, batch, stats):
    window, truth, context, tokens, mask = batch
    standardized_context, encoded = context_features(model, context, tokens, mask, stats)
    errors = []
    for k in range(16):
        following = step(model, window, standardized_context, stats, encoded, mask)
        errors.append(((following - truth[:, k]) / stats["dz_std"]).square().mean())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def validate_latent(model, val, stats):
    model.eval()
    by_source = {}
    for source in SOURCES:
        indices = [i for i, item in enumerate(val) if item["source"] == source]
        examples = [(i, t) for i in indices for t in VAL_STARTS]
        total_one = total_k16 = 0.0
        for start in range(0, len(examples), 64):
            part = examples[start:start + 64]
            first, mean16 = losses(model, make_batch(val, part,
                attention=isinstance(model, RollingHistoryGraphPropagator) and model.attention,
                train=False), stats)
            total_one += float(first) * len(part)
            total_k16 += float(mean16) * len(part)
        by_source[source] = {"one_step": total_one / len(examples),
                             "k16": total_k16 / len(examples)}
        assert all(np.isfinite(value) for value in by_source[source].values())
    return {"one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "k16": float(np.mean([v["k16"] for v in by_source.values()])),
            "by_source": by_source}


@torch.no_grad()
def rollout_paths(model, val, stats, ae, norm):
    model.eval()
    window = torch.stack([r["z"][:3] for r in val])
    context = torch.stack([r["context"] for r in val])
    attention = isinstance(model, RollingHistoryGraphPropagator) and model.attention
    tokens, mask = tokens_for(val, list(range(len(val))), train=False) if attention else (None, None)
    standardized_context, encoded = context_features(model, context, tokens, mask, stats)
    predicted = []
    for _ in range(3, 201):
        following = step(model, window, standardized_context, stats, encoded, mask)
        predicted.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    future = torch.stack(predicted, dim=1)
    paths = []
    for i, item in enumerate(val):
        record = item["record"]
        decoded = L.decode_many(ae, norm, record, future[i])
        positions = torch.cat((record["positions"][:3], decoded), dim=0)
        truth = M.physical_truth(record)
        physical = M.physical_xy(record, positions)
        physical[:3] = truth[:3]
        paths.append((record, truth, physical))
    return paths


def response_check(epoch: int, optimizer_steps: int, model, val, stats, ae, norm, folder: Path):
    paths = rollout_paths(model, val, stats, ae, norm)
    rows, summaries = score_physical_paths(paths, HORIZONS)
    target = folder / "validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / "per_network.csv", index=False)
    summaries.to_csv(target / "source_horizon_summary.csv", index=False)
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                "stats": stats, "epoch": epoch, "optimizer_steps": optimizer_steps,
                "checkpoint_role": "validation_response_check"},
               target / "checkpoint.pt")
    h200 = summaries[summaries.horizon.eq(200)].set_index("source")
    assert set(h200.index) == set(SOURCES)
    eligible = all(int(h200.loc[s, "total"]) == 40 and
                   int(h200.loc[s, "true_valid"]) == 40 and
                   int(h200.loc[s, "valid"]) == 40 and
                   np.isfinite(h200.loc[s, "p_ratio_r2"]) for s in SOURCES)
    score = float(h200.p_ratio_r2.mean()) if eligible else None
    return {"epoch": epoch, "eligible": eligible, "score": score,
            "h200_valid": {s: int(h200.loc[s, "valid"]) for s in SOURCES},
            "h200_total": {s: int(h200.loc[s, "total"]) for s in SOURCES},
            "per_network_sha256": M.sha(target / "per_network.csv"),
            "summary_sha256": M.sha(target / "source_horizon_summary.csv"),
            "checkpoint_sha256": M.sha(target / "checkpoint.pt")}


def save_checkpoint(path: Path, model, stats, epoch: int, steps: int, criterion: str, value: float):
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "epoch": epoch, "optimizer_steps": steps, "criterion": criterion,
                "value": value}, path)


def main(arm: str, seed: int):
    started = time.monotonic()
    assert arm in P["arms"] and seed in P["seeds"]
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    train, val, stats, prep = load_prepared()
    assert M.sha(ROOT / P["frozen_ae"]) == P["frozen_ae_sha256"]
    ae, norm = D.load_ae(ROOT / P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    seed_everything(seed)
    model = (make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
             if arm == "canonical" else RollingHistoryGraphPropagator(attention=arm == "history_attention"))
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=P["optimizer"]["lr"],
                                 weight_decay=P["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=P["scheduler_factor"],
        patience=P["scheduler_patience_checks"],
        threshold=P["score_improvement_absolute"], threshold_mode="abs",
        min_lr=P["scheduler_min_lr"])
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(exist_ok=False)
    M.dump(folder / "recipe.json", {"arm": arm, "seed": seed,
        "job_id": os.environ.get("PBS_JOBID"), "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "prepared_receipt_sha256": M.sha(OUT / "cache/receipt.json"),
        "prepared_cache_sha256": prep["files_sha256"],
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "initial_state_sha256": initial_hash,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "architecture": P["architecture"][arm], "train_ids": list(range(60)),
        "validation_ids": list(range(60, 100)), "test_ids": list(range(100, 200)),
        "observed_frames": [0, 1, 2], "training_starts": [2, 483],
        "validation_starts": list(VAL_STARTS),
        "response_in_validation_selection_only": True, "final_test_used": False})
    rows = [(i, t) for i in range(120) for t in STARTS]
    assert len(rows) == 120 * 482
    order_digest = hashlib.sha256()
    response_history = []
    training_history = []
    best_score = best_k16 = None
    best_epoch = last_improvement_epoch = None
    first_eligible_epoch = None
    steps = 0
    stopped_early = False

    def check(epoch: int):
        nonlocal best_score, best_epoch, last_improvement_epoch, first_eligible_epoch
        latent = validate_latent(model, val, stats)
        if epoch == 0 or epoch % 2 == 0:
            response = response_check(epoch, steps, model, val, stats, ae, norm, folder)
            response["one_step_loss"] = latent["one_step"]
            response["k16_loss"] = latent["k16"]
            response["one_step_by_source"] = {s: latent["by_source"][s]["one_step"] for s in SOURCES}
            response["k16_by_source"] = {s: latent["by_source"][s]["k16"] for s in SOURCES}
            response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
            if response["eligible"]:
                if first_eligible_epoch is None:
                    first_eligible_epoch = epoch
                if best_score is None or response["score"] > best_score + P["score_improvement_absolute"]:
                    best_score = response["score"]
                    best_epoch = last_improvement_epoch = epoch
                    save_checkpoint(folder / "best_response.pt", model, stats, epoch, steps,
                                    "validation_h200_source_mean_p_ratio_r2_full_40_each", best_score)
            if first_eligible_epoch is not None:
                scheduler.step(response["score"] if response["eligible"] else -1e12)
            response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
            response_history.append(response)
            M.dump(folder / "validation_history.json", response_history)
        return latent

    latent = check(0)
    best_k16 = latent["k16"]
    save_checkpoint(folder / "best_k16_diagnostic.pt", model, stats, 0, steps,
                    "validation_equal_source_k16_latent_mse_diagnostic", best_k16)
    training_history.append({"epoch": 0, "optimizer_steps": 0, "train_k16_loss": None,
                             "val_one_step_loss": latent["one_step"], "val_k16_loss": latent["k16"],
                             "lr": optimizer.param_groups[0]["lr"]})
    for epoch in range(1, P["maximum_epochs"] + 1):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, "little"))
            order_digest.update(t.to_bytes(2, "little"))
        model.train()
        total = 0.0
        for start in range(0, len(rows), P["training_batch_graphs"]):
            part = rows[start:start + P["training_batch_graphs"]]
            batch = make_batch(train, part,
                               attention=arm == "history_attention", train=True)
            tick = time.monotonic() if steps == 0 else None
            _, loss = losses(model, batch, stats)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                P["optimizer"]["grad_clip_norm"], error_if_nonfinite=True)
            assert bool(torch.isfinite(grad_norm))
            assert all(parameter.grad is None for parameter in ae.parameters())
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
            if steps == 1:
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                assert peak < 14 * 1024 * 1024, peak
                M.dump(folder / "first_batch_resource.json", {
                    "status": "passed", "loss": float(loss.detach()),
                    "gradient_norm_before_clip": float(grad_norm),
                    "ae_parameter_gradients_all_none": True,
                    "wall_seconds": time.monotonic() - tick,
                    "peak_rss_kib": peak, "batch_graphs": len(part),
                    "free_rollout_steps": 16})
        latent = check(epoch)
        if latent["k16"] < best_k16 - 1e-12:
            best_k16 = latent["k16"]
            save_checkpoint(folder / "best_k16_diagnostic.pt", model, stats, epoch, steps,
                            "validation_equal_source_k16_latent_mse_diagnostic", best_k16)
        training_history.append({"epoch": epoch, "optimizer_steps": steps,
                                 "train_k16_loss": total / len(rows),
                                 "val_one_step_loss": latent["one_step"],
                                 "val_k16_loss": latent["k16"],
                                 "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(training_history).to_csv(folder / "training_history.csv", index=False)
        print(arm, seed, epoch, steps, latent["k16"], best_score, flush=True)
        if first_eligible_epoch is not None and epoch % 2 == 0 and epoch - last_improvement_epoch >= P["early_stop_patience_epochs"]:
            stopped_early = True
            break
    last_epoch = training_history[-1]["epoch"]
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "epoch": last_epoch, "optimizer_steps": steps, "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict()}, folder / "last.pt")
    fit = {"status": "completed" if best_score is not None else "selection_failure",
           "job_id": os.environ.get("PBS_JOBID"), "arm": arm, "seed": seed,
           "first_eligible_epoch": first_eligible_epoch,
           "selected_epoch": best_epoch, "selected_validation_score": best_score,
           "last_epoch": last_epoch, "optimizer_steps": steps,
           "early_stopped": stopped_early,
           "budget_limited": last_epoch == P["maximum_epochs"] and not stopped_early,
           "response_checks": len(response_history),
           "validation_history_sha256": M.sha(folder / "validation_history.json"),
           "best_response_sha256": M.sha(folder / "best_response.pt") if best_score is not None else None,
           "best_k16_diagnostic_sha256": M.sha(folder / "best_k16_diagnostic.pt"),
           "last_sha256": M.sha(folder / "last.pt"),
           "training_order_sha256": order_digest.hexdigest(),
           "initial_state_sha256": initial_hash,
           "wall_seconds": time.monotonic() - started,
           "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    M.dump(folder / "fit_completed.json", fit)
    if best_score is None:
        raise RuntimeError("no validation checkpoint had 40/40 valid p estimates in each source")
    selected_sha = M.sha(folder / "best_response.pt")
    chosen = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
    assert chosen["epoch"] == best_epoch and chosen["value"] == best_score
    model.load_state_dict(chosen["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    assert M.sha(folder / "best_response.pt") == selected_sha
    M.dump(folder / "selected_frozen.json", {"status": "frozen_before_final_test",
        "job_id": os.environ.get("PBS_JOBID"), "arm": arm, "seed": seed,
        "selected_epoch": best_epoch, "selection_validation_h200_mean_r2": best_score,
        "selected_checkpoint_sha256": selected_sha,
        "validation_history_sha256": M.sha(folder / "validation_history.json"),
        "fit_completed_sha256": M.sha(folder / "fit_completed.json"),
        "test_response_used": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=P["arms"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    main(args.arm, args.seed)
