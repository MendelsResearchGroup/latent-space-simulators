"""Frozen-AE propagator pilot: an extra observed frame or known temperature."""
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
from torch import nn

import common as M
import latent as L

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_prop_information"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
STARTS = tuple(range(2, 492))
VAL_FRAMES = (50, 100, 200)


def frozen_runner():
    path = ROOT / PROTOCOL["prop_frozen_code"] / "run.py"
    spec = importlib.util.spec_from_file_location("frozen_reduced_prop_runner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = frozen_runner()


class HistoryDeltaMLP(nn.Module):
    def __init__(self, history_frames: int, include_temperature: bool):
        super().__init__()
        assert history_frames in (2, 3)
        self.history_frames = history_frames
        self.include_temperature = include_temperature
        input_dim = 2 + 2 * (history_frames - 1) + 16 + int(include_temperature)
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.xavier_uniform_(self.net[-1].weight)
        self.net[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def temperatures(manifest: dict) -> dict[tuple[str, int], float]:
    result = {}
    for source in PROTOCOL["sources"]:
        records = manifest["datasets"][source]["records"]
        assert len(records) >= 120
        for i, entry in enumerate(records[:120]):
            assert entry["source_index"] == i
            value = float(entry["temperature_K"])
            assert value in (0.01, 0.1, 1.0, 2.0, 4.0, 6.0)
            result[(source, i)] = value
    return result


def attach_temperatures(items: list[dict], mapping: dict[tuple[str, int], float]) -> None:
    for item in items:
        key = item["source"], item["trajectory_id"]
        item["temperature_K"] = mapping[key]


def train_statistics(train: list[dict]) -> dict:
    z = torch.cat([item["z"][2:492] for item in train])
    target_delta = torch.cat([item["z"][3:493] - item["z"][2:492] for item in train])
    previous_delta = torch.cat([item["z"][2:492] - item["z"][1:491] for item in train])
    older_delta = torch.cat([item["z"][1:491] - item["z"][:490] for item in train])
    context = torch.stack([item["context"] for item in train])
    temperature = torch.tensor([item["temperature_K"] for item in train], dtype=z.dtype)
    assert len(train) == len(context) == len(temperature) == 40
    assert len(z) == len(target_delta) == len(previous_delta) == len(older_delta) == 19600
    def pair(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return values.mean(0), values.std(0).clamp_min(1e-6)
    z_mean, z_std = pair(z)
    dz_mean, dz_std = pair(target_delta)
    prev_mean, prev_std = pair(previous_delta)
    older_mean, older_std = pair(older_delta)
    ctx_mean, ctx_std = pair(context)
    temp_mean, temp_std = pair(temperature)
    return {"z_mean": z_mean, "z_std": z_std, "dz_mean": dz_mean, "dz_std": dz_std,
            "prev_dz_mean": prev_mean, "prev_dz_std": prev_std,
            "older_dz_mean": older_mean, "older_dz_std": older_std,
            "context_mean": ctx_mean, "context_std": ctx_std,
            "temperature_mean": temp_mean, "temperature_std": temp_std,
            "fit_start_range": [2, 491], "fit_networks": len(train)}


def step(model: HistoryDeltaMLP, stats: dict, states: list[torch.Tensor],
         context: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    assert len(states) == model.history_frames
    current = states[-1]
    features = [(current - stats["z_mean"]) / stats["z_std"],
                ((current - states[-2]) - stats["prev_dz_mean"]) / stats["prev_dz_std"]]
    if model.history_frames == 3:
        features.append(((states[-2] - states[-3]) - stats["older_dz_mean"])
                        / stats["older_dz_std"])
    features.append((context - stats["context_mean"]) / stats["context_std"])
    if model.include_temperature:
        features.append(((temperature - stats["temperature_mean"])
                         / stats["temperature_std"]).reshape(-1, 1))
    standardized_delta = model(torch.cat(features, dim=-1))
    return current + standardized_delta * stats["dz_std"] + stats["dz_mean"]


def training_loss(model: HistoryDeltaMLP, stats: dict, train: list[dict],
                  examples: list[tuple[int, int]]) -> torch.Tensor:
    n = model.history_frames
    states = [torch.stack([train[i]["z"][t - n + 1 + j] for i, t in examples])
              for j in range(n)]
    context = torch.stack([train[i]["context"] for i, _ in examples])
    temperature = torch.tensor([train[i]["temperature_K"] for i, _ in examples],
                               dtype=context.dtype)
    errors = []
    for k in range(1, 9):
        following = step(model, stats, states, context, temperature)
        truth = torch.stack([train[i]["z"][t + k] for i, t in examples])
        errors.append(((following - truth) / stats["dz_std"]).square().mean())
        states = [*states[1:], following]  # no future truth enters the recurrence
    return torch.stack(errors).mean()


def rollout(model: HistoryDeltaMLP, stats: dict, records: list[dict],
            final_frame: int, save_frames: set[int]) -> dict[int, torch.Tensor]:
    n = model.history_frames
    states = [torch.stack([item["z"][j] for item in records]) for j in range(n)]
    context = torch.stack([item["context"] for item in records])
    temperature = torch.tensor([item["temperature_K"] for item in records],
                               dtype=context.dtype)
    saved = {}
    for frame in range(n, final_frame + 1):
        following = step(model, stats, states, context, temperature)
        states = [*states[1:], following]
        if frame in save_frames:
            saved[frame] = following
    assert set(saved) == save_frames
    return saved


@torch.no_grad()
def validate(model: HistoryDeltaMLP, stats: dict, val: list[dict], ae, norm):
    model.eval()
    predicted = rollout(model, stats, val, 200, set(VAL_FRAMES))
    by_source = {source: [] for source in PROTOCOL["sources"]}
    for i, item in enumerate(val):
        record = item["record"]
        decoded = L.decode_many(ae, norm, record,
                                torch.stack([predicted[frame][i] for frame in VAL_FRAMES]))
        truth = record["positions"][list(VAL_FRAMES)]
        errors = ((decoded - truth) * record["half"]).square().mean((1, 2))
        by_source[item["source"]].append(float(errors.mean()))
    source_scores = {name: float(np.mean(values)) for name, values in by_source.items()}
    return float(np.mean(list(source_scores.values()))), source_scores


@torch.no_grad()
def evaluate(folder: Path, model: HistoryDeltaMLP, stats: dict,
             mapping: dict[tuple[str, int], float], ae, norm) -> None:
    cache = ROOT / PROTOCOL["cached_data"]
    receipt = json.loads((ROOT / PROTOCOL["cache_receipt"]).read_text())
    assert M.sha(cache / "development.pt") == receipt["files_sha256"]["development"]
    development = torch.load(cache / "development.pt", map_location="cpu", weights_only=False)
    assert len(development) == 80
    attach_temperatures(development, mapping)
    model.eval()
    paths, common_rows = [], []
    n = model.history_frames
    for item in development:
        record = item["record"]
        record["context"] = item["context"]
        saved = rollout(model, stats, [item], 200, set(range(n, 201)))
        decoded = L.decode_many(ae, norm, record,
                                torch.stack([saved[frame][0] for frame in range(n, 201)]))
        positions = torch.cat((record["positions"][:n], decoded), dim=0)
        truth = M.physical_truth(record)
        prediction = M.physical_xy(record, positions)
        prediction[:n] = truth[:n]
        assert np.array_equal(prediction[:n], truth[:n])
        assert np.isfinite(prediction).all()
        common_rows.append({"source": item["source"], "trajectory_id": item["trajectory_id"],
                            "temperature_K": item["temperature_K"],
                            "observed_frames": n,
                            "position_mse_physical_frames3_200":
                            float(np.square(prediction[3:201] - truth[3:201]).mean())})
        paths.append((record, truth, prediction))
    M.assert_baseline_truth_parity(paths)
    M.score_paths(folder / "latent", "latent", paths)
    pd.DataFrame(common_rows).to_csv(folder / "common_frames3_200_position_mse.csv", index=False)


def main(arm_name: str) -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    arm = PROTOCOL["arms"][arm_name]
    assert M.sha(ROOT / PROTOCOL["frozen_ae"]) == PROTOCOL["frozen_ae_sha256"]
    assert M.sha(ROOT / PROTOCOL["prop_frozen_code"] / "manifest.json") == PROTOCOL["prop_code_manifest_sha256"]
    assert M.sha(ROOT / PROTOCOL["data_manifest"]) == json.loads(
        (ROOT / PROTOCOL["cache_receipt"]).read_text())["data_manifest_sha256"]
    train, val, cache_receipt = P.load_cache()
    manifest = json.loads((ROOT / PROTOCOL["data_manifest"]).read_text())
    mapping = temperatures(manifest)
    attach_temperatures(train, mapping)
    attach_temperatures(val, mapping)
    ae, norm = M.load_ae()
    assert not any(p.requires_grad for p in ae.parameters())
    stats = train_statistics(train)
    model = HistoryDeltaMLP(arm["history_frames"], arm["include_temperature"])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    assert len(rows) == 19600 and max(STARTS) + 8 == 499
    folder = OUT / arm_name
    folder.mkdir(exist_ok=False)
    M.dump(folder / "recipe.json", {"arm": arm_name, "seed": 123,
        "history_frames": arm["history_frames"], "include_temperature": arm["include_temperature"],
        "job_id": os.environ.get("PBS_JOBID"), "protocol_sha256": M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "cache_manifest_sha256": M.sha(ROOT / PROTOCOL["cache_receipt"]),
        "cache_files_sha256": cache_receipt["files_sha256"],
        "data_manifest_sha256": M.sha(ROOT / PROTOCOL["data_manifest"]),
        "training_starts": [2, 491], "training_temperature_K": [item["temperature_K"] for item in train],
        "training_source_ids": [(item["source"], item["trajectory_id"]) for item in train],
        "train_passes": 60, "batch_graphs": 32, "validation_frames": VAL_FRAMES,
        "temperature_mean": float(stats["temperature_mean"]),
        "temperature_std": float(stats["temperature_std"]),
        "response_training_or_selection": False, "final_test_used": False})
    history_rows, best, steps = [], float("inf"), 0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            loss = training_loss(model, stats, train, part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        score, sources = validate(model, stats, val, ae, norm)
        assert np.isfinite(score) and all(np.isfinite(v) for v in sources.values())
        history_rows.append({"epoch": epoch, "optimizer_steps": steps,
            "train_standardized_free_run_mse": total / len(rows),
            "val_autonomous_physical_position_mse": score,
            **{f"val_{name}": value for name, value in sources.items()}})
        pd.DataFrame(history_rows).to_csv(folder / "history.csv", index=False)
        print(arm_name, epoch, score, flush=True)
        if not np.isfinite(best) or score < best * (1 - 1e-6):
            best, best_epoch = score, epoch
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                        "stats": stats, "selected_epoch": best_epoch,
                        "validation_mse": best}, folder / "model.pt")
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_mse": best,
        "relative_selection_tolerance": 1e-6, "optimizer_steps": steps,
        "passes": 60, "unique_starts_per_pass": len(rows),
        "checkpoint_sha256": M.sha(folder / "model.pt"),
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "trained_parameter_count": sum(p.numel() for p in model.parameters()),
        "fit_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val
    evaluate(folder, model, stats, mapping, ae, norm)
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": M.sha(folder / "model.pt"), "development_ids": list(range(80, 120)),
        "sources": PROTOCOL["sources"], "horizons": [50, 100, 150, 200],
        "observed_frames": arm["history_frames"], "final_test_used": False,
        "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(PROTOCOL["arms"]), required=True)
    main(parser.parse_args().arm)
