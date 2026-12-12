"""Prepare one new-data latent cache and fit paired frozen-AE propagators."""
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
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_transfer as F

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_max2k_history_only_v1/retry_v2"
BASE = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
HORIZONS = tuple(P["validation"]["physical_horizons"])
VAL_STARTS = tuple(np.rint(np.linspace(2, 184, 32)).astype(int).tolist())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def save_torch(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(value, pending)
    pending.replace(path)


def verify_inputs() -> dict:
    own_manifest = CODE / "manifest.json"
    if not own_manifest.exists():
        raise FileNotFoundError("Production runner requires frozen code")
    for name, digest in json.loads(own_manifest.read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen experiment file changed: {name}")
    source_code = ROOT / P["frozen_transfer"]["code_root"]
    if Path(F.__file__).resolve() != source_code / "evaluate_transfer.py" or \
            sha(source_code / "manifest.json") != P["frozen_transfer"]["code_manifest_sha256"] or \
            sha(source_code / "protocol.json") != P["frozen_transfer"]["protocol_sha256"]:
        raise ValueError("Frozen transfer helper or protocol changed")
    for name, digest in json.loads((source_code / "manifest.json").read_text()).items():
        if sha(source_code / name) != digest:
            raise ValueError(f"Frozen transfer code changed: {name}")
    ae_info = P["frozen_ae"]
    if sha(ROOT / ae_info["path"]) != ae_info["sha256"] or \
            sha(BASE / "ae_reconstruction/per_network.csv") != P["frozen_transfer"]["ae_per_network_sha256"] or \
            sha(BASE / "ae_reconstruction/source_horizon_summary.csv") != P["frozen_transfer"]["ae_source_horizon_sha256"]:
        raise ValueError("Frozen AE or AE-ceiling scores changed")
    new_path = CODE / "history_only_propagator.py"
    if sha(new_path) != P["history_only_source"]["sha256"]:
        raise ValueError("History-only model source changed")
    if tuple(F.P["sources"]) != SOURCES or tuple(F.P["horizons"]) != HORIZONS:
        raise ValueError("Frozen source/horizon definitions changed")
    for source in SOURCES:
        info = P["new_manifests"][source]
        if sha(Path(info["path"])) != info["sha256"] or \
                F.P["new_manifests"][source] != info:
            raise ValueError(f"New-data manifest changed: {source}")
    if len(VAL_STARTS) != 32 or len(set(VAL_STARTS)) != 32:
        raise ValueError("Validation latent diagnostic starts changed")
    return F.verify_inputs()


def model_class(path: Path):
    if sha(path) != P["history_only_source"]["sha256"]:
        raise ValueError("History-only model implementation changed")
    spec = importlib.util.spec_from_file_location("new_history_only_propagator", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HistoryOnlyPropagator


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        cpu = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def prepare() -> None:
    started = time.monotonic()
    old = verify_inputs()
    cache = OUT / "cache"
    if cache.exists():
        raise FileExistsError("Shared new-data cache exists; preserve partial artifacts")
    minimal, metadata = F.selected_manifests(old, 0, 99)
    ae, norm = F.E.D.load_ae(ROOT / P["frozen_ae"]["path"], 2)
    ae.eval().requires_grad_(False)
    train, val = [], []
    raw_hashes = {"train": {source: {} for source in SOURCES},
                  "validation": {source: {} for source in SOURCES}}
    for ident in range(100):
        simulations, pair_hashes = F.S.load_source_ids(minimal, ident, ident)
        if len(simulations) != 2:
            raise ValueError("One raw source pair was not loaded")
        for sim in simulations:
            source = str(sim[0].source_name)
            source_id = int(sim[0].source_sim_id)
            if source_id != ident or pair_hashes[source][str(ident)] != \
                    metadata[(source, ident)]["trajectory_sha256"]:
                raise ValueError(f"Normalized raw identity/hash changed: {source}/{ident}")
            h0 = F.E.L.static_reference(ae, norm, sim)
            stop = 500 if ident < 60 else 201
            z = F.E.L.encode_times(ae, norm, sim, list(range(stop))).detach()
            if z.shape != (stop, 2) or not bool(torch.isfinite(z).all()) or \
                    h0.ndim != 2 or h0.shape[1] != 16:
                raise ValueError(f"Frozen encoding shape/finiteness changed: {source}/{ident}")
            item = {"source": source, "trajectory_id": ident, "z": z,
                    "context": h0.mean(0),
                    "temperature_K": metadata[(source, ident)]["temperature_K"]}
            if ident < 60:
                item["h0"] = h0
                train.append(item)
                cohort = "train"
            else:
                record = F.E.M.prepare_record(sim)
                record["positions"] = record["positions"][:201]
                record["h0"] = h0
                item["record"] = record
                val.append(item)
                cohort = "validation"
            raw_hashes[cohort][source][str(ident)] = pair_hashes[source][str(ident)]
        if ident % 10 == 9:
            print("PREPARED_PAIRS", ident + 1, flush=True)
        del simulations
    if len(train) != 120 or len(val) != 80 or any(
            [r["trajectory_id"] for r in train if r["source"] == source] != list(range(60)) or
            [r["trajectory_id"] for r in val if r["source"] == source] != list(range(60, 100))
            for source in SOURCES):
        raise ValueError("Prepared source/ID split changed")
    stats = F.E.L.latent_stats(train)
    stats["fit_networks"] = 120
    if any(not bool(torch.isfinite(value).all()) for value in stats.values()
           if isinstance(value, torch.Tensor)):
        raise ValueError("Train-only latent statistics are nonfinite")
    cache.mkdir(parents=True, exist_ok=False)
    for name, value in (("training", train), ("validation", val), ("statistics", stats)):
        save_torch(cache / f"{name}.pt", value)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "frozen_ae_sha256": P["frozen_ae"]["sha256"],
               "source_transfer_code_manifest_sha256": P["frozen_transfer"]["code_manifest_sha256"],
               "source_new_manifest_sha256": {s: P["new_manifests"][s]["sha256"] for s in SOURCES},
               "raw_trajectory_sha256": raw_hashes,
               "cache_sha256": {name: sha(cache / f"{name}.pt")
                                for name in ("training", "validation", "statistics")},
               "train_ids": [0, 59], "validation_ids": [60, 99],
               "train_encoded_frames": [0, 499], "validation_encoded_frames": [0, 200],
               "fit_networks": 120, "validation_networks": 80,
               "protocol_sha256": sha(CODE / "protocol.json"),
               "code_manifest_sha256": sha(CODE / "manifest.json"),
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "final_test_used": False}
    dump(cache / "receipt.json", receipt)
    print("CACHE_COMPLETE", receipt["wall_seconds"], receipt["peak_rss_kib"], flush=True)


def load_cache():
    cache = OUT / "cache"
    receipt = json.loads((cache / "receipt.json").read_text())
    if receipt["status"] != "completed" or \
            receipt["protocol_sha256"] != sha(CODE / "protocol.json") or \
            receipt["code_manifest_sha256"] != sha(CODE / "manifest.json") or \
            receipt["frozen_ae_sha256"] != P["frozen_ae"]["sha256"]:
        raise ValueError("Shared new-data cache receipt changed")
    for name, digest in receipt["cache_sha256"].items():
        if sha(cache / f"{name}.pt") != digest:
            raise ValueError(f"Shared new-data cache changed: {name}")
    values = [torch.load(cache / f"{name}.pt", map_location="cpu", weights_only=False)
              for name in ("training", "validation", "statistics")]
    train, val, stats = values
    if len(train) != 120 or len(val) != 80 or stats["fit_networks"] != 120:
        raise ValueError("Shared cache cardinality changed")
    return train, val, stats, receipt


def initialized_pair(seed: int, history_source: Path):
    HistoryOnlyPropagator = model_class(history_source)
    torch.manual_seed(seed)
    context = F.R.RollingHistoryGraphPropagator(attention=True)
    torch.manual_seed(seed)
    history = HistoryOnlyPropagator()
    if any(not torch.equal(context.history.state_dict()[name], value)
           for name, value in history.history.state_dict().items()):
        raise ValueError("Paired GRU initial states differ")
    hashes = {"context_on": state_hash(context.state_dict()),
              "history_only": state_hash(history.state_dict()),
              "paired_gru": state_hash(context.history.state_dict())}
    counts = {"context_on": sum(p.numel() for p in context.parameters()),
              "history_only": sum(p.numel() for p in history.parameters())}
    return context, history, hashes, counts


def batch(records: list[dict], pairs: list[tuple[int, int]], arm: str, train: bool):
    if arm == "context_on":
        return F.R.make_batch(records, pairs, attention=True, train=train)
    window = torch.stack([records[i]["z"][t - 2:t + 1] for i, t in pairs])
    truth = torch.stack([records[i]["z"][t + 1:t + 17] for i, t in pairs])
    if window.shape != (len(pairs), 3, 2) or truth.shape != (len(pairs), 16, 2):
        raise ValueError("History-only H16 batch shape changed")
    return window, truth


def losses(model, data, stats: dict, arm: str):
    if arm == "context_on":
        return F.R.losses(model, data, stats)
    window, truth = data
    errors = []
    for step in range(16):
        standardized = (window - stats["z_mean"]) / stats["z_std"]
        delta = model(standardized)
        following = window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]
        errors.append(((following - truth[:, step]) / stats["dz_std"]).square().mean())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def history_latents(model, val, stats):
    model.eval()
    window = torch.stack([r["z"][:3] for r in val])
    predicted = []
    for _ in range(3, 201):
        standardized = (window - stats["z_mean"]) / stats["z_std"]
        delta = model(standardized)
        following = window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]
        predicted.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return torch.stack(predicted, dim=1)


@torch.no_grad()
def history_paths(model, val, stats, ae, norm):
    future = history_latents(model, val, stats)
    paths = []
    for index, item in enumerate(val):
        record = item["record"]
        decoded = F.E.L.decode_many(ae, norm, record, future[index])
        positions = torch.cat((record["positions"][:3], decoded), dim=0)
        truth = F.E.M.physical_truth(record)
        physical = F.E.M.physical_xy(record, positions)
        physical[:3] = truth[:3]
        paths.append((record, truth, physical))
    return paths


@torch.no_grad()
def state_diagnostic(model, val, stats, arm: str):
    pairs = [(i, t) for i in range(80) for t in VAL_STARTS]
    by_source = {}
    for source in SOURCES:
        indices = [(i, t) for i, t in pairs if val[i]["source"] == source]
        total_one = total_free = 0.0
        for start in range(0, len(indices), 64):
            part = indices[start:start + 64]
            one, free = losses(model, batch(val, part, arm, False), stats, arm)
            total_one += float(one) * len(part)
            total_free += float(free) * len(part)
        by_source[source] = {"one_step": total_one / len(indices),
                             "free16": total_free / len(indices)}
    return {"one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "free16": float(np.mean([v["free16"] for v in by_source.values()])),
            "by_source": by_source}


@torch.no_grad()
def validation(model, arm: str, val, stats, ae, norm, folder: Path, epoch: int):
    model.eval()
    paths = F.R.rollout_paths(model, val, stats, ae, norm) if arm == "context_on" else \
        history_paths(model, val, stats, ae, norm)
    expected = {(source, ident) for source in SOURCES for ident in range(60, 100)}
    if len(paths) != 80 or {(r["source"], r["trajectory_id"]) for r, _, _ in paths} != expected:
        raise ValueError("Validation physical path IDs changed")
    finite_paths = {source: 0 for source in SOURCES}
    for record, truth, prediction in paths:
        if truth.shape != prediction.shape or truth.shape[0] != 201 or \
                not bool(np.isfinite(truth).all()):
            raise ValueError("Validation physical path malformed")
        finite_paths[record["source"]] += int(bool(np.isfinite(prediction).all()))
    rows, summary = F.E.score_physical_paths(paths, HORIZONS)
    if len(rows) != 240 or set(zip(rows.source, rows.trajectory_id, rows.horizon)) != \
            {(source, ident, h) for source in SOURCES for ident in range(60, 100)
             for h in HORIZONS}:
        raise ValueError("Validation physical score cohort changed")
    temperature = {(item["source"], item["trajectory_id"]): item["temperature_K"]
                   for item in val}
    rows["temperature_K"] = [temperature[(source, int(ident))]
                             for source, ident in zip(rows.source, rows.trajectory_id)]
    finite_by_id = {(record["source"], record["trajectory_id"]):
                    bool(np.isfinite(prediction).all())
                    for record, _, prediction in paths}
    rows["complete_201_finite_prediction"] = [finite_by_id[(source, int(ident))]
        for source, ident in zip(rows.source, rows.trajectory_id)]
    summary["complete_201_finite_prediction"] = [finite_paths[source]
                                                   for source in summary.source]
    ae_rows = pd.read_csv(BASE / "ae_reconstruction/per_network.csv")
    reference = rows.merge(ae_rows, on=["source", "trajectory_id", "horizon"],
                           suffixes=("", "_ae"), validate="one_to_one")
    for field in ("true_p_ratio", "true_axial_span", "true_transverse_span"):
        if not np.allclose(reference[field].to_numpy(float),
                           reference[field + "_ae"].to_numpy(float),
                           rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError(f"Validation physical truth changed: {field}")
    if not np.array_equal(reference.true_valid.to_numpy(bool),
                          reference.true_valid_ae.to_numpy(bool)):
        raise ValueError("Validation physical truth validity changed")
    target = folder / "validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / "per_network.csv", index=False)
    summary.to_csv(target / "source_horizon.csv", index=False)
    counts, scores = {}, {}
    for source in SOURCES:
        selected_rows = rows[(rows.source == source) & (rows.horizon == 200)]
        selected_summary = summary[(summary.source == source) & (summary.horizon == 200)].iloc[0]
        counts[source] = {"total": int(selected_summary.total),
                          "true_valid": int(selected_summary.true_valid),
                          "pred_valid": int(selected_rows.pred_valid.astype(bool).sum()),
                          "paired_valid": int(selected_summary.valid),
                          "complete_201_finite_prediction": finite_paths[source]}
        value = float(selected_summary.p_ratio_r2)
        scores[source] = value if math.isfinite(value) else None
    eligible = all(counts[s] == {"total": 40, "true_valid": 40, "pred_valid": 40,
                                  "paired_valid": 40, "complete_201_finite_prediction": 40}
                   and scores[s] is not None for s in SOURCES)
    diagnostic = state_diagnostic(model, val, stats, arm) if all(
        finite_paths[s] == 40 for s in SOURCES) else None
    result = {"epoch": epoch, "arm": arm, "eligible": eligible,
              "equal_source_h200_r2": float(np.mean(list(scores.values()))) if eligible else None,
              "h200_r2_by_source": scores, "h200_counts": counts,
              "validation_latent_diagnostic": diagnostic,
              "per_network_sha256": sha(target / "per_network.csv"),
              "source_horizon_sha256": sha(target / "source_horizon.csv")}
    dump(target / "check.json", result)
    return result


def save_recovery(folder, arm, seed, epoch, model, optimizer, scheduler, order,
                  training_history, checks, best_epoch, best_score, selected):
    dump(folder / "training_history.json", training_history)
    dump(folder / "validation_history.json", checks)
    checkpoint = {"arm": arm, "seed": seed, "completed_epoch": epoch,
                  "model_state_dict": model.state_dict(),
                  "optimizer_state_dict": optimizer.state_dict(),
                  "scheduler_state_dict": scheduler.state_dict(), "order": order,
                  "training_history": training_history, "checks": checks,
                  "best_epoch": best_epoch, "best_score": best_score,
                  "selected_checkpoint": selected,
                  "selected_checkpoint_sha256": sha(folder / selected) if selected else None,
                  "training_history_sha256": sha(folder / "training_history.json"),
                  "validation_history_sha256": sha(folder / "validation_history.json"),
                  "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                  "torch_rng": torch.get_rng_state(),
                  "protocol_sha256": sha(CODE / "protocol.json"),
                  "code_manifest_sha256": sha(CODE / "manifest.json")}
    save_torch(folder / "recovery.pt", checkpoint)


def restore(folder, arm, seed, model, optimizer, scheduler):
    saved = torch.load(folder / "recovery.pt", map_location="cpu", weights_only=False)
    if saved["arm"] != arm or saved["seed"] != seed or \
            saved["protocol_sha256"] != sha(CODE / "protocol.json") or \
            saved["code_manifest_sha256"] != sha(CODE / "manifest.json") or \
            saved["training_history_sha256"] != sha(folder / "training_history.json") or \
            saved["validation_history_sha256"] != sha(folder / "validation_history.json") or \
            (saved["selected_checkpoint"] and
             saved["selected_checkpoint_sha256"] != sha(folder / saved["selected_checkpoint"])):
        raise ValueError("Partial fit recovery artifact changed; preserve for review")
    next_epoch = saved["completed_epoch"] + 1
    if (folder / "validation" / f"epoch_{next_epoch:03d}").exists() or \
            (folder / f"selected_epoch_{next_epoch:03d}.pt").exists():
        raise FileExistsError("Partial next epoch artifact; preserve for review")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    scheduler.load_state_dict(saved["scheduler_state_dict"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    return saved


def fit(arm: str, seed: int) -> None:
    started = time.monotonic()
    verify_inputs()
    if arm not in P["arms"] or seed not in P["seeds"]:
        raise ValueError("Unspecified arm or seed")
    train, val, stats, cache_receipt = load_cache()
    ae, norm = F.E.D.load_ae(ROOT / P["frozen_ae"]["path"], 2)
    ae.eval().requires_grad_(False)
    context, history, init_hashes, parameter_counts = initialized_pair(
        seed, CODE / "history_only_propagator.py")
    model = context if arm == "context_on" else history
    del context, history
    torch.manual_seed(seed + 10000)
    random.seed(seed)
    np.random.seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["training"]["learning_rate"],
                                 weight_decay=P["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=2, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    folder = OUT / arm / f"s{seed}"
    if (folder / "fit_completed.json").exists() or (folder / "terminal.pt").exists():
        raise FileExistsError("Fit already has completed or terminal artifacts")
    order = [(i, t) for i in range(120) for t in range(2, 484)]
    if len(order) != 57840:
        raise ValueError("Training window count changed")
    if (folder / "recovery.pt").exists():
        recovered = restore(folder, arm, seed, model, optimizer, scheduler)
        order = recovered["order"]
        training_history, checks = recovered["training_history"], recovered["checks"]
        completed = recovered["completed_epoch"]
        best_epoch, best_score = recovered["best_epoch"], recovered["best_score"]
        selected = recovered["selected_checkpoint"]
    else:
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError("Unrecognized partial fit artifacts; preserve for review")
        folder.mkdir(parents=True, exist_ok=True)
        first = validation(model, arm, val, stats, ae, norm, folder, 0)
        checks = [first]
        training_history = [{"epoch": 0, "train_full16_mse": None,
                             "optimizer_steps": 0, "lr": P["training"]["learning_rate"]}]
        best_epoch = best_score = selected = None
        if first["eligible"]:
            best_epoch, best_score, selected = 0, first["equal_source_h200_r2"], \
                "selected_epoch_000.pt"
            save_torch(folder / selected, {"model_state_dict": copy.deepcopy(model.state_dict()),
                         "arm": arm, "seed": seed, "epoch": 0, "optimizer_steps": 0,
                         "selection_score": best_score,
                         "validation_check_sha256": sha(folder / "validation/epoch_000/check.json")})
            scheduler.step(best_score)
        save_recovery(folder, arm, seed, 0, model, optimizer, scheduler, order,
                      training_history, checks, best_epoch, best_score, selected)
        completed = 0
    optimizer_steps = training_history[-1]["optimizer_steps"]
    termination = "maximum_epochs"
    for epoch in range(completed + 1, P["training"]["maximum_epochs"] + 1):
        if best_epoch is not None and epoch - 1 - best_epoch >= 20:
            termination = "patience20_completed_epochs"
            break
        random.shuffle(order)
        order_digest = hashlib.sha256()
        for i, t in order:
            order_digest.update(i.to_bytes(2, "little") + t.to_bytes(2, "little"))
        model.train()
        total = 0.0
        for offset in range(0, len(order), 64):
            pairs = order[offset:offset + 64]
            _, loss = losses(model, batch(train, pairs, arm, True), stats, arm)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite autonomous H16 training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if any(parameter.grad is not None for parameter in ae.parameters()):
                raise ValueError("Frozen AE acquired gradient")
            optimizer.step()
            optimizer_steps += 1
            total += float(loss.detach()) * len(pairs)
        if epoch % 2 == 0:
            check = validation(model, arm, val, stats, ae, norm, folder, epoch)
            score = check["equal_source_h200_r2"]
            if check["eligible"] and (best_score is None or score > best_score + 1e-4):
                best_epoch, best_score, selected = epoch, score, f"selected_epoch_{epoch:03d}.pt"
                save_torch(folder / selected, {"model_state_dict": copy.deepcopy(model.state_dict()),
                             "arm": arm, "seed": seed, "epoch": epoch,
                             "optimizer_steps": optimizer_steps, "selection_score": score,
                             "validation_check_sha256": sha(folder / "validation" /
                                                            f"epoch_{epoch:03d}/check.json")})
            if best_epoch is not None:
                scheduler.step(score if check["eligible"] else -1e12)
            check["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
            checks.append(check)
        training_history.append({"epoch": epoch, "train_full16_mse": total / len(order),
                                 "optimizer_steps": optimizer_steps,
                                 "lr": optimizer.param_groups[0]["lr"],
                                 "training_order_sha256": order_digest.hexdigest()})
        save_recovery(folder, arm, seed, epoch, model, optimizer, scheduler, order,
                      training_history, checks, best_epoch, best_score, selected)
        print("FIT", arm, seed, epoch, best_epoch, best_score, flush=True)
    if selected is None:
        raise ValueError("No eligible validation checkpoint; no fallback")
    last_epoch = training_history[-1]["epoch"]
    save_torch(folder / "terminal.pt", {"model_state_dict": model.state_dict(),
               "arm": arm, "seed": seed, "epoch": last_epoch,
               "optimizer_steps": optimizer_steps})
    selected_check = next(c for c in checks if c["epoch"] == best_epoch)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "arm": arm, "seed": seed, "completed_epoch": last_epoch,
               "termination": termination, "selected_epoch": best_epoch,
               "selected_equal_source_h200_r2": best_score,
               "selected_h200_by_source": selected_check["h200_r2_by_source"],
               "selected_h200_counts": selected_check["h200_counts"],
               "selected_checkpoint": selected, "selected_checkpoint_sha256": sha(folder / selected),
               "selected_validation_check_sha256": sha(folder / "validation" /
                                                        f"epoch_{best_epoch:03d}/check.json"),
               "selected_per_network_sha256": selected_check["per_network_sha256"],
               "selected_source_horizon_sha256": selected_check["source_horizon_sha256"],
               "terminal_sha256": sha(folder / "terminal.pt"),
               "training_history_sha256": sha(folder / "training_history.json"),
               "validation_history_sha256": sha(folder / "validation_history.json"),
               "cache_receipt_sha256": sha(OUT / "cache/receipt.json"),
               "frozen_ae_sha256": P["frozen_ae"]["sha256"],
               "initial_state_sha256": init_hashes,
               "parameter_counts": parameter_counts,
               "paired_gru_initial_state_identical": True,
               "protocol_sha256": sha(CODE / "protocol.json"),
               "code_manifest_sha256": sha(CODE / "manifest.json"),
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "final_test_used": False}
    dump(folder / "fit_completed.json", receipt)
    print("FIT_COMPLETE", arm, seed, best_epoch, best_score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prep", "fit"))
    parser.add_argument("arm", nargs="?", choices=P["arms"])
    parser.add_argument("seed", nargs="?", type=int, choices=P["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if args.action == "prep":
        if args.arm is not None or args.seed is not None:
            parser.error("prep has no arm or seed")
        prepare()
    else:
        if args.arm is None or args.seed is None:
            parser.error("fit requires arm and seed")
        fit(args.arm, args.seed)
