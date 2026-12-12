"""Dimension-generic replay of the frozen spatial-JEPA H8 propagator recipe."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ("node_mixed", "stiffness_mixed")
HORIZONS = (50, 100, 150, 200)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _model_class():
    path = ROOT / "src/lss/dynamics/history_graph_propagator.py"
    spec = importlib.util.spec_from_file_location("jepa_width_history_graph_propagator", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RollingHistoryGraphPropagator


def _tokens(records, indices, *, train):
    values = [records[i]["h0"] if train else records[i]["record"]["h0"] for i in indices]
    lengths = torch.tensor([len(x) for x in values])
    padded = pad_sequence(values, batch_first=True)
    mask = torch.arange(padded.shape[1])[None] >= lengths[:, None]
    if padded.shape[-1] != 16 or bool(mask.all(1).any()):
        raise ValueError("Invalid reference-node tokens")
    return padded, mask


def _batch(records, examples, *, train, dim):
    indices = [i for i, _ in examples]
    window = torch.stack([records[i]["z"][t-2:t+1] for i, t in examples])
    truth = torch.stack([records[i]["z"][t+1:t+9] for i, t in examples])
    context = torch.stack([records[i]["context"] for i in indices])
    tokens, mask = _tokens(records, indices, train=train)
    if window.shape != (len(examples), 3, dim) or truth.shape != (len(examples), 8, dim):
        raise ValueError("H8 cached latent shape changed")
    return window, truth, context, tokens, mask


def _context(model, context, tokens, mask, stats):
    return ((context - stats["context_mean"]) / stats["context_std"],
            model.encode_tokens(tokens, mask))


def _step(model, window, context, stats, tokens, mask):
    delta = model((window - stats["z_mean"]) / stats["z_std"], context,
                  encoded_tokens=tokens, padding_mask=mask)
    return window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]


def _losses(model, batch, stats):
    window, truth, context, tokens, mask = batch
    context, encoded = _context(model, context, tokens, mask, stats)
    errors = []
    for k in range(8):
        following = _step(model, window, context, stats, encoded, mask)
        errors.append(((following - truth[:, k]) / stats["dz_std"]).square().mean())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def rollout_paths(model, records, stats, ae, norm, R):
    """Return the same (record, physical truth, physical prediction) triples as R."""
    model.eval()
    window = torch.stack([item["z"][:3] for item in records])
    context = torch.stack([item["context"] for item in records])
    tokens, mask = _tokens(records, list(range(len(records))), train=False)
    context, encoded = _context(model, context, tokens, mask, stats)
    future = []
    for _ in range(3, 201):
        following = _step(model, window, context, stats, encoded, mask)
        future.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    future = torch.stack(future, dim=1)
    paths = []
    for i, item in enumerate(records):
        record = item["record"]
        decoded = R.L.decode_many(ae, norm, record, future[i])
        positions = torch.cat((record["positions"][:3], decoded), dim=0)
        truth = R.M.physical_truth(record)
        physical = R.M.physical_xy(record, positions)
        physical[:3] = truth[:3]
        paths.append((record, truth, physical))
    return paths


@torch.no_grad()
def _state_diagnostic(model, val, stats, dim):
    model.eval()
    starts = np.rint(np.linspace(2, 192, 16)).astype(int).tolist()
    by_source = {}
    for source in SOURCES:
        indices = [i for i, item in enumerate(val) if item["source"] == source]
        examples = [(i, t) for i in indices for t in starts]
        one_sum = h8_sum = 0.0
        for start in range(0, len(examples), 64):
            part = examples[start:start+64]
            one, h8 = _losses(model, _batch(val, part, train=False, dim=dim), stats)
            one_sum += float(one) * len(part)
            h8_sum += float(h8) * len(part)
        by_source[source] = {"one_step": one_sum / len(examples), "h8": h8_sum / len(examples)}
    return {"starts": starts, "by_source": by_source,
            "one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "h8": float(np.mean([v["h8"] for v in by_source.values()]))}


@torch.no_grad()
def _validation(epoch, model, val, stats, ae, norm, R, folder):
    paths = rollout_paths(model, val, stats, ae, norm, R)
    rows, summary = R.score_physical_paths(paths, HORIZONS)
    target = folder / "prop_validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / "per_network.csv", index=False)
    summary.to_csv(target / "source_horizon.csv", index=False)
    h200 = summary[summary.horizon.eq(200)].set_index("source")
    finite_paths = {source: sum(bool(np.isfinite(pred).all()) for record, _, pred in paths
                                if record["source"] == source) for source in SOURCES}
    eligible = set(h200.index) == set(SOURCES) and all(
        int(h200.loc[s, "total"]) == 40 and int(h200.loc[s, "true_valid"]) == 40
        and int(h200.loc[s, "valid"]) == 40 and finite_paths[s] == 40
        and np.isfinite(h200.loc[s, "p_ratio_r2"]) for s in SOURCES)
    return {"epoch": epoch, "eligible": bool(eligible),
            "score": float(h200.p_ratio_r2.mean()) if eligible else None,
            "h200_counts": {s: {k: int(h200.loc[s, k]) for k in ("valid", "total", "true_valid")}
                            for s in SOURCES},
            "finite_paths": finite_paths,
            "per_network_sha256": _sha(target / "per_network.csv"),
            "source_horizon_sha256": _sha(target / "source_horizon.csv")}


def fit(folder: Path, seed: int, train: list, val: list, stats: dict, ae, norm, R):
    """Fit H8 with the frozen paired-seed recipe and return the selected CPU model."""
    folder = Path(folder)
    if (folder / "prop_completed.json").exists() or (folder / "selected_prop.pt").exists():
        raise FileExistsError("A propagator fit already exists in this folder")
    if len(train) != 120 or len(val) != 80:
        raise ValueError("Expected 60 training and 40 validation networks per source")
    if [sum(item["source"] == s for item in train) for s in SOURCES] != [60, 60]:
        raise ValueError("Training source counts/order changed")
    if [sum(item["source"] == s for item in val) for s in SOURCES] != [40, 40]:
        raise ValueError("Validation source counts changed")
    if any(item["source"] != SOURCES[i // 60] for i, item in enumerate(train)):
        raise ValueError("Frozen training source order changed")
    dim = int(train[0]["z"].shape[-1])
    if dim != 4 or any(item["z"].shape != (500, dim) for item in train):
        raise ValueError("This width study requires 500-frame 4D training latents")
    if any(item["z"].shape != (201, dim) for item in val):
        raise ValueError("Expected 201-frame 4D validation latents")
    if any(stats[k].shape != (dim,) for k in ("z_mean", "z_std", "dz_mean", "dz_std")):
        raise ValueError("Training normalization has wrong latent dimension")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    ae.cpu().eval().requires_grad_(False)
    norm = {k: v.cpu() for k, v in norm.items()}
    started = time.monotonic()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = _model_class()(attention=True, latent_dim=dim).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    source_rows = {s: [(i, t) for i in range(j * 60, (j + 1) * 60) for t in range(2, 492)]
                   for j, s in enumerate(SOURCES)}
    best_score = best_epoch = last_improvement = None
    history = []
    for epoch in range(201):
        if epoch:
            for source in SOURCES:
                random.Random(seed * 1000003 + epoch * 2 + SOURCES.index(source)).shuffle(source_rows[source])
            model.train()
            totals = [0.0, 0.0]
            for cursor in range(0, 29400, 32):
                examples = source_rows[SOURCES[0]][cursor:cursor+32] + source_rows[SOURCES[1]][cursor:cursor+32]
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, len(examples), 8):
                    part = examples[start:start+8]
                    one, h8 = _losses(model, _batch(train, part, train=True, dim=dim), stats)
                    (h8 * len(part) / len(examples)).backward()
                    totals[0] += float(one.detach()) * len(part)
                    totals[1] += float(h8.detach()) * len(part)
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if epoch == 1 and cursor == 0:
                    _dump(folder / "prop_first_optimizer_receipt.json", {
                        "gradient_norm": float(gradient), "effective_batch": len(examples),
                        "microbatch": 8, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            train_loss = {"one_step": totals[0] / 58800, "h8": totals[1] / 58800}
        else:
            train_loss = None
        if epoch % 2 == 0:
            response = _validation(epoch, model, val, stats, ae, norm, R, folder)
            response["state_diagnostic"] = _state_diagnostic(model, val, stats, dim)
            if response["eligible"] and (best_score is None or response["score"] > best_score + 1e-4):
                best_score, best_epoch, last_improvement = response["score"], epoch, epoch
                torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "epoch": epoch,
                            "validation_h200_mean_r2": best_score,
                            "propagator_code_sha256": _sha(Path(__file__))}, folder / "selected_prop.pt")
        else:
            response = None
        history.append({"epoch": epoch, "train": train_loss, "validation": response,
                        "best_epoch": best_epoch, "best_score": best_score})
        _dump(folder / "prop_history.json", history)
        print("PROP_WIDTH", seed, epoch, best_score, flush=True)
        if last_improvement is not None and epoch % 2 == 0 and epoch - last_improvement >= 20:
            break
    if best_epoch is None:
        _dump(folder / "prop_completed.json", {"status": "selection_failure", "seed": seed,
                                                "reason": "No eligible h200 validation checkpoint"})
        raise RuntimeError("No eligible h200 validation checkpoint")
    checkpoint = folder / "selected_prop.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    model.cpu().eval().requires_grad_(False)
    _dump(folder / "prop_completed.json", {"status": "completed", "seed": seed,
        "latent_dim": dim, "selected_epoch": best_epoch, "validation_h200_mean_r2": best_score,
        "selected_prop_sha256": _sha(checkpoint), "history_sha256": _sha(folder / "prop_history.json"),
        "propagator_code_sha256": _sha(Path(__file__)), "model_code_sha256": _sha(ROOT / "src/lss/dynamics/history_graph_propagator.py"),
        "response_informed_validation_selection": True, "heldout_evaluated": False,
        "host": platform.node(), "environment": sys.executable,
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return model
