"""Response selected, frozen AE40 latent propagator. No held-out data access."""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import sys
from pathlib import Path

import torch

from lss.dynamics.propagator import DeltaLatentDynamicsMLP

SOURCE_PAIRS = (("node_low", "stiffness_low"), ("node_mixed", "stiffness_mixed"))


def _model():
    return DeltaLatentDynamicsMLP(2, 64, context_dim=16, graph_context_dim=16,
                                  context_include_temperature=False, context_pool_mode="mean").cuda()


def _check(data):
    z, c, identity = data["z"], data["context"], data["identity"]
    n = len(z)
    if n < 2 or n > 120 or n % 2 or z.shape != (n, 500, 2) or c.shape != (n, 16):
        raise ValueError("Expected balanced CUDA z[n,500,2] and context[n,16]")
    if z.device.type != "cuda" or c.device.type != "cuda" or not torch.isfinite(z).all() or not torch.isfinite(c).all():
        raise ValueError("Expected finite CUDA arrays")
    if len(identity) != n or not any([str(x[0]) for x in identity] == [a] * (n//2) + [b] * (n//2)
                                      for a, b in SOURCE_PAIRS):
        raise ValueError("Expected node then stiffness identities")


def _sources(data):
    n = len(data["z"])//2
    return str(data["identity"][0][0]), str(data["identity"][n][0])


def _finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(data):
    z, c = data["z"], data["context"]
    dz = z[:, 1:] - z[:, :-1]
    return {"z_mean": z.mean((0, 1)), "z_std": z.std((0, 1), unbiased=False).clamp_min(1e-6),
            "dz_mean": dz.mean((0, 1)), "dz_std": dz.std((0, 1), unbiased=False).clamp_min(1e-6),
            "context_mean": c.mean(0), "context_std": c.std(0, unbiased=False).clamp_min(1e-6)}


def _predict(model, stats, z, c):
    zn = (z - stats["z_mean"]) / stats["z_std"]
    cn = (c - stats["context_mean"]) / stats["context_std"]
    return model(zn, cn) * stats["dz_std"] + stats["dz_mean"]


@torch.no_grad()
def rollout(model, stats, data):
    """Autonomous frames 0..199, initialized from the exact observed frame zero."""
    z, c = data["z"], data["context"]
    if z.device.type != "cuda" or c.device.type != "cuda" or z.ndim != 3 or z.shape[2] != 2 or z.shape[1] < 1 or c.shape != (len(z), 16):
        raise ValueError("Invalid CUDA rollout inputs")
    current = z[:, 0]
    frames = [current]
    for _ in range(199):
        current = current + _predict(model, stats, current, c)
        frames.append(current)
    return torch.stack(frames, dim=1)


@torch.no_grad()
def _evaluate(model, stats, val, assess, epoch):
    z, c = val["z"], val["context"]
    n = len(z)//2
    prediction = _predict(model, stats, z[:, :-1].reshape(-1, 2), c[:, None].expand(-1, 499, -1).reshape(-1, 16))
    target = z[:, 1:] - z[:, :-1]
    one = ((prediction.reshape_as(target) - target) / stats["dz_std"]).square().mean((1, 2))
    path = rollout(model, stats, val)
    state = ((path - z[:, :200]) / stats["z_std"]).square().mean((1, 2))
    physical = assess(path)
    metrics = {}
    eligible = True
    sources = _sources(val)
    for src, sl in zip(sources, (slice(0, n), slice(n, 2*n))):
        item = physical[src]
        valid = int(item["valid"])
        total = int(item["total"])
        r2 = None if item["r2"] is None else _finite_or_none(item["r2"])
        if total != n or valid != n or r2 is None:
            eligible = False
        metrics[src] = {"one_step_standardized_mse": _finite_or_none(one[sl].mean()),
                        "rollout_state_standardized_mse": _finite_or_none(state[sl].mean()),
                        "valid": valid, "total": total, "rollout_p_r2": r2}
    return {"epoch": epoch, "sources": metrics, "eligible": eligible,
            "selection_score": float(sum(metrics[s]["rollout_p_r2"] for s in sources)/2) if eligible else None}


def fit(folder, seed, train, val, assess):
    """Fit one shared model; select on validation autonomous physical p R²."""
    _check(train)
    _check(val)
    if _sources(train) != _sources(val):
        raise ValueError("Training and validation source families differ")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = _model()
    stats = _stats(train)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    n = len(train["z"])//2
    dz = train["z"][:, 1:] - train["z"][:, :-1]
    rows = []
    best_score = -math.inf
    best_epoch = None
    best_state = None
    stale = 0
    for epoch in range(201):
        if epoch % 2 == 0:
            model.eval()
            row = _evaluate(model, stats, val, assess, epoch)
            score = row["selection_score"]
            improved = score is not None and (best_epoch is None or score > best_score + 1e-4)
            row["selected"] = improved
            rows.append(row)
            if improved:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 2
            progress = {"seed": seed, "host": platform.node(), "python": sys.executable,
                        "pid": os.getpid(), "evaluations": rows, "current_best_epoch": best_epoch,
                        "current_best_score": None if best_epoch is None else best_score}
            (folder / "prop_history.json").write_text(json.dumps(progress, indent=2, allow_nan=False) + "\n")
            print(f"prop seed={seed} epoch={epoch} score={score} selected={improved}", flush=True)
            if best_epoch is not None and stale >= 20:
                break
        if epoch == 200:
            break
        model.train()
        left = torch.randperm(n*499, device="cuda")
        right = torch.randperm(n*499, device="cuda") + n*499
        for start in range(0, n*499, 16):
            indices = torch.cat((left[start:start+16], right[start:start+16]))
            network = indices // 499
            time = indices % 499
            prediction = _predict(model, stats, train["z"][network, time], train["context"][network])
            loss = (((prediction - dz[network, time]) / stats["dz_std"])**2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    record = {"seed": seed, "host": platform.node(), "python": sys.executable, "pid": os.getpid(),
              "selection": "equal mean validation autonomous physical p R2, both sources fully valid; every two epochs, strict gain >1e-4, earliest tie, patience20",
              "best_epoch": best_epoch, "best_score": None if best_epoch is None else best_score,
              "evaluations": rows}
    (folder / "prop_history.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if best_state is None:
        raise RuntimeError("No eligible validation rollout checkpoint")
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    torch.save({"seed": seed, "epoch": best_epoch, "score": best_score,
                "model_state_dict": {k: v.cpu() for k, v in best_state.items()},
                "stats": {k: v.cpu() for k, v in stats.items()}, "selection": record["selection"]}, folder / "prop.pt")
    return model, stats
