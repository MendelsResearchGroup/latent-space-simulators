"""Paper delta propagator with two predeclared raw-increment scaling arms."""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import sys
from pathlib import Path

import torch

from hpc.experiments.lens_invariant_paper_v1 import prop as baseline


ARMS = ("raw_delta", "raw_all")


def _predict(model, stats, z, c, arm):
    if arm == "raw_delta":
        z = (z-stats["z_mean"])/stats["z_std"]
        c = (c-stats["context_mean"])/stats["context_std"]
    elif arm != "raw_all":
        raise ValueError(f"Unknown raw-increment arm: {arm}")
    return model(z, c)


@torch.no_grad()
def rollout(model, stats, data, arm):
    z, c = data["z"], data["context"]
    if z.device.type != "cuda" or c.device.type != "cuda" or z.ndim != 3 or z.shape[2] != 2 or z.shape[1] < 1 or c.shape != (len(z), 16):
        raise ValueError("Invalid CUDA rollout inputs")
    current = z[:, 0]
    frames = [current]
    for _ in range(199):
        current = current + _predict(model, stats, current, c, arm)
        frames.append(current)
    return torch.stack(frames, dim=1)


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


@torch.no_grad()
def _evaluate(model, stats, val, assess, epoch, arm):
    z, c = val["z"], val["context"]
    n = len(z)//2
    sources = baseline._sources(val)
    target = z[:, 1:]-z[:, :-1]
    prediction = _predict(model, stats, z[:, :-1].reshape(-1, 2),
                          c[:, None].expand(-1, 499, -1).reshape(-1, 16), arm)
    prediction = prediction.reshape_as(target)
    path = rollout(model, stats, val, arm)
    finite = bool(torch.isfinite(prediction).all() and torch.isfinite(path).all())
    physical = assess(path) if finite else None
    one_raw = (prediction-target).square().mean((1, 2))
    one_std = ((prediction-target)/stats["dz_std"]).square().mean((1, 2))
    state_raw = (path-z[:, :200]).square().mean((1, 2))
    state_std = ((path-z[:, :200])/stats["z_std"]).square().mean((1, 2))
    metrics = {}
    eligible = finite
    for source, sl in zip(sources, (slice(0, n), slice(n, 2*n))):
        item = physical[source] if physical is not None else dict(valid=0, total=n, r2=None)
        valid, total = int(item["valid"]), int(item["total"])
        r2 = None if item["r2"] is None else _finite(item["r2"])
        if valid != n or total != n or r2 is None:
            eligible = False
        metrics[source] = dict(one_step_raw_mse=_finite(one_raw[sl].mean()),
                               one_step_standardized_mse=_finite(one_std[sl].mean()),
                               rollout_state_raw_mse=_finite(state_raw[sl].mean()),
                               rollout_state_standardized_mse=_finite(state_std[sl].mean()),
                               valid=valid, total=total, rollout_p_r2=r2)
    score = float(sum(metrics[s]["rollout_p_r2"] for s in sources)/2) if eligible else None
    return dict(epoch=epoch, sources=metrics, eligible=eligible,
                selection_score=score, nonfinite_prediction=not finite)


def fit(folder: Path, seed: int, train, val, assess, arm: str):
    if arm not in ARMS:
        raise ValueError(arm)
    baseline._check(train)
    baseline._check(val)
    if baseline._sources(train) != baseline._sources(val):
        raise ValueError("Training and validation source families differ")
    folder = Path(folder)
    if not folder.is_dir() or not (folder/"recipe.json").is_file():
        raise FileNotFoundError(folder/"recipe.json")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = baseline._model()
    stats = baseline._stats(train)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    n = len(train["z"])//2
    dz = train["z"][:, 1:]-train["z"][:, :-1]
    rows = []
    best_score, best_epoch, best_state, stale = -math.inf, None, None, 0
    for epoch in range(201):
        if epoch % 2 == 0:
            model.eval()
            row = _evaluate(model, stats, val, assess, epoch, arm)
            score = row["selection_score"]
            improved = score is not None and (best_epoch is None or score > best_score+1e-4)
            row["selected"] = improved
            rows.append(row)
            if improved:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 2
            progress = dict(seed=seed, arm=arm, host=platform.node(), python=sys.executable,
                            pid=os.getpid(), evaluations=rows, current_best_epoch=best_epoch,
                            current_best_score=None if best_epoch is None else best_score)
            (folder/"prop_history.json").write_text(json.dumps(progress, indent=2, allow_nan=False)+"\n")
            print(f"prop arm={arm} seed={seed} epoch={epoch} score={score} selected={improved}", flush=True)
            if best_epoch is not None and stale >= 20:
                break
        if epoch == 200:
            break
        model.train()
        left = torch.randperm(n*499, device="cuda")
        right = torch.randperm(n*499, device="cuda")+n*499
        for start in range(0, n*499, 16):
            indices = torch.cat((left[start:start+16], right[start:start+16]))
            network, time = indices//499, indices%499
            prediction = _predict(model, stats, train["z"][network, time],
                                  train["context"][network], arm)
            loss = (prediction-dz[network, time]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite raw training loss at epoch {epoch}, batch {start}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    selection = ("equal mean validation autonomous physical p R2, both sources fully valid; "
                 "every two epochs from epoch 0, strict gain >1e-4, earliest tie, patience20")
    record = dict(seed=seed, arm=arm, host=platform.node(), python=sys.executable,
                  pid=os.getpid(), selection=selection, best_epoch=best_epoch,
                  best_score=None if best_epoch is None else best_score, evaluations=rows)
    (folder/"prop_history.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    if best_state is None:
        raise RuntimeError("No eligible validation rollout checkpoint")
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    torch.save(dict(seed=seed, arm=arm, epoch=best_epoch, score=best_score,
                    model_state_dict={key: value.cpu() for key, value in best_state.items()},
                    stats={key: value.cpu() for key, value in stats.items()},
                    selection=selection), folder/"prop.pt")
    return model, stats
