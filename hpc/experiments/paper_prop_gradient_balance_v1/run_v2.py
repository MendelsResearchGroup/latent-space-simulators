"""Matched balanced-source H8 latent propagator fits on the PC."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_prop_gradient_balance_v1"
P = json.loads((CODE / "protocol.json").read_text())
ORIGINAL = ROOT / "notebooks/results/paper_latent_h8_v1/code_v1/run.py"
SOURCES = tuple(P["sources"])
STARTS = tuple(range(2, 492))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    if sha(ROOT / P["frozen_recipe"]) != P["frozen_recipe_sha256"]:
        raise ValueError("Frozen H8 protocol changed")
    metaforge_src = ROOT.parent / "lss-dependencies/MetaForge/src"
    if not (metaforge_src / "legacy_graph_utils.py").is_file():
        raise FileNotFoundError(metaforge_src / "legacy_graph_utils.py")
    if sha(metaforge_src / "legacy_graph_utils.py") != "8b7a79fc790ae2c0650aeb7e2c1dc47bcc302fb53c4aaac3b11b83e8d680d07a":
        raise ValueError("Pinned legacy graph helper changed")
    sys.path.insert(0, str(metaforge_src))
    H = imported("paper_gradient_balance_h8", ORIGINAL)
    H.verify_code_snapshot()
    R = H.frozen_modules()
    train, val, stats, ae, norm, cache_sha = H.load_prepared(R)
    if len(train) != 120 or len(val) != 80:
        raise ValueError("Frozen cache network count changed")
    for source in SOURCES:
        if [r["trajectory_id"] for r in train if r["source"] == source] != list(range(60)):
            raise ValueError("Training split changed")
        if [r["trajectory_id"] for r in val if r["source"] == source] != list(range(60, 100)):
            raise ValueError("Validation split changed")
    return H, R, train, val, stats, ae, norm, cache_sha


def source_gradient(H, R, model, train, examples, stats):
    parameters = tuple(model.parameters())
    model.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for start in range(0, len(examples), 16):
        part = examples[start:start + 16]
        _, loss = H.losses(R, model, H.examples_batch(R, train, part, True), stats)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite source H8 loss")
        (loss * (len(part) / len(examples))).backward()
        loss_sum += float(loss.detach()) * len(part)
    gradient = [p.grad.detach().clone() if p.grad is not None else None for p in parameters]
    if not all(bool(torch.isfinite(g).all()) for g in gradient if g is not None):
        raise FloatingPointError("Nonfinite source gradient")
    return gradient, loss_sum / len(examples)


def combine_gradients(node, stiffness, arm):
    dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(node, stiffness)
              if a is not None and b is not None)
    node_sq = sum(float(g.double().square().sum()) for g in node if g is not None)
    stiff_sq = sum(float(g.double().square().sum()) for g in stiffness if g is not None)
    node_norm, stiff_norm = node_sq ** .5, stiff_sq ** .5
    cosine = dot / (node_norm * stiff_norm) if node_norm and stiff_norm else None
    conflict = dot < 0 and node_sq > 0 and stiff_sq > 0
    if arm == "conflict_projection" and conflict:
        result = [None if a is None and b is None else
                  ((a if a is not None else torch.zeros_like(b)) - dot / stiff_sq * (b if b is not None else torch.zeros_like(a)) +
                   (b if b is not None else torch.zeros_like(a)) - dot / node_sq * (a if a is not None else torch.zeros_like(b))) * .5
                  for a, b in zip(node, stiffness)]
    elif arm == "balanced_mean" or arm == "conflict_projection":
        result = [None if a is None and b is None else
                  ((a if a is not None else torch.zeros_like(b)) +
                   (b if b is not None else torch.zeros_like(a))) * .5
                  for a, b in zip(node, stiffness)]
    else:
        raise ValueError(arm)
    return result, {"conflict": conflict, "node_grad_norm": node_norm,
                    "stiffness_grad_norm": stiff_norm, "cosine": cosine, "dot": dot}


def evaluate(H, R, model, val, stats, ae, norm, folder, epoch, steps):
    diagnostic = H.state_diagnostic(R, model, val, stats)
    response = H.response_check(R, epoch, steps, model, val, stats, ae, norm, folder)
    rows = pd.read_csv(folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv")
    h200 = rows[rows.horizon.eq(200)].set_index("source")
    source_scores = {source: float(h200.loc[source, "p_ratio_r2"]) for source in SOURCES}
    scores = {"equal_mean": .5 * source_scores[SOURCES[0]] + .5 * source_scores[SOURCES[1]],
              "stiffness_priority": .25 * source_scores[SOURCES[0]] + .75 * source_scores[SOURCES[1]]}
    if not response["eligible"]:
        scores = {name: None for name in scores}
    response.update({"scores": scores, "h200_source_scores": source_scores,
                     "val_one_step_loss": diagnostic["one_step"],
                     "val_h8_loss": diagnostic["h8"],
                     "state_loss_by_source": diagnostic["by_source"]})
    return response


def fit(arm: str, seed: int):
    if arm not in P["arms"] or seed not in P["seeds"]:
        raise ValueError((arm, seed))
    torch.set_num_threads(6)
    H, R, train, val, stats, ae, ae_norm, cache_sha = dependencies()
    R.seed_everything(seed)
    model = R.RollingHistoryGraphPropagator(attention=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "validation").mkdir(exist_ok=True)
    recipe = {"arm": arm, "seed": seed,
        "protocol_sha256": sha(CODE / "protocol.json"), "runner_sha256": sha(CODE / "run_v2.py"),
        "frozen_h8_runner_sha256": sha(ORIGINAL), "cache_receipt_sha256": cache_sha,
        "legacy_graph_utils_sha256": "8b7a79fc790ae2c0650aeb7e2c1dc47bcc302fb53c4aaac3b11b83e8d680d07a",
        "frozen_ae_sha256": H.P["latent_predictor"]["frozen_ae_sha256"],
        "host": platform.node(), "python": sys.version, "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_windows_per_source": 29400, "batch_per_source": 32,
        "response_in_validation_selection_only": True}
    recipe_path = folder / "recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Resume recipe changed")
    else:
        dump(recipe_path, recipe)
    # The source order is fixed; each source is shuffled independently per epoch.
    source_rows = {source: [(i, t) for i, item in enumerate(train)
                            if item["source"] == source for t in STARTS] for source in SOURCES}
    if any(len(rows) != 29400 for rows in source_rows.values()):
        raise ValueError("Source window count changed")
    best = {"equal_mean": {"score": None, "epoch": None},
            "stiffness_priority": {"score": None, "epoch": None}}
    history, validation = [], []
    steps = 0
    start_time = time.monotonic()
    resume = folder / "resume.pt"

    def checkpoint(completed_epoch):
        H.save_atomic(resume, {"completed_epoch": completed_epoch, "steps": steps,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "best": best,
            "history": history, "validation": validation, "source_rows": source_rows,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "recipe_sha256": sha(recipe_path)})

    def check(epoch):
        nonlocal validation
        response = evaluate(H, R, model, val, stats, ae, ae_norm, folder, epoch, steps)
        response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
        for name, score in response["scores"].items():
            if score is not None and (best[name]["score"] is None or score > best[name]["score"] + 1e-4):
                best[name] = {"score": score, "epoch": epoch}
                H.save_atomic(folder / f"best_{name}.pt", {
                    "model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                    "epoch": epoch, "optimizer_steps": steps,
                    "criterion": f"validation_h200_{name}_physical_p_ratio_r2_full40_each",
                    "value": score, "h200_source_scores": response["h200_source_scores"]})
        if best["equal_mean"]["score"] is not None:
            scheduler.step(response["scores"]["equal_mean"] if response["eligible"] else -1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        validation.append(response)
        dump(folder / "validation_history.json", validation)
        return response

    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["recipe_sha256"] != sha(recipe_path):
            raise ValueError("Resume inputs changed")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        best, history, validation = saved["best"], saved["history"], saved["validation"]
        source_rows, steps = saved["source_rows"], saved["steps"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        first_epoch = saved["completed_epoch"] + 1
    else:
        if (folder / "validation_history.json").exists():
            raise RuntimeError("Validation exists without a restart checkpoint")
        initial = check(0)
        history.append({"epoch": 0, "optimizer_steps": 0, "train_h8_loss": None,
                        "val_one_step_loss": initial["val_one_step_loss"],
                        "val_h8_loss": initial["val_h8_loss"], "lr": optimizer.param_groups[0]["lr"]})
        checkpoint(0)
        first_epoch = 1
    for epoch in range(first_epoch, 201):
        for source in SOURCES:
            random.shuffle(source_rows[source])
        batch_count = 0
        sum_losses = {source: 0.0 for source in SOURCES}
        diagnostics = []
        model.train()
        for cursor in range(0, 29400, 32):
            tick = time.monotonic() if steps == 0 else None
            chunks = {source: source_rows[source][cursor:cursor+32] for source in SOURCES}
            grads = {}
            for source in SOURCES:
                grads[source], loss = source_gradient(H, R, model, train, chunks[source], stats)
                sum_losses[source] += loss * len(chunks[source])
            combined, info = combine_gradients(grads[SOURCES[0]], grads[SOURCES[1]], arm)
            optimizer.zero_grad(set_to_none=True)
            for parameter, gradient in zip(model.parameters(), combined):
                parameter.grad = gradient
            clip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            batch_count += 1
            diagnostics.append(info)
            if steps == 1:
                dump(folder / "first_batch_resource.json", {
                    "status": "passed", "source_batch_sizes": {s: len(chunks[s]) for s in SOURCES},
                    "gradient_norm_before_clip": float(clip_norm), "batch_wall_seconds": time.monotonic()-tick,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        check_result = check(epoch) if epoch % 2 == 0 else None
        means = {source: sum_losses[source] / 29400 for source in SOURCES}
        row = {"epoch": epoch, "optimizer_steps": steps,
               "train_h8_loss": .5 * sum(means.values()),
               "train_node_h8_loss": means[SOURCES[0]], "train_stiffness_h8_loss": means[SOURCES[1]],
               "conflict_fraction": np.mean([v["conflict"] for v in diagnostics]),
               "node_grad_norm_mean": np.mean([v["node_grad_norm"] for v in diagnostics]),
               "stiffness_grad_norm_mean": np.mean([v["stiffness_grad_norm"] for v in diagnostics]),
               "cosine_mean": np.mean([v["cosine"] for v in diagnostics if v["cosine"] is not None]),
               "val_one_step_loss": check_result["val_one_step_loss"] if check_result else None,
               "val_h8_loss": check_result["val_h8_loss"] if check_result else None,
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        checkpoint(epoch)
        print(arm, seed, epoch, steps, best, flush=True)
        latest = max(value["epoch"] for value in best.values() if value["epoch"] is not None) if any(
            value["epoch"] is not None for value in best.values()) else None
        if epoch % 2 == 0 and latest is not None and epoch - latest >= 20:
            break
    selected = {name: {**value, "checkpoint_sha256": sha(folder / f"best_{name}.pt")}
                for name, value in best.items() if value["score"] is not None}
    if len(selected) != 2:
        raise RuntimeError("No eligible checkpoint for both validation readouts")
    dump(folder / "selected_frozen.json", {"status": "frozen_before_heldout", "arm": arm,
        "seed": seed, "selected": selected, "protocol_sha256": sha(CODE / "protocol.json"),
        "runner_sha256": sha(CODE / "run_v2.py"), "heldout_used_for_selection": False,
        "final_test_used": False})
    dump(folder / "fit_completed.json", {"status": "completed", "arm": arm, "seed": seed,
        "last_epoch": epoch, "optimizer_steps": steps, "selected": selected,
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "training_history_sha256": sha(folder / "training_history.csv"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": time.monotonic()-start_time})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=P["arms"])
    parser.add_argument("--seed", required=True, type=int, choices=P["seeds"])
    args = parser.parse_args()
    fit(args.arm, args.seed)
