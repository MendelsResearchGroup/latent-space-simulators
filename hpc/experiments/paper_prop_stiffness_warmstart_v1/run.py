"""Frozen H8 propagator source balance follow-up on the PC."""
from __future__ import annotations

import argparse
import copy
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

from hpc.experiments.paper_prop_gradient_balance_v1 import run_v2 as G
from hpc.experiments.paper_prop_source_balance_v2 import run as V

ROOT = G.ROOT
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_prop_stiffness_warmstart_v1"
P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
EPS = 1e-12


def dependencies():
    if G.sha(ROOT / P["base_protocol"]) != P["base_protocol_sha256"]:
        raise ValueError("Base balanced-source protocol changed")
    if G.sha(G.CODE / "run_v2.py") != P["base_runner_sha256"]:
        raise ValueError("Base balanced-source runner changed")
    if G.sha(ROOT / P["frozen_recipe"]) != P["frozen_recipe_sha256"]:
        raise ValueError("Frozen H8 protocol changed")
    return G.dependencies()


def warmstart(seed, model, stats):
    folder = V.OUT / f"stiffness_only_s{seed}"
    frozen_path = folder / "selected_frozen.json"
    completed_path = folder / "fit_completed.json"
    frozen = json.loads(frozen_path.read_text())
    completed = json.loads(completed_path.read_text())
    if (frozen["status"] != "frozen_before_heldout" or frozen["seed"] != seed
            or frozen["arm"] != "stiffness_only" or frozen["heldout_used_for_selection"]
            or frozen["final_test_used"] or completed["status"] != "completed"
            or completed["selected"] != frozen["selected"]
            or frozen["protocol_sha256"] != G.sha(V.CODE / "protocol.json")
            or frozen["runner_sha256"] != G.sha(V.CODE / "run.py")
            or completed["validation_history_sha256"] != G.sha(folder / "validation_history.json")
            or completed["training_history_sha256"] != G.sha(folder / "training_history.csv")):
        raise ValueError(f"Warmstart receipt changed: {folder}")
    selected = frozen["selected"]["stiffness_only"]
    path = folder / "best_stiffness_only.pt"
    if G.sha(path) != selected["checkpoint_sha256"]:
        raise ValueError(f"Warmstart checkpoint changed: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["epoch"] != selected["epoch"] or abs(state["value"]-selected["score"]) > 1e-12:
        raise ValueError(f"Warmstart selection changed: {path}")
    for key, value in stats.items():
        check = state["stats"][key]
        if not (torch.equal(value, check) if isinstance(value, torch.Tensor) else value == check):
            raise ValueError(f"Warmstart latent statistics changed: {key}")
    model.load_state_dict(state["model_state_dict"], strict=True)
    return {"source_fit_selected_frozen_sha256": G.sha(frozen_path),
            "source_fit_completed_sha256": G.sha(completed_path),
            "source_checkpoint_sha256": G.sha(path), "source_epoch": selected["epoch"],
            "source_score": selected["score"]}


def combine_norm_balanced(node, stiffness):
    node_sq = sum(float(g.double().square().sum()) for g in node if g is not None)
    stiff_sq = sum(float(g.double().square().sum()) for g in stiffness if g is not None)
    node_norm, stiff_norm = node_sq ** .5, stiff_sq ** .5
    ordinary = node_norm <= EPS or stiff_norm <= EPS
    midpoint = (node_norm + stiff_norm) / 2
    node_scale = 1. if ordinary else midpoint / max(node_norm, EPS)
    stiff_scale = 1. if ordinary else midpoint / max(stiff_norm, EPS)
    result = [None if a is None and b is None else
              .5 * (node_scale * (a if a is not None else torch.zeros_like(b)) +
                    stiff_scale * (b if b is not None else torch.zeros_like(a)))
              for a, b in zip(node, stiffness)]
    dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(node, stiffness)
              if a is not None and b is not None)
    return result, {"node_grad_norm": node_norm, "stiffness_grad_norm": stiff_norm,
                    "norm_ratio_node_over_stiffness": node_norm / stiff_norm if stiff_norm > 0 else None,
                    "cosine": dot / (node_norm * stiff_norm) if node_norm > 0 and stiff_norm > 0 else None,
                    "ordinary_fallback": ordinary, "node_scale": node_scale, "stiffness_scale": stiff_scale}


def evaluate(H, R, model, val, stats, ae, norm, folder, epoch, steps, arm):
    response = G.evaluate(H, R, model, val, stats, ae, norm, folder, epoch, steps)
    if arm == "stiffness_only":
        source = SOURCES[1]
        eligible = (response["h200_total"][source] == 40 and
                    response["h200_true_valid"][source] == 40 and
                    response["h200_valid"][source] == 40 and
                    np.isfinite(response["h200_source_scores"][source]))
        response["eligible"] = bool(eligible)
        response["scores"] = {"stiffness_only": response["h200_source_scores"][source] if eligible else None}
        response["node_h200_diagnostic_only"] = True
    return response


def fit(seed: int):
    if seed not in P["seeds"]:
        raise ValueError(seed)
    arm = "warmstart_balanced_mean"
    torch.set_num_threads(6)
    H, R, train, val, stats, ae, ae_norm, cache_sha = dependencies()
    R.seed_everything(seed)
    model = R.RollingHistoryGraphPropagator(attention=True)
    initial_receipt = warmstart(seed, model, stats)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "validation").mkdir(exist_ok=True)
    recipe = {"arm": arm, "seed": seed, "protocol_sha256": G.sha(CODE / "protocol.json"),
              "runner_sha256": G.sha(CODE / "run.py"), "base_runner_sha256": G.sha(G.CODE / "run_v2.py"),
              "frozen_h8_runner_sha256": G.sha(G.ORIGINAL), "cache_receipt_sha256": cache_sha,
              "legacy_graph_utils_sha256": "8b7a79fc790ae2c0650aeb7e2c1dc47bcc302fb53c4aaac3b11b83e8d680d07a",
              "frozen_ae_sha256": H.P["latent_predictor"]["frozen_ae_sha256"],
              "host": platform.node(), "python": sys.version, "torch": torch.__version__,
              "cpu_threads": torch.get_num_threads(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "train_windows_per_source": 29400, "batch_per_source": 32,
              "response_in_validation_selection_only": True,
              "additional_stiffness_only_pretraining": True,
              "validation_informed_initialization": True,
              "not_matched_compute_comparison": True,
              "warmstart": initial_receipt}
    recipe_path = folder / "recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Resume recipe changed")
    else:
        G.dump(recipe_path, recipe)
    train_sources = SOURCES
    source_rows = {source: [(i, t) for i, item in enumerate(train)
                            if item["source"] == source for t in G.STARTS] for source in train_sources}
    if any(len(rows) != 29400 for rows in source_rows.values()):
        raise ValueError("Source window count changed")
    selection_names = ("equal_mean", "stiffness_priority")
    scheduler_name = "equal_mean"
    best = {name: {"score": None, "epoch": None} for name in selection_names}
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
            "torch_rng": torch.get_rng_state(), "recipe_sha256": G.sha(recipe_path)})

    def check(epoch):
        response = evaluate(H, R, model, val, stats, ae, ae_norm, folder, epoch, steps, arm)
        response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
        for name, score in response["scores"].items():
            if score is not None and (best[name]["score"] is None or score > best[name]["score"] + 1e-4):
                best[name] = {"score": score, "epoch": epoch}
                H.save_atomic(folder / f"best_{name}.pt", {
                    "model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                    "epoch": epoch, "optimizer_steps": steps,
                    "criterion": f"validation_h200_{name}_physical_p_ratio_r2_full40_selected_sources",
                    "value": score, "h200_source_scores": response["h200_source_scores"]})
        if best[scheduler_name]["score"] is not None:
            scheduler.step(response["scores"][scheduler_name] if response["eligible"] else -1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        validation.append(response)
        G.dump(folder / "validation_history.json", validation)
        return response

    def terminal(epoch):
        latest = max((value["epoch"] for value in best.values() if value["epoch"] is not None), default=None)
        return epoch >= 200 or (epoch % 2 == 0 and latest is not None and epoch - latest >= 20)

    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["recipe_sha256"] != G.sha(recipe_path):
            raise ValueError("Resume inputs changed")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        best, history, validation = saved["best"], saved["history"], saved["validation"]
        source_rows, steps = saved["source_rows"], saved["steps"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        completed_epoch = saved["completed_epoch"]
        first_epoch = completed_epoch + 1
    else:
        if (folder / "validation_history.json").exists():
            raise RuntimeError("Validation exists without a restart checkpoint")
        initial = check(0)
        history.append({"epoch": 0, "optimizer_steps": 0, "train_h8_loss": None,
                        "val_one_step_loss": initial["val_one_step_loss"],
                        "val_h8_loss": initial["val_h8_loss"], "lr": optimizer.param_groups[0]["lr"]})
        checkpoint(0)
        completed_epoch = 0
        first_epoch = 1
    if (folder / "fit_completed.json").exists():
        raise RuntimeError("Completed receipt exists without worker skip")
    for epoch in range(first_epoch, 201):
        if terminal(completed_epoch):
            break
        for source in train_sources:
            random.shuffle(source_rows[source])
        sum_losses = {source: 0.0 for source in train_sources}
        diagnostics = []
        model.train()
        for cursor in range(0, 29400, 32):
            tick = time.monotonic() if steps == 0 else None
            chunks = {source: source_rows[source][cursor:cursor+32] for source in train_sources}
            grads = {}
            for source in train_sources:
                grads[source], loss = G.source_gradient(H, R, model, train, chunks[source], stats)
                sum_losses[source] += loss * len(chunks[source])
            combined, info = G.combine_gradients(grads[SOURCES[0]], grads[SOURCES[1]], "balanced_mean")
            diagnostics.append(info)
            optimizer.zero_grad(set_to_none=True)
            for parameter, gradient in zip(model.parameters(), combined):
                parameter.grad = gradient
            clip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1:
                G.dump(folder / "first_batch_resource.json", {
                    "status": "passed", "source_batch_sizes": {s: len(chunks[s]) for s in train_sources},
                    "gradient_norm_before_clip": float(clip_norm), "batch_wall_seconds": time.monotonic()-tick,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        check_result = check(epoch) if epoch % 2 == 0 else None
        means = {source: sum_losses[source] / 29400 for source in train_sources}
        row = {"epoch": epoch, "optimizer_steps": steps, "train_h8_loss": float(np.mean(list(means.values()))),
               "train_node_h8_loss": means.get(SOURCES[0]), "train_stiffness_h8_loss": means[SOURCES[1]],
               "val_one_step_loss": check_result["val_one_step_loss"] if check_result else None,
               "val_h8_loss": check_result["val_h8_loss"] if check_result else None,
               "lr": optimizer.param_groups[0]["lr"]}
        if diagnostics:
            row.update({"node_grad_norm_mean": float(np.mean([v["node_grad_norm"] for v in diagnostics])),
                        "stiffness_grad_norm_mean": float(np.mean([v["stiffness_grad_norm"] for v in diagnostics])),
                        "cosine_mean": float(np.mean([v["cosine"] for v in diagnostics if v["cosine"] is not None])),
                        "conflict_fraction": float(np.mean([v["conflict"] for v in diagnostics]))})
        history.append(row)
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        checkpoint(epoch)
        completed_epoch = epoch
        print(arm, seed, epoch, steps, best, flush=True)
        if terminal(epoch):
            break
    if not terminal(completed_epoch):
        raise RuntimeError("Fit ended before terminal condition")
    selected = {name: {**value, "checkpoint_sha256": G.sha(folder / f"best_{name}.pt")}
                for name, value in best.items() if value["score"] is not None}
    if len(selected) != len(selection_names):
        raise RuntimeError("No eligible checkpoint for all declared validation readouts")
    G.dump(folder / "selected_frozen.json", {"status": "frozen_before_heldout", "arm": arm,
        "seed": seed, "selected": selected, "protocol_sha256": G.sha(CODE / "protocol.json"),
        "runner_sha256": G.sha(CODE / "run.py"), "heldout_used_for_selection": False,
        "final_test_used": False})
    G.dump(folder / "fit_completed.json", {"status": "completed", "arm": arm, "seed": seed,
        "last_epoch": completed_epoch, "optimizer_steps": steps, "selected": selected,
        "validation_history_sha256": G.sha(folder / "validation_history.json"),
        "training_history_sha256": G.sha(folder / "training_history.csv"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": time.monotonic()-start_time})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int, choices=P["seeds"])
    args = parser.parse_args()
    fit(args.seed)
