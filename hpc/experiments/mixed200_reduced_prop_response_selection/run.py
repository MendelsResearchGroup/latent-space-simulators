"""Exact h1-k8 training with an explicit validation-response checkpoint rule."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
import latent as L
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_prop_response_selection"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
ARM = {"history": 1, "loss_horizon": 8}


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = imported("frozen_h1k8_runner", ROOT / PROTOCOL["prop_frozen_code"] / "run.py")


def same_weights(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


def save(folder: Path, name: str, model, stats: dict, epoch: int, step: int, score: float | None):
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "selected_epoch": epoch, "selected_optimizer_step": step,
                "validation_score": score, "selection_rule": name}, folder / f"{name}.pt")


def validation_truth(val: list[dict]) -> list[dict]:
    """Compute fixed physical GT h200 response once, using registered sides."""
    output = []
    ids = {name: [] for name in PROTOCOL["sources"]}
    for item in val:
        record = item["record"]
        truth = M.physical_truth(record)
        sides = M.directional_side_indices_from_box(record["physical_reference"], quantile=0.10)
        fit = M.frame_time_ols_p_ratio(truth, sides, frame_index=np.arange(201),
            min_frames=8, min_axial_total_strain=1e-3)
        assert bool(fit["valid"]) and np.isfinite(float(fit["p_ratio"]))
        assert record["source"] == item["source"] and record["trajectory_id"] == item["trajectory_id"]
        ids[item["source"]].append(int(item["trajectory_id"]))
        output.append({"truth": truth, "sides": sides, "p": float(fit["p_ratio"])})
    assert len(output) == 40
    assert all(ids[name] == list(range(60, 80)) for name in PROTOCOL["sources"])
    return output


@torch.no_grad()
def response_validation(model, stats: dict, val: list[dict], ground: list[dict], ae, norm):
    """No future GT enters rollout; predicted h200 p gates on 20/20/source."""
    model.eval()
    previous = torch.stack([item["z"][0] for item in val])
    current = torch.stack([item["z"][1] for item in val])
    context = torch.stack([item["context"] for item in val])
    predicted = []
    for _frame in range(2, 201):
        following = P.step(model, 1, stats, previous, current, context)
        previous, current = current, following
        predicted.append(following)
    z_path = torch.stack(predicted)  # [199, 40, latent2]
    by_source = {name: {"true": [], "pred": [], "valid": 0} for name in PROTOCOL["sources"]}
    rows = []
    for index, item in enumerate(val):
        record = item["record"]
        decoded = L.decode_many(ae, norm, record, z_path[:, index])
        positions = torch.cat((record["positions"][:2], decoded), dim=0)
        prediction = M.physical_xy(record, positions)
        prediction[:2] = ground[index]["truth"][:2]
        fit = M.frame_time_ols_p_ratio(prediction, ground[index]["sides"],
            frame_index=np.arange(201), min_frames=8, min_axial_total_strain=1e-3)
        valid = bool(fit["valid"]) and np.isfinite(float(fit["p_ratio"]))
        source = item["source"]
        by_source[source]["true"].append(ground[index]["p"])
        by_source[source]["pred"].append(float(fit["p_ratio"]) if valid else float("nan"))
        by_source[source]["valid"] += int(valid)
        rows.append({"source": source, "trajectory_id": int(item["trajectory_id"]),
                     "true_p_ratio": ground[index]["p"],
                     "pred_p_ratio": float(fit["p_ratio"]) if valid else None,
                     "pred_valid": valid})
    counts = {name: by_source[name]["valid"] for name in PROTOCOL["sources"]}
    eligible = all(counts[name] == 20 for name in PROTOCOL["sources"])
    scores = {name: None for name in PROTOCOL["sources"]}
    if eligible:
        for name in PROTOCOL["sources"]:
            truth = np.asarray(by_source[name]["true"], dtype=np.float64)
            pred = np.asarray(by_source[name]["pred"], dtype=np.float64)
            assert len(truth) == len(pred) == 20 and np.isfinite(pred).all()
            denominator = float(np.square(truth - truth.mean()).sum())
            assert denominator > 0
            scores[name] = float(1 - np.square(truth - pred).sum() / denominator)
        score = float(np.mean(list(scores.values())))
        assert np.isfinite(score)
    else:
        score = None  # no scored-subset R2
    return score, scores, counts, rows


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    for stem in ("frozen_ae", "historical_prop", "data_manifest", "split"):
        assert M.sha(ROOT / PROTOCOL[stem]) == PROTOCOL[f"{stem}_sha256"]
    assert M.sha(ROOT / PROTOCOL["baseline_cache"] / "cache_manifest.json") == PROTOCOL["baseline_cache_manifest_sha256"]
    folder = OUT / "h1_k8_response_selector"
    folder.mkdir(parents=True, exist_ok=False)
    train, val, cache_receipt = P.load_cache()
    ground = validation_truth(val)
    ae, norm = M.load_ae()
    stats = P.statistics(train)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in range(1, 492)]
    assert len(rows) == 19640
    M.dump(folder / "recipe.json", {"job_id": os.environ.get("PBS_JOBID"), "seed": 123,
        "protocol_sha256": M.sha(CODE / "protocol.json"), "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "historical_prop_sha256": PROTOCOL["historical_prop_sha256"],
        "cache_files_sha256": cache_receipt["files_sha256"],
        "train_ids": cache_receipt["train_ids"], "validation_ids": cache_receipt["validation_ids"],
        "development_ids": cache_receipt["development_ids"],
        "starts": [1, 491], "passes": 60, "batch_size": 32,
        "optimizer_steps_expected": 36840, "validate_every_steps": 614,
        "response_training": False, "response_informed_checkpoint_selection": True,
        "response_selection_population": "validation 60..79/source only, full 20/20 validity each",
        "final_test_used": False})
    best_physical = float("inf")
    best_response = -float("inf")
    selection = {}
    history = []
    steps = 0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start+32]
            loss = P.training_loss(model, ARM, stats, train, part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        assert steps == (epoch + 1) * 614
        physical, physical_source = P.validate(model, 1, stats, val, ae, norm)
        score, response_source, counts, per_network = response_validation(model, stats, val, ground, ae, norm)
        assert np.isfinite(physical)
        history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_standardized_free_run_mse": total / len(rows),
            "val_autonomous_physical_position_mse": physical,
            "val_h200_response_equal_source_r2": score,
            "val_h200_response_eligible": score is not None,
            **{f"physical_{name}": physical_source[name] for name in PROTOCOL["sources"]},
            **{f"response_{name}": response_source[name] for name in PROTOCOL["sources"]},
            **{f"response_valid_{name}": counts[name] for name in PROTOCOL["sources"]}})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        pd.DataFrame(per_network).to_csv(folder / f"validation_h200_epoch{epoch:02d}.csv", index=False)
        print("response_selector", epoch, steps, physical, score, counts, flush=True)
        if not np.isfinite(best_physical) or physical < best_physical * (1 - 1e-6):
            best_physical = physical
            selection["physical"] = {"epoch": epoch, "step": steps, "validation_position_mse": physical}
            save(folder, "physical", model, stats, epoch, steps, physical)
        if score is not None and (not np.isfinite(best_response) or score > best_response + 1e-6):
            best_response = score
            selection["response"] = {"epoch": epoch, "step": steps, "validation_equal_source_h200_r2": score,
                "valid_per_source": counts}
            save(folder, "response", model, stats, epoch, steps, score)
        model.train()
    assert steps == 36840 and len(history) == 60
    save(folder, "terminal", model, stats, 59, steps, None)
    selection["terminal"] = {"epoch": 59, "step": steps, "predeclared_diagnostic": True}
    historical = torch.load(ROOT / PROTOCOL["historical_prop"], map_location="cpu", weights_only=False)
    physical_checkpoint = torch.load(folder / "physical.pt", map_location="cpu", weights_only=False)
    exact = same_weights(historical["model_state_dict"], physical_checkpoint["model_state_dict"])
    assert exact and selection["physical"]["epoch"] == historical["selected_epoch"]
    response_status = "selected" if "response" in selection else "failed_no_eligible_checkpoint"
    if response_status != "selected":
        M.dump(folder / "response_selection_failure.json", {"reason": response_status,
            "validation_passes": 60, "eligibility_rule": "20/20 valid predictions EACH source",
            "valid_counts_by_epoch": [{"epoch": row["epoch"], **{name: row[f"response_valid_{name}"]
                                     for name in PROTOCOL["sources"]}} for row in history]})
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "passes": 60, "optimizer_steps": steps, "unique_starts_per_pass": len(rows),
        "validation_checks": 60, "validation_networks_per_source": 20,
        "selected": selection, "response_selection_status": response_status,
        "response_absolute_improvement_threshold": 1e-6,
        "physical_weights_bitexact_historical": exact,
        "checkpoints_sha256": {name: M.sha(folder / f"{name}.pt") for name in selection},
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val
    evaluated = []
    for name in ("physical", "response", "terminal"):
        if name not in selection:
            continue
        checkpoint = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)
        target = folder / name
        target.mkdir()
        reused = next((prior for prior, state in evaluated
                       if same_weights(state, checkpoint["model_state_dict"])), None)
        if reused is None:
            model.load_state_dict(checkpoint["model_state_dict"])
            P.evaluate(target, model, 1, stats, ae, norm)
            evaluated.append((name, checkpoint["model_state_dict"]))
        else:
            shutil.copytree(folder / reused / "latent", target / "latent")
            M.dump(target / "evaluation_reuse.json", {"same_weights_as": reused,
                "source_checkpoint_sha256": M.sha(folder / f"{reused}.pt"),
                "target_checkpoint_sha256": M.sha(folder / f"{name}.pt"),
                "source_summary_sha256": M.sha(folder / reused / "latent/development/source_horizon_summary.csv")})
    old = ROOT / "notebooks/results/mixed200_reduced_prop_focus/ae_reconstruction/development"
    M.dump(folder / "ae_reconstruction_reuse.json", {"frozen_ae_sha256": PROTOCOL["frozen_ae_sha256"],
        "source": str(old.relative_to(ROOT)), "summary_sha256": M.sha(old / "source_horizon_summary.csv"),
        "per_network_prefix_sha256": M.sha(old / "per_network_prefix.csv"),
        "physical_paths_source": str((old / "positions").relative_to(ROOT))})
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "response_selection_status": response_status,
        "checkpoint_sha256": {name: M.sha(folder / f"{name}.pt") for name in selection},
        "development_ids": list(range(80, 120)), "sources": PROTOCOL["sources"],
        "primary_horizons": [100, 150, 200], "final_test_used": False,
        "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
