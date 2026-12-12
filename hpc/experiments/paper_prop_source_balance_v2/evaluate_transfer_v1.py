"""Frozen adaptive H8 transfer on the preselected max2K thermal3 fresh cohort."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_prop_gradient_balance_v1 import run_v2 as G
from hpc.experiments.paper_prop_source_balance_v2 import run as V
from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E

SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
HORIZONS = (100, 150, 200)
ARMS = ("norm_balanced", "stiffness_only")
SELECTORS = ("equal_mean", "stiffness_priority", "stiffness_only")
SEEDS = (123, 456, 786, 1024, 2048)
COHORT = ROOT / "notebooks/results/paper_fresh_structure30_v1"
OUT = ROOT / "notebooks/results/paper_prop_source_balance_v2/transfer_fresh30_v1"
THERMAL = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/evaluation_code_v1/thermal_ensemble_frozen.py"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    H, R, _, _, stats, ae, norm, cache_sha = G.dependencies()
    from lss import data as repository_data
    thermal = imported("adaptive_frozen_thermal_ensemble", THERMAL)
    frozen = SimpleNamespace(
        T=SimpleNamespace(E=SimpleNamespace(M=R.M, L=R.L, repository_data=repository_data),
                          R=R, base_response_metrics=R.M),
        score_strain_ensemble=thermal.score_strain_ensemble)
    return H, R, stats, ae, norm, cache_sha, frozen


def physical_strain_curve(R, reference, positions):
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (201, len(reference.x), 2):
        raise ValueError("Expected 201-frame physical path")
    sides = R.M.directional_side_indices_from_box(reference, quantile=.1)
    fit = R.M.frame_time_ols_p_ratio(
        positions, sides, frame_index=np.arange(201), min_frames=8,
        min_axial_total_strain=.001)
    return np.column_stack((fit["strain_x"], fit["strain_y"]))


def fit_replicas(frozen, replicas, failures, source, ident, mode):
    complete = {role: len(replicas) == 3 and all(
        base in replicas and replicas[base][f"complete_{role}"]
        and np.isfinite(replicas[base][role]).all() for base in BASES)
        for role in ("truth", "prediction")}
    scores = {}
    for role in ("truth", "prediction"):
        curves = np.stack([replicas[b][role] for b in BASES]) if complete[role] else np.full((3, 201, 2), np.nan)
        _, scores[role] = frozen.score_strain_ensemble(curves, HORIZONS)
    rows = []
    for horizon in HORIZONS:
        truth, pred = scores["truth"][horizon], scores["prediction"][horizon]
        rows.append({"source": source, "trajectory_id": ident, "mode": mode, "horizon": horizon,
                     "replica_count": len(replicas), "all_three_truth_complete": complete["truth"],
                     "all_three_prediction_complete": complete["prediction"],
                     "all_three_complete": complete["truth"] and complete["prediction"],
                     "failure_by_seed_base": json.dumps(failures, sort_keys=True),
                     "true_p_ratio": truth["p_ratio"], "pred_p_ratio": pred["p_ratio"],
                     "true_valid": truth["valid"], "pred_valid": pred["valid"],
                     "true_reason": truth["reason"], "pred_reason": pred["reason"]})
    return rows


def load_models(R, stats):
    models, receipts = {}, {}
    for arm in ARMS:
        selectors = ("stiffness_only",) if arm == "stiffness_only" else SELECTORS[:2]
        for seed in SEEDS:
            folder = V.OUT / f"{arm}_s{seed}"
            selected_path = folder / "selected_frozen.json"
            completed_path = folder / "fit_completed.json"
            selected = json.loads(selected_path.read_text())
            completed = json.loads(completed_path.read_text())
            if (selected["status"] != "frozen_before_heldout" or selected["heldout_used_for_selection"]
                    or selected["final_test_used"] or selected["arm"] != arm or selected["seed"] != seed
                    or completed["status"] != "completed" or completed["selected"] != selected["selected"]
                    or selected["protocol_sha256"] != sha(V.CODE / "protocol.json")
                    or selected["runner_sha256"] != sha(V.CODE / "run.py")
                    or completed["validation_history_sha256"] != sha(folder / "validation_history.json")
                    or completed["training_history_sha256"] != sha(folder / "training_history.csv")
                    or set(selected["selected"]) != set(selectors)):
                raise ValueError(f"Frozen v2 fit receipt changed: {folder}")
            receipts[f"{arm}_s{seed}"] = {"selected_frozen_sha256": sha(selected_path),
                                          "fit_completed_sha256": sha(completed_path),
                                          "selectors": selected["selected"]}
            for selector in selectors:
                spec = selected["selected"][selector]
                path = folder / f"best_{selector}.pt"
                if sha(path) != spec["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint changed: {path}")
                state = torch.load(path, map_location="cpu", weights_only=False)
                if state["epoch"] != spec["epoch"] or abs(state["value"] - spec["score"]) > 1e-12:
                    raise ValueError(f"Selected epoch or score changed: {path}")
                for key, value in stats.items():
                    check = state["stats"][key]
                    if not (torch.equal(value, check) if isinstance(value, torch.Tensor) else value == check):
                        raise ValueError(f"Latent statistics changed: {path}/{key}")
                model = R.RollingHistoryGraphPropagator(attention=True)
                model.load_state_dict(state["model_state_dict"], strict=True)
                models[(arm, seed, selector)] = model.eval().requires_grad_(False)
    return models, receipts


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.set_num_threads(6)
    H, R, stats, ae, norm, cache_sha, frozen = dependencies()
    models, selections = load_models(R, stats)
    cohort_path = COHORT / "cohort_manifest.json"
    cohort = json.loads(cohort_path.read_text())
    cohort_hash = sha(cohort_path)
    freeze_hash = sha(COHORT / "global_freeze.json")
    archived = pd.read_csv(COHORT / "evaluation/per_network.csv")
    raw_hashes, receipt_hashes, statuses, rows = {}, {}, [], []
    parity_max = 0.0
    for source in SOURCES:
        records = cohort["records"][source]
        if [int(item["source_index"]) for item in records] != list(range(200, 230)):
            raise ValueError("Held-out structure IDs changed")
        for item in records:
            ident = int(item["source_index"])
            replicas = {key: {} for key in models}
            failures = {}
            for base in BASES:
                sim, status, digest = E.load_simulation(frozen, item, base, cohort_hash, freeze_hash)
                statuses.append({"source": source, "trajectory_id": ident, "seed_base": base,
                                 "status": status, "trajectory_sha256": digest if status == "complete" else ""})
                if status != "complete":
                    failures[str(base)] = status
                    continue
                tag = f"{source}/{ident}/{base}"
                raw_hashes[tag] = digest
                receipt_hashes[tag] = sha(COHORT / "physics" / source / f"seed_{base}" / f"network_{ident:05d}" / "receipt.json")
                record = E.prepare_record(frozen, sim)
                truth = E.physical(record, record["positions"])
                truth[0] = record["physical_reference"].x[:, :2].double().numpy()
                curve_truth = physical_strain_curve(R, record["physical_reference"], truth)
                record["h0"] = R.L.static_reference(ae, norm, sim)
                latent = {"source": source, "trajectory_id": ident, "record": record,
                          "context": record["h0"].mean(0),
                          "z": R.L.encode_times(ae, norm, sim, list(range(201)))}
                for key, model in models.items():
                    pred = R.rollout_paths(model, [latent], stats, ae, norm)[0][2]
                    if pred.shape != truth.shape:
                        raise ValueError(f"Prediction shape changed: {tag}/{key}")
                    curve_pred = physical_strain_curve(R, record["physical_reference"], pred)
                    replicas[key][base] = {"truth": curve_truth, "prediction": curve_pred,
                                           "complete_truth": bool(np.isfinite(truth).all() and np.isfinite(curve_truth).all()),
                                           "complete_prediction": bool(np.isfinite(pred).all() and np.isfinite(curve_pred).all())}
            for (arm, seed, selector), three in replicas.items():
                scored = fit_replicas(frozen, three, failures, source, ident, f"{arm}_s{seed}_{selector}")
                for row in scored:
                    row.update(arm=arm, model_seed=seed, selector=selector,
                               training_horizon=8, temperature_K=float(item["temperature_K"]))
                    old = archived[(archived.source == source) & (archived.trajectory_id == ident)
                                   & (archived.horizon == row["horizon"])
                                   & (archived["mode"] == "ae_reconstruction")]
                    if len(old) != 1:
                        raise ValueError("Archived truth absent")
                    x, y = float(old.iloc[0].true_p_ratio), float(row["true_p_ratio"])
                    if np.isfinite(x) and np.isfinite(y):
                        parity_max = max(parity_max, abs(x-y))
                        if abs(x-y) > 1e-10:
                            raise ValueError(f"Archived truth parity failed: {tag}/{row['horizon']} ({abs(x-y)})")
                    elif not (np.isnan(x) and np.isnan(y)):
                        raise ValueError("Archived truth validity changed")
                rows.extend(scored)
            print(source, ident, f"{len(replicas[next(iter(models))])}/3", flush=True)
    network = pd.DataFrame(rows)
    summaries = []
    for source in SOURCES:
        for horizon in HORIZONS:
            for arm in ARMS:
                for seed in SEEDS:
                    for selector in (("stiffness_only",) if arm == "stiffness_only" else SELECTORS[:2]):
                        group = network[(network.source == source) & (network.horizon == horizon)
                                        & (network.arm == arm) & (network.model_seed == seed)
                                        & (network.selector == selector)]
                        if tuple(sorted(group.trajectory_id)) != tuple(range(200, 230)):
                            raise ValueError("Incomplete scored cohort")
                        metrics = R.M.scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
                        summaries.append({"source": source, "horizon": horizon, "arm": arm,
                                          "model_seed": seed, "selector": selector,
                                          "r2": metrics["p_ratio_r2"], "mae": metrics["mae"],
                                          "valid": metrics["valid"], "total": metrics["total"],
                                          "true_valid": metrics["true_valid"],
                                          "all_three_complete": int(group.all_three_complete.sum())})
    OUT.mkdir(parents=True, exist_ok=False)
    files = {"per_network.csv": network, "source_horizon_summary.csv": pd.DataFrame(summaries),
             "replica_status.csv": pd.DataFrame(statuses)}
    for name, frame in files.items():
        frame.to_csv(OUT / name, index=False)
    G.dump(OUT / "completed.json", {"status": "completed", "host": platform.node(),
        "environment_python": sys.executable, "cpu_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "evaluator_sha256": sha(Path(__file__)), "protocol_sha256": sha(V.CODE / "protocol.json"),
        "cache_receipt_sha256": cache_sha, "thermal_estimator_sha256": sha(THERMAL),
        "cohort_manifest_sha256": cohort_hash, "global_freeze_sha256": freeze_hash,
        "selected": selections, "trajectory_sha256": raw_hashes,
        "physics_receipt_sha256": receipt_hashes, "archived_ground_truth_max_abs_difference": parity_max,
        "thermal_seed_bases": BASES, "evaluation_horizons": HORIZONS,
        "estimator": "three physical strain curves averaged before separate-intercept time OLS",
        "response_informed_validation_selection": True, "heldout_used_for_selection": False,
        "reserved_ids_100_199_used": False,
        "output_sha256": {name: sha(OUT / name) for name in files},
        "wall_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
