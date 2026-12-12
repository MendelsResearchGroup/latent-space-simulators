"""Frozen physical three-realization validation scorer for history ablation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ensemble_data import BASES, SOURCES, _import_evaluator, sha

HORIZONS = (100, 150, 200)


def _expected_ids():
    return [(source, network, base) for source in SOURCES for network in range(60, 100)
            for base in BASES]


def _missing_scores(reason: str):
    return {h: {"p_ratio": float("nan"), "valid": False, "valid_frames": 0,
                "total_frames": h + 1, "reason": reason} for h in HORIZONS}


@torch.no_grad()
def evaluate_latent_paths(predicted_z: list[torch.Tensor], records: list[dict], ae, norm,
                          observed_frames: int, output_dir: Path) -> dict:
    """Decode autonomous forecasts, average physical curves, select by equal-source h200 R².

    The observed prefix is copied from the actual normalized positions before physical
    inversion. Truth and prediction have separate completeness/validity masks.
    """
    if observed_frames not in (1, 2, 3):
        raise ValueError("Observed prefix must be one, two, or three frames")
    output_names = ("per_replica.csv", "per_network_ensemble.csv", "source_horizon_summary.csv",
                    "mean_strain_curves.npz", "per_replica_strain_curves.npz", "check.json")
    if any((output_dir / name).exists() for name in output_names):
        raise FileExistsError("Validation scoring output already exists")
    if len(predicted_z) != 240 or len(records) != 240 or \
            [(r["source"], r["trajectory_id"], r["thermal_seed_base"]) for r in records] != _expected_ids():
        raise ValueError("Predicted/validation cohort changed")
    q, _ = _import_evaluator()
    thermal = q.THERMAL
    metric = q.T.base_response_metrics.scalar_prediction_metrics
    ae.eval().requires_grad_(False)
    by_network = {}
    replica_rows = []
    replica_curves = {}
    finite_counts = {source: 0 for source in SOURCES}
    for item, z in zip(records, predicted_z):
        source, network, base = item["source"], item["trajectory_id"], item["thermal_seed_base"]
        if not isinstance(z, torch.Tensor) or z.shape != (201, 2):
            raise ValueError(f"Predicted latent shape changed: {source}/{network}/{base}")
        if not torch.equal(z[:observed_frames].cpu(), item["z"][:observed_frames].cpu()):
            raise ValueError(f"Observed latent prefix changed: {source}/{network}/{base}")
        record = item["record"]
        truth_curve = np.asarray(item["truth_strain"], dtype=float)
        if truth_curve.shape != (201, 2):
            raise ValueError("Cached truth strain shape changed")
        truth_complete = bool(np.isfinite(truth_curve).all())
        latent_complete = bool(torch.isfinite(z).all())
        pred_curve = np.full((201, 2), np.nan)
        physical_complete = False
        if latent_complete:
            decoded = q.T.E.L.decode_many(ae, norm, record, z[observed_frames:])
            positions = torch.cat((record["positions"][:observed_frames], decoded), dim=0)
            physical = q.T.E.M.physical_xy(record, positions)
            actual_prefix = q.T.E.M.physical_truth(record)[:observed_frames]
            physical[:observed_frames] = actual_prefix
            if not np.array_equal(physical[:observed_frames], actual_prefix):
                raise ValueError(f"Actual observed prefix was not preserved: {source}/{network}/{base}")
            physical_complete = bool(np.isfinite(physical).all())
            if physical_complete:
                pred_curve = q.physical_strain_curve(record["physical_reference"], physical)
                physical_complete = bool(np.isfinite(pred_curve).all())
        finite_counts[source] += int(physical_complete)
        by_network.setdefault((source, network), {})[base] = {
            "truth": truth_curve, "prediction": pred_curve,
            "truth_complete": truth_complete, "prediction_complete": physical_complete}
        replica_curves[f"{source}_{network}_{base}_truth"] = truth_curve
        replica_curves[f"{source}_{network}_{base}_prediction"] = pred_curve
        for h in HORIZONS:
            true = thermal.fit_strain_curve(truth_curve, h) if truth_complete else _missing_scores("incomplete_truth")[h]
            pred = thermal.fit_strain_curve(pred_curve, h) if physical_complete else _missing_scores("incomplete_prediction")[h]
            replica_rows.append({"source": source, "trajectory_id": network,
                "thermal_seed_base": base, "horizon": h, "true_p_ratio": true["p_ratio"],
                "pred_p_ratio": pred["p_ratio"], "true_valid": true["valid"],
                "pred_valid": pred["valid"], "true_reason": true["reason"],
                "pred_reason": pred["reason"], "complete_truth_201": truth_complete,
                "complete_prediction_201": physical_complete})
    rows, mean_curves = [], {}
    for source in SOURCES:
        for network in range(60, 100):
            replicas = by_network[(source, network)]
            role_scores = {}
            for role in ("truth", "prediction"):
                complete = all(replicas[base][role + "_complete"] for base in BASES)
                if complete:
                    mean_curve, scores = thermal.score_strain_ensemble(
                        np.stack([replicas[base][role] for base in BASES]), HORIZONS)
                else:
                    mean_curve, scores = np.full((201, 2), np.nan), _missing_scores(
                        "incomplete_three_replica_set")
                mean_curves[f"{source}_{network}_{role}"] = mean_curve
                role_scores[role] = (complete, scores)
            for h in HORIZONS:
                truth_complete, truth = role_scores["truth"]
                pred_complete, pred = role_scores["prediction"]
                rows.append({"source": source, "trajectory_id": network, "horizon": h,
                    "replica_count": len(replicas), "all_three_truth_complete": truth_complete,
                    "all_three_prediction_complete": pred_complete,
                    "all_three_complete": truth_complete and pred_complete,
                    "true_p_ratio": truth[h]["p_ratio"], "pred_p_ratio": pred[h]["p_ratio"],
                    "true_valid": truth[h]["valid"], "pred_valid": pred[h]["valid"],
                    "true_reason": truth[h]["reason"], "pred_reason": pred[h]["reason"],
                    "true_valid_frames": truth[h]["valid_frames"],
                    "pred_valid_frames": pred[h]["valid_frames"],
                    "r0_pred_vs_mean_truth_p_ratio": thermal.fit_strain_curve(
                        replicas[904297]["prediction"], h)["p_ratio"]
                        if replicas[904297]["prediction_complete"] else float("nan")})
    per_network = pd.DataFrame(rows)
    summary_rows = []
    for source in SOURCES:
        for h in HORIZONS:
            selected = per_network[(per_network.source == source) & per_network.horizon.eq(h)]
            if len(selected) != 40 or selected.trajectory_id.tolist() != list(range(60, 100)):
                raise ValueError("Source/horizon cohort changed")
            scores = metric(selected.true_p_ratio, selected.pred_p_ratio)
            diagnostic = metric(selected.true_p_ratio, selected.r0_pred_vs_mean_truth_p_ratio)
            summary_rows.append({"source": source, "horizon": h,
                "ensemble_r2": scores["p_ratio_r2"], "ensemble_mae": scores["mae"],
                "ensemble_valid": scores["valid"], "ensemble_total": scores["total"],
                "ensemble_true_valid": scores["true_valid"],
                "ensemble_pred_valid": int(selected.pred_valid.sum()),
                "complete_201_finite_prediction": finite_counts[source],
                "all_three_complete": int(selected.all_three_complete.sum()),
                "r0_pred_vs_mean_truth_r2": diagnostic["p_ratio_r2"],
                "r0_pred_vs_mean_truth_valid": diagnostic["valid"]})
    summary = pd.DataFrame(summary_rows)
    h200 = summary[summary.horizon.eq(200)]
    eligible = len(h200) == 2 and all(
        int(row.ensemble_valid) == 40 and int(row.ensemble_true_valid) == 40 and
        int(row.ensemble_pred_valid) == 40 and int(row.complete_201_finite_prediction) == 120 and
        math.isfinite(float(row.ensemble_r2)) for row in h200.itertuples())
    selection_score = float(h200.ensemble_r2.mean()) if eligible else None
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in output_names):
        raise FileExistsError("Validation scoring output appeared while evaluating")
    paths = {"per_replica": output_dir / "per_replica.csv",
             "per_network_ensemble": output_dir / "per_network_ensemble.csv",
             "source_horizon_summary": output_dir / "source_horizon_summary.csv",
             "mean_strain_curves": output_dir / "mean_strain_curves.npz",
             "per_replica_strain_curves": output_dir / "per_replica_strain_curves.npz"}
    pd.DataFrame(replica_rows).to_csv(paths["per_replica"], index=False)
    per_network.to_csv(paths["per_network_ensemble"], index=False)
    summary.to_csv(paths["source_horizon_summary"], index=False)
    np.savez_compressed(paths["mean_strain_curves"], **mean_curves)
    np.savez_compressed(paths["per_replica_strain_curves"], **replica_curves)
    result = {"eligible": bool(eligible), "selection_score": selection_score,
        "equal_source_h200_r2": selection_score,
        "h200_r2_by_source": {r.source: float(r.ensemble_r2) if math.isfinite(r.ensemble_r2) else None
                              for r in h200.itertuples()},
        "h200_counts": {r.source: {"valid": int(r.ensemble_valid), "total": int(r.ensemble_total),
            "true_valid": int(r.ensemble_true_valid), "pred_valid": int(r.ensemble_pred_valid),
            "complete_201_finite_prediction": int(r.complete_201_finite_prediction)}
            for r in h200.itertuples()},
        "source_horizon": summary.to_dict("records"),
        "finite_path_counts": finite_counts, "output_sha256": {name: sha(path) for name, path in paths.items()}}
    (output_dir / "check.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
