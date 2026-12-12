"""Held-out post-fit latent readouts of actual simulation-box shape changes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _r2(y: np.ndarray, prediction: np.ndarray) -> float:
    denominator = np.square(y - y.mean()).sum()
    return float(1.0 - np.square(y - prediction).sum() / denominator)


def _normalized(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = values[:, -1]
    valid = np.abs(scale) > np.maximum(1e-10, 0.05 * np.max(np.abs(values), axis=1))
    result = np.full_like(values, np.nan)
    result[valid] = values[valid] / scale[valid, None]
    return result, valid


def fit_readouts(table: pd.DataFrame, fit_ids: list[int], targets: list[str]) -> tuple[dict, dict, pd.DataFrame]:
    """Fit no-intercept and affine two-latent readouts on calibration rows."""
    fit = table.loc[table.trajectory_id.isin(fit_ids)]
    z = fit[["dz0", "dz1"]].to_numpy(float)
    models, affine_models, comparisons = {}, {}, []
    for target in targets:
        y = fit[target].to_numpy(float)
        no_intercept = np.linalg.lstsq(z, y, rcond=None)[0]
        affine = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), y, rcond=None)[0]
        models[target] = no_intercept
        affine_models[target] = affine
        comparisons.append({
            "target": target,
            "no_intercept_fit_r2": _r2(y, z @ no_intercept),
            "affine_fit_r2": _r2(y, affine[0] + z @ affine[1:]),
            "affine_intercept": float(affine[0]),
            "coefficient_z0": float(no_intercept[0]),
            "coefficient_z1": float(no_intercept[1]),
        })
    return models, affine_models, pd.DataFrame(comparisons)


def compare_calibrations(
    table: pd.DataFrame,
    models: dict,
    affine_models: dict,
    evaluation_ids: list[int],
    targets: list[str],
) -> pd.DataFrame:
    """Compare no-intercept and affine fits on untouched evaluation rows."""
    evaluation = table.loc[table.trajectory_id.isin(evaluation_ids)]
    z = evaluation[["dz0", "dz1"]].to_numpy(float)
    rows = []
    for target in targets:
        y = evaluation[target].to_numpy(float)
        affine = affine_models[target]
        no_intercept_prediction = z @ models[target]
        affine_prediction = affine[0] + z @ affine[1:]
        rows.append({
            "target": target,
            "no_intercept_evaluation_r2": _r2(y, no_intercept_prediction),
            "affine_evaluation_r2": _r2(y, affine_prediction),
            "evaluation_r2_difference": _r2(y, affine_prediction) - _r2(y, no_intercept_prediction),
            "affine_intercept": float(affine[0]),
        })
    return pd.DataFrame(rows)


def score_readouts(
    table: pd.DataFrame,
    models: dict,
    cohorts: dict[str, list[int]],
    targets: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply fixed calibration readouts and score curve, endpoint shape, and bend."""
    rows, curves = [], []
    for cohort, ids in cohorts.items():
        groups = [table.loc[table.trajectory_id.eq(i)].sort_values("frame") for i in ids]
        assert all(g.frame.tolist() == list(range(21)) for g in groups)
        z = np.stack([g[["dz0", "dz1"]].to_numpy(float) for g in groups])
        for target in targets:
            truth = np.stack([g[target].to_numpy(float) for g in groups])
            prediction = z @ models[target]
            relative = np.linalg.norm(prediction - truth, axis=1) / np.linalg.norm(truth, axis=1)
            chord = np.linspace(0.0, 1.0, truth.shape[1])
            truth_raw_bend = truth - truth[:, -1, None] * chord
            predicted_raw_bend = prediction - prediction[:, -1, None] * chord
            raw_bend_norm = np.linalg.norm(truth_raw_bend, axis=1)
            raw_bend_valid = raw_bend_norm > 1e-12
            raw_bend_error = np.linalg.norm(predicted_raw_bend - truth_raw_bend, axis=1)
            raw_bend_relative = raw_bend_error[raw_bend_valid] / raw_bend_norm[raw_bend_valid]
            predicted_normalized, predicted_valid = _normalized(prediction)
            truth_normalized, truth_valid = _normalized(truth)
            valid = predicted_valid & truth_valid
            error = predicted_normalized[valid] - truth_normalized[valid]
            truth_bend = truth_normalized[valid] - chord
            predicted_bend = predicted_normalized[valid] - chord
            rows.append({
                "target": target,
                "cohort": cohort,
                "pooled_r2": _r2(truth.ravel(), prediction.ravel()),
                "median_relative_curve_error": float(np.median(relative)),
                "endpoint_shape_rmse": float(np.sqrt(np.mean(error**2))),
                "endpoint_normalized_bend_relative_error": float(
                    np.linalg.norm(predicted_bend - truth_bend) / np.linalg.norm(truth_bend)
                ),
                "median_raw_detrended_bend_relative_error": float(np.median(raw_bend_relative)),
                "full_valid": int(np.isfinite(relative).sum()),
                "raw_bend_valid": int(raw_bend_valid.sum()),
                "endpoint_shape_valid": int(valid.sum()),
                "total": len(ids),
            })
            for i, network in enumerate(ids):
                group = groups[i]
                for frame, measured, readout in zip(group.frame, truth[i], prediction[i]):
                    curves.append({
                        "trajectory_id": int(network),
                        "cohort": cohort,
                        "target": target,
                        "frame": int(frame),
                        "measured": float(measured),
                        "readout": float(readout),
                    })
    return pd.DataFrame(rows), pd.DataFrame(curves)


def detrend_curves(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remove each network's frame-0 to frame-20 chord from selected changes."""
    result = table.sort_values(["trajectory_id", "frame"]).copy()
    assert all(g.frame.tolist() == list(range(21)) for _, g in result.groupby("trajectory_id"))
    for column in columns:
        endpoint = result.groupby("trajectory_id")[column].transform("last")
        result[column] = result[column] - endpoint * result.frame / 20.0
    return result


def score_bend_readouts(
    bends: pd.DataFrame,
    models: dict,
    cohorts: dict[str, list[int]],
    targets: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score fixed-amplitude and separately unit-norm bend shape."""
    rows, curves = [], []
    for cohort, ids in cohorts.items():
        groups = [bends.loc[bends.trajectory_id.eq(i)].sort_values("frame") for i in ids]
        assert all(g.frame.tolist() == list(range(21)) for g in groups)
        z = np.stack([g[["dz0", "dz1"]].to_numpy(float) for g in groups])
        for target in targets:
            truth = np.stack([g[target].to_numpy(float) for g in groups])
            prediction = z @ models[target]
            truth_norm = np.linalg.norm(truth, axis=1)
            prediction_norm = np.linalg.norm(prediction, axis=1)
            valid = np.isfinite(truth_norm) & np.isfinite(prediction_norm) & (truth_norm > 1e-12)
            shape_valid = valid & (prediction_norm > 1e-12)
            relative = np.linalg.norm(prediction[valid] - truth[valid], axis=1) / truth_norm[valid]
            normalized = np.linalg.norm(
                prediction[shape_valid] / prediction_norm[shape_valid, None]
                - truth[shape_valid] / truth_norm[shape_valid, None], axis=1
            )
            rows.append({
                "target": target,
                "cohort": cohort,
                "pooled_bend_r2": _r2(truth.ravel(), prediction.ravel()),
                "median_fixed_amplitude_relative_bend_error": float(np.median(relative)),
                "median_unit_norm_bend_shape_error": float(np.median(normalized)),
                "fixed_amplitude_valid": int(valid.sum()),
                "unit_norm_shape_valid": int(shape_valid.sum()),
                "total": len(ids),
            })
            for i, network in enumerate(ids):
                for frame, measured, readout in zip(groups[i].frame, truth[i], prediction[i]):
                    curves.append({
                        "trajectory_id": int(network),
                        "cohort": cohort,
                        "target": target,
                        "frame": int(frame),
                        "measured": float(measured),
                        "readout": float(readout),
                    })
    return pd.DataFrame(rows), pd.DataFrame(curves)
