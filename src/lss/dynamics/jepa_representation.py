"""Calibration-only physical interpretation of frozen spatial-JEPA coordinates."""
from __future__ import annotations

import numpy as np
import pandas as pd


def normalized_shape(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return np.full_like(values, np.nan), False
    valid = abs(values[-1]) > max(1e-10, .05 * np.abs(values).max())
    return (values / values[-1] if valid else np.full_like(values, np.nan)), bool(valid)


def shape_errors(prediction, target):
    p, pv = normalized_shape(prediction)
    t, tv = normalized_shape(target)
    chord = np.linspace(0, 1, len(t))
    denominator = np.linalg.norm(t - chord)
    return {
        "valid": pv and tv,
        "shape_rmse": float(np.sqrt(np.mean((p-t)**2))) if pv and tv else np.nan,
        "bend_error": float(np.linalg.norm(p-t)/denominator)
        if pv and tv and denominator > 1e-14 else np.nan,
    }


def fit_strain_mixtures(calibration):
    """Fit per-encoder/source/axis mixtures and time templates on calibration only."""
    coefficients = []
    angles = np.linspace(-np.pi/2, np.pi/2, 721)
    for (label, source), frame in calibration.groupby(["label", "source"], sort=True):
        groups = [g.sort_values("frame") for _, g in frame.groupby("trajectory_id")]
        for axis in ("z0", "z1"):
            latent = [g[axis].to_numpy() - g[axis].iloc[0] for g in groups]
            physical = [g[["ex", "ey"]].to_numpy() for g in groups]
            scores, counts = [], []
            for angle in angles:
                direction = np.array([np.cos(angle), np.sin(angle)])
                errors = [shape_errors(x @ direction, z) for x, z in zip(physical, latent)]
                valid = [e["shape_rmse"]**2 for e in errors if e["valid"]]
                counts.append(len(valid))
                scores.append(float(np.mean(valid)) if valid else np.inf)
            stable = [normalized_shape(z)[0] for z in latent if normalized_shape(z)[1]]
            if not stable or max(counts) == 0:
                raise ValueError(f"No valid calibration curves: {label}/{source}/{axis}")
            chosen = min(range(len(angles)), key=lambda i: (-counts[i], scores[i], i))
            coefficients.append({"label": label, "source": source, "axis": axis,
                "direction": [float(np.cos(angles[chosen])), float(np.sin(angles[chosen]))],
                "template": np.mean(stable, axis=0).tolist(),
                "fit_valid": counts[chosen], "fit_total": len(groups),
                "template_valid": len(stable), "fit_mse": scores[chosen]})
    return coefficients


def score_strain_mixtures(evaluation, coefficients):
    rows = []
    for c in coefficients:
        selected = evaluation.loc[evaluation.label.eq(c["label"]) & evaluation.source.eq(c["source"])]
        for ident, g in selected.groupby("trajectory_id"):
            g = g.sort_values("frame")
            target = g[c["axis"]].to_numpy() - g[c["axis"]].iloc[0]
            physical = g[["ex", "ey"]].to_numpy() @ np.asarray(c["direction"])
            for method, prediction in (("strain_mixture", physical), ("time_template", c["template"])):
                rows.append({"label": c["label"], "source": c["source"], "axis": c["axis"],
                    "trajectory_id": int(ident), "method": method, **shape_errors(prediction, target)})
    return pd.DataFrame(rows)


def correlation_summary(frame):
    rows = []
    for (label, source), group in frame.groupby(["label", "source"], sort=True):
        for estimator in ("p200_ols", "p499_endpoint"):
            for axis in ("z0", "z1"):
                valid = group.loc[np.isfinite(group[axis]) & np.isfinite(group[estimator])]
                variable = len(valid) >= 3 and valid[axis].std() > 1e-14 and valid[estimator].std() > 1e-14
                rows.append({"label": label, "source": source, "estimator": estimator, "axis": axis,
                    "pearson": float(valid[axis].corr(valid[estimator])) if variable else np.nan,
                    "spearman": float(valid[axis].corr(valid[estimator], method="spearman")) if variable else np.nan,
                    "valid": len(valid), "total": len(group), "nonconstant": variable})
    return pd.DataFrame(rows)
