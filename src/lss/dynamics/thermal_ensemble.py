"""Physical strain-curve ensemble scoring for frozen dynamics evaluations."""
from __future__ import annotations

import numpy as np


def fit_strain_curve(curve: np.ndarray, horizon: int) -> dict:
    """Frozen two-intercept frame-time OLS on an already formed strain curve."""
    curve = np.asarray(curve, dtype=float)
    if curve.shape != (201, 2) or horizon not in (100, 150, 200):
        raise ValueError("Expected [201,2] strain curve and declared horizon")
    values = curve[:horizon + 1]
    frame = np.arange(horizon + 1, dtype=float)
    finite = np.isfinite(values).all(axis=1)
    count = int(finite.sum())
    result = {"p_ratio": float("nan"), "valid": False,
              "valid_frames": count, "total_frames": horizon + 1,
              "slope_x": float("nan"), "slope_y": float("nan"),
              "axial_span": float("nan"), "transverse_span": float("nan"),
              "reason": "fewer_than_8_finite_frames"}
    if count < 8:
        return result
    design = np.column_stack((np.ones(count), frame[finite]))
    slopes = np.linalg.lstsq(design, values[finite], rcond=None)[0][1]
    slope_x, slope_y = map(float, slopes)
    span = slope_x * (frame[finite].max() - frame[finite].min())
    result.update(slope_x=slope_x, slope_y=slope_y, axial_span=float(span),
                  transverse_span=float(slope_y * (frame[finite].max() - frame[finite].min())),
                  reason="axial_span_below_0p001")
    if abs(span) >= .001 and abs(slope_x) > 1e-12:
        ratio = -slope_y / slope_x
        if np.isfinite(ratio):
            result.update(p_ratio=float(ratio), valid=True, reason="valid")
    return result


def score_strain_ensemble(curves: np.ndarray, horizons: tuple[int, ...]) -> tuple[np.ndarray, dict[int, dict]]:
    """Arithmetic mean of three complete curves, then fit each declared horizon."""
    curves = np.asarray(curves, dtype=float)
    if curves.shape != (3, 201, 2):
        raise ValueError("Exactly three [201,2] strain curves are required")
    if tuple(horizons) != (100, 150, 200):
        raise ValueError("Unexpected physical horizons")
    if not np.isfinite(curves).all():
        empty = np.full((201, 2), np.nan)
        scores = {h: {"p_ratio": float("nan"), "valid": False,
                      "valid_frames": 0, "total_frames": h + 1,
                      "slope_x": float("nan"), "slope_y": float("nan"),
                      "axial_span": float("nan"), "transverse_span": float("nan"),
                      "reason": "incomplete_201_frame_replica"} for h in horizons}
        return empty, scores
    mean_curve = curves.mean(axis=0)
    return mean_curve, {h: fit_strain_curve(mean_curve, h) for h in horizons}
