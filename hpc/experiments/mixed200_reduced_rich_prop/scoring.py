"""Registered fixed-boundary physical response scoring for this experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from graph_utils import directional_side_indices_from_box
from thermal_metric import frame_time_ols_p_ratio
from lss.dynamics.response_metrics import scalar_prediction_metrics


def score_physical_paths(paths: list, horizons: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score (record, physical truth, physical prediction), preserving validity."""
    rows = []
    for record, truth, prediction in paths:
        assert truth.shape == prediction.shape and truth.shape[0] == 201
        sides = directional_side_indices_from_box(record["physical_reference"], quantile=.1)
        for h in horizons:
            kw = {"frame_index": np.arange(h + 1), "min_frames": 8,
                  "min_axial_total_strain": 1e-3}
            true = frame_time_ols_p_ratio(truth[:h + 1], sides, **kw)
            pred = frame_time_ols_p_ratio(prediction[:h + 1], sides, **kw)
            rows.append({"source": record["source"], "trajectory_id": record["trajectory_id"],
                         "horizon": h, "true_p_ratio": true["p_ratio"],
                         "pred_p_ratio": pred["p_ratio"], "true_valid": true["valid"],
                         "pred_valid": pred["valid"],
                         "true_axial_span": true["slope_x"] * h,
                         "pred_axial_span": pred["slope_x"] * h,
                         "true_transverse_span": true["slope_y"] * h,
                         "pred_transverse_span": pred["slope_y"] * h})
    table = pd.DataFrame(rows).sort_values(["source", "trajectory_id", "horizon"])
    summaries = []
    for (source, h), group in table.groupby(["source", "horizon"], sort=True):
        result = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        entry = {"source": source, "horizon": h, "p_ratio_r2": result["p_ratio_r2"],
                 "p_ratio_mae": result["mae"], "valid": result["valid"],
                 "total": result["total"], "true_valid": result["true_valid"],
                 "pred_nonfinite": result["pred_nonfinite"]}
        for axis in ("axial", "transverse"):
            a = group[f"true_{axis}_span"].to_numpy(float)
            b = group[f"pred_{axis}_span"].to_numpy(float)
            mask = np.isfinite(a) & np.isfinite(b)
            entry[f"{axis}_span_mae"] = float(np.abs(a[mask] - b[mask]).mean()) if mask.any() else float("nan")
            entry[f"{axis}_span_valid"] = int(mask.sum())
        summaries.append(entry)
    return table, pd.DataFrame(summaries)
