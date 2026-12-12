"""Frozen reduced-temperature AE measurement-window audit from saved strains.

The four inclusive windows are descriptive measurements of different time
segments. They do not select a model or replace the registered 0..200 score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "notebooks/results/mixed200_reduced_temperature_ae/h499_d2_raw_s123"
INPUT = RUN / "development"
OUTPUT = ROOT / "notebooks/results/mixed200_reduced_ae_tuning/measurement_audit"
WINDOWS = ((0, 200), (20, 200), (50, 200), (100, 200))
KEY = ("source", "trajectory_id")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit(frame: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> dict:
    """Two separate intercept OLS fits on original frame-zero strains."""
    finite = np.isfinite(frame) & np.isfinite(sx) & np.isfinite(sy)
    count = int(finite.sum())
    result = {"p_ratio": np.nan, "valid": False, "valid_frames": count,
              "total_frames": len(frame), "slope_x": np.nan, "slope_y": np.nan,
              "fitted_axial_span": np.nan}
    if count < 8:
        return result
    t = frame[finite].astype(float)
    design = np.column_stack((np.ones(count), t))
    bx = float(np.linalg.lstsq(design, sx[finite], rcond=None)[0][1])
    by = float(np.linalg.lstsq(design, sy[finite], rcond=None)[0][1])
    span = bx * (t.max() - t.min())
    result.update(slope_x=bx, slope_y=by, fitted_axial_span=span)
    if abs(span) >= 1e-3 and abs(bx) > 1e-12:
        value = -by / bx
        if np.isfinite(value):
            result.update(p_ratio=float(value), valid=True)
    return result


def score(truth: np.ndarray, prediction: np.ndarray) -> dict:
    mask = np.isfinite(truth) & np.isfinite(prediction)
    a, b = truth[mask], prediction[mask]
    denom = float(np.square(a - a.mean()).sum()) if len(a) else 0.0
    return {"r2": float(1 - np.square(a - b).sum() / denom) if denom > 0 else np.nan,
            "mae": float(np.abs(a - b).mean()) if len(a) else np.nan,
            "valid": int(mask.sum()), "total": len(truth)}


def main() -> None:
    frame_path = INPUT / "per_network_frame.csv"
    prefix_path = INPUT / "per_network_prefix.csv"
    summary_path = INPUT / "source_horizon_summary.csv"
    frames = pd.read_csv(frame_path)
    prefix = pd.read_csv(prefix_path)
    stored_summary = pd.read_csv(summary_path)
    assert set(frames.source) == {"node_mixed", "stiffness_mixed"}
    assert len(frames) == 80 * 201
    assert not frames.duplicated([*KEY, "frame"]).any()
    assert frames.groupby(list(KEY)).frame.apply(lambda x: x.tolist() == list(range(201))).all()
    assert frames.loc[frames.frame.eq(0), ["true_strain_x", "true_strain_y"]].abs().max().max() < 1e-12
    primary = prefix.loc[prefix.horizon.eq(200)].set_index(list(KEY))
    assert len(primary) == 80

    rows = []
    for (source, trajectory_id), group in frames.groupby(list(KEY), sort=True):
        group = group.sort_values("frame")
        for start, end in WINDOWS:
            segment = group.loc[group.frame.between(start, end)]
            row = {"source": source, "trajectory_id": int(trajectory_id),
                   "start": start, "end": end}
            for path in ("true", "pred"):
                values = fit(segment.frame.to_numpy(float),
                             segment[f"{path}_strain_x"].to_numpy(float),
                             segment[f"{path}_strain_y"].to_numpy(float))
                row.update({f"{path}_{key}": value for key, value in values.items()})
            rows.append(row)
    table = pd.DataFrame(rows).set_index(list(KEY))
    baseline = table.loc[table.start.eq(0)]
    for path in ("true", "pred"):
        for column, saved in (("p_ratio", "p_ratio"), ("slope_x", "slope_x"),
                              ("slope_y", "slope_y"),
                              ("fitted_axial_span", "fitted_axial_total_strain")):
            actual = baseline[f"{path}_{column}"].to_numpy(float)
            expected = primary.loc[baseline.index, f"{path}_{saved}"].to_numpy(float)
            assert np.array_equal(np.isfinite(actual), np.isfinite(expected)), (path, column)
            assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True), (path, column)
        assert np.array_equal(baseline[f"{path}_valid"].to_numpy(bool),
                              primary.loc[baseline.index, f"{path}_valid"].to_numpy(bool))

    receipt = {"protocol": {
        "windows_inclusive": [list(pair) for pair in WINDOWS],
        "input": "saved physical side strains from per_network_frame.csv",
        "normalization": "original frame-0 side dimensions for every window; no window rebasing",
        "fit": "separate intercept OLS strain_x and strain_y versus original frame index",
        "p_ratio": "-slope_y/slope_x",
        "validity": ">=8 finite paired strain frames and abs(slope_x*(last-first))>=0.001, independently for true/pred",
        "split": "development IDs 80..119 in each source; final IDs >=120 unused",
        "interpretation": "alternate windows measure different time segments, not corrections or model selection",
    }, "run": {"job_id": "4800140.zeus-master", "seed": 123,
               "model": "frozen raw-target 2D AE h499",
               "checkpoint_sha256": json.loads((RUN / "completed.json").read_text())["checkpoint_sha256"]},
               "sha256": {str(path.relative_to(ROOT)): sha256(path)
                          for path in (frame_path, prefix_path, summary_path, RUN / "recipe.json")}}

    summary_rows = []
    for source, by_source in table.groupby(level="source", sort=True):
        indexed = by_source.reset_index().set_index(["trajectory_id", "start"])
        common = pd.Series(True, index=sorted(indexed.index.get_level_values(0).unique()))
        for start, _ in WINDOWS:
            selected = indexed.xs(start, level="start")
            common &= selected.true_valid & selected.pred_valid
        original = indexed.xs(0, level="start")
        original_truth = original.true_p_ratio
        for start, end in WINDOWS:
            selected = indexed.xs(start, level="start")
            actual = score(selected.true_p_ratio.to_numpy(float), selected.pred_p_ratio.to_numpy(float))
            truth_change = score(original_truth.to_numpy(float), selected.true_p_ratio.to_numpy(float))
            subset = selected.loc[common]
            common_score = score(subset.true_p_ratio.to_numpy(float), subset.pred_p_ratio.to_numpy(float))
            common_truth_change = score(original_truth.loc[common].to_numpy(float),
                                        subset.true_p_ratio.to_numpy(float))
            row = {"source": source, "start": start, "end": end,
                   "r2": actual["r2"], "mae": actual["mae"],
                   "valid": actual["valid"], "total": actual["total"],
                   "true_valid": int(selected.true_valid.sum()),
                   "pred_valid": int(selected.pred_valid.sum()),
                   "truth_vs_primary_r2": truth_change["r2"],
                   "truth_vs_primary_mae": truth_change["mae"],
                   "truth_vs_primary_valid": truth_change["valid"],
                   "common_r2": common_score["r2"], "common_mae": common_score["mae"],
                   "common_valid": common_score["valid"], "common_total": common_score["total"],
                   "common_truth_vs_primary_r2": common_truth_change["r2"],
                   "common_truth_vs_primary_mae": common_truth_change["mae"]}
            for path in ("true", "pred"):
                span = selected.loc[selected[f"{path}_valid"], f"{path}_fitted_axial_span"].abs()
                row[f"{path}_abs_axial_span_median"] = float(span.median())
                row[f"{path}_abs_axial_span_min"] = float(span.min())
            summary_rows.append(row)
            if start == 0:
                stored = stored_summary.loc[stored_summary.source.eq(source) & stored_summary.horizon.eq(200)].iloc[0]
                assert actual["valid"] == int(stored.valid) == 40
                assert abs(actual["r2"] - float(stored.p_ratio_r2)) < 1e-10
    summary = pd.DataFrame(summary_rows)
    receipt["primary_reproduction"] = {
        row.source: {"r2": row.r2, "mae": row.mae,
                     "valid": int(row.valid), "total": int(row.total)}
        for row in summary.itertuples() if row.start == 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(OUTPUT / "per_network_window.csv", index=False)
    summary.to_csv(OUTPUT / "window_summary.csv", index=False)
    receipt["sha256"][str(Path(__file__).relative_to(ROOT))] = sha256(Path(__file__))
    (OUTPUT / "protocol_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
