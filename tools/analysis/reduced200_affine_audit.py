"""Predeclared global affine-strain diagnostic on frozen AE position arrays."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from reduced200_pratio_windows import fit, score, sha256


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/results/mixed200_reduced_temperature_ae/h499_d2_raw_s123/development"
BOX = ROOT / "notebooks/results/mixed200_reduced_ae_tuning/measurement_box_audit/per_network_box.csv"
OUT = ROOT / "notebooks/results/mixed200_reduced_ae_tuning/measurement_affine_audit"


def affine_strains(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit [x0,y0,1] -> [xt,yt] independently at each frame, with shear allowed."""
    reference = positions[0].astype(np.float64)
    design = np.column_stack((reference, np.ones(len(reference))))
    assert np.linalg.matrix_rank(design) == 3
    inverse = np.linalg.pinv(design)
    coefficients = np.einsum("ij,tjk->tik", inverse, positions.astype(np.float64))
    return coefficients[:, 0, 0] - 1.0, coefficients[:, 1, 1] - 1.0


def pair(group: pd.DataFrame, target: str, prediction: str, common: np.ndarray) -> dict:
    all_score = score(group[target].to_numpy(float), group[prediction].to_numpy(float))
    same_score = score(group.loc[common, target].to_numpy(float), group.loc[common, prediction].to_numpy(float))
    return {"r2": all_score["r2"], "mae": all_score["mae"], "valid": all_score["valid"],
            "total": all_score["total"], "common_r2": same_score["r2"],
            "common_mae": same_score["mae"], "common_valid": same_score["valid"],
            "common_total": same_score["total"]}


def main() -> None:
    box = pd.read_csv(BOX).set_index(["source", "trajectory_id"])
    assert len(box) == 80
    rows, hashes = [], {}
    for source in ("node_mixed", "stiffness_mixed"):
        for trajectory_id in range(80, 120):
            key = (source, trajectory_id)
            path = BASE / "positions" / f"{source}_{trajectory_id:03d}.npz"
            hashes[str(path.relative_to(ROOT))] = sha256(path)
            with np.load(path) as loaded:
                assert set(loaded.files) == {"true_xy", "pred_xy", "frames"}
                frames = loaded["frames"]
                assert np.array_equal(frames, np.arange(201))
                true_xy = loaded["true_xy"]
                pred_xy = loaded["pred_xy"]
            assert true_xy.shape == pred_xy.shape and true_xy.shape[0] == 201 and true_xy.shape[-1] == 2
            entry = box.loc[key]
            row = {"source": source, "trajectory_id": trajectory_id,
                   "temperature_K": float(entry.temperature_K), "box_p_ratio": float(entry.box_p_ratio),
                   "box_axial_span": float(entry.box_axial_span)}
            for name, positions in (("true", true_xy), ("pred", pred_xy)):
                assert np.isfinite(positions).all()
                strain_x, strain_y = affine_strains(positions)
                response = fit(frames.astype(float), strain_x, strain_y)
                row.update({f"{name}_{field}": value for field, value in response.items()})
                jumps = np.abs(np.diff(positions, axis=0))
                half_box = np.array([entry.box_width_frame0, entry.box_height_frame0]) / 2
                row[f"{name}_max_step_jump_over_halfbox"] = float((jumps / half_box).max())
                row[f"{name}_step_jump_over_halfbox_count"] = int((jumps > half_box).sum())
            rows.append(row)
    table = pd.DataFrame(rows)
    summary = []
    for source in ("node_mixed", "stiffness_mixed"):
        by_source = table.loc[table.source.eq(source)]
        for temperature in ("all", *sorted(by_source.temperature_K.unique())):
            group = by_source if temperature == "all" else by_source.loc[by_source.temperature_K.eq(temperature)]
            common = np.isfinite(group[["box_p_ratio", "true_p_ratio", "pred_p_ratio"]]).all(axis=1).to_numpy()
            row = {"source": source, "temperature_group_K": temperature,
                   "networks": len(group), "common_valid": int(common.sum()),
                   "true_valid": int(group.true_valid.sum()), "pred_valid": int(group.pred_valid.sum()),
                   "box_valid": int(np.isfinite(group.box_p_ratio).sum()),
                   "true_step_jump_over_halfbox_count": int(group.true_step_jump_over_halfbox_count.sum()),
                   "pred_step_jump_over_halfbox_count": int(group.pred_step_jump_over_halfbox_count.sum()),
                   "true_max_step_jump_over_halfbox": float(group.true_max_step_jump_over_halfbox.max()),
                   "pred_max_step_jump_over_halfbox": float(group.pred_max_step_jump_over_halfbox.max())}
            for label, target, prediction in (
                ("true_affine_vs_box", "box_p_ratio", "true_p_ratio"),
                ("ae_affine_vs_true_affine", "true_p_ratio", "pred_p_ratio"),
                ("ae_affine_vs_box", "box_p_ratio", "pred_p_ratio"),
            ):
                row.update({f"{label}_{field}": value for field, value in pair(group, target, prediction, common).items()})
            for name in ("true", "pred"):
                row[f"{name}_axial_span_median"] = float(group[f"{name}_fitted_axial_span"].median())
                row[f"{name}_axial_span_abs_median"] = float(group[f"{name}_fitted_axial_span"].abs().median())
                row[f"{name}_slope_x_median"] = float(group[f"{name}_slope_x"].median())
                row[f"{name}_slope_y_median"] = float(group[f"{name}_slope_y"].median())
            row["box_axial_span_median"] = float(group.box_axial_span.median())
            summary.append(row)
    summary = pd.DataFrame(summary)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "per_network_affine.csv", index=False)
    summary.to_csv(OUT / "affine_summary.csv", index=False)
    receipt = {"protocol": {
        "split": "development IDs 80..119 per source; final IDs untouched",
        "window_inclusive": [0, 200],
        "reference": "each path's own saved frame-zero positions",
        "map": "least-squares [x_ref,y_ref,1] to each current [x,y]; unrestricted translation and shear",
        "response": "Fxx-1 and Fyy-1; separate intercept OLS versus frame; p=-slope_y/slope_x; >=8 finite frames and abs axial span >=.001",
        "comparisons": "GT affine vs GT physical box; AE affine vs GT affine; AE affine vs GT box (cross-measurement diagnostic)",
        "continuity_gate": "count absolute consecutive coordinate jumps exceeding half the raw frame-zero box width/height; do not unwrap",
        "selection": "diagnostic only; no model training or response-based selection",
    }, "job_id": "4800140.zeus-master", "seed": 123,
       "sha256": {str(BOX.relative_to(ROOT)): sha256(BOX), str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__)), **hashes}}
    (OUT / "protocol_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(summary.loc[summary.temperature_group_K.eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
