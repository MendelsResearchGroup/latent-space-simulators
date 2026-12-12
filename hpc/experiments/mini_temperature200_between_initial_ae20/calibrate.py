"""Fit both predeclared AE20 initial-latent readouts on originals 40..79."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from common import (ARCHIVED, DATA_MANIFEST, MODEL, MODEL_SRC, OUT,
                    protocol, read, require, sha, write)

sys.path.insert(0, str(MODEL_SRC))
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import restore_ae


def physical_p() -> dict[int, float]:
    frame = pd.read_csv(ARCHIVED, usecols=["mode", "source", "source_validation_index",
                                           "frame", "true_boundary_strain_x",
                                           "true_boundary_strain_y"])
    frame = frame.loc[frame["mode"].eq("ae_reconstruction") &
                      frame["source"].eq("stiffness_low")]
    result = {}
    for source_index, group in frame.groupby("source_validation_index"):
        subset = group.loc[group.frame.between(80, 100)].sort_values("frame")
        require(np.array_equal(subset.frame.to_numpy(), np.arange(80, 101)),
                f"Archived response window incomplete: {source_index}")
        sx = float(np.polyfit(subset.frame, subset.true_boundary_strain_x, 1)[0])
        sy = float(np.polyfit(subset.frame, subset.true_boundary_strain_y, 1)[0])
        require(abs(sx) > 1e-12, f"Archived axial fit undefined: {source_index}")
        result[int(source_index) + 40] = -sy / sx
    require(set(result) == set(range(40, 120)), "Expected originals40..119")
    return result


def score(y: np.ndarray, estimate: np.ndarray) -> dict:
    require(len(y) == len(estimate) and len(y) == 40 and
            np.isfinite(y).all() and np.isfinite(estimate).all(), "Expected 40 finite originals")
    return {"r2": float(1 - np.sum((estimate - y) ** 2) /
                        np.sum((y - y.mean()) ** 2)),
            "pearson_r": float(np.corrcoef(y, estimate)[0, 1]),
            "rmse": float(np.sqrt(np.mean((estimate - y) ** 2))),
            "valid": 40, "total": 40}


def main() -> None:
    if (OUT / "calibration.json").exists() or (OUT / "calibration_rows.csv").exists():
        raise FileExistsError("AE20 readouts already fitted")
    declaration = protocol()
    hashes = declaration["source_hashes"]
    require(sha(ARCHIVED) == hashes["archived_true_boundary_strains"] and
            sha(DATA_MANIFEST) == hashes["data_manifest"] and
            sha(MODEL) == declaration["model"]["checkpoint_sha256"] and
            sha(MODEL_SRC / "lss/dynamics/training.py") == hashes["model_helper_training"] and
            sha(MODEL_SRC / "lss/engineering/latent_direction.py") == hashes["model_helper_latent"],
            "Declared calibration input changed")
    responses = physical_p()
    records = read(DATA_MANIFEST)["datasets"]["stiffness_low"]["records"]
    torch.set_num_threads(1)
    bundle = restore_ae(MODEL)
    ids = np.arange(40, 120)
    z = []
    sources = []
    for index in ids:
        record = records[int(index)]
        require(record["source_index"] == int(index) and
                sha(record["trajectory_path"]) == record["trajectory_sha256"],
                f"Cached calibration/exposed graph changed: {index}")
        graph = list(torch.load(record["trajectory_path"],
                                map_location="cpu", weights_only=False))
        require(len(graph) >= 101, f"Original cached trajectory incomplete: {index}")
        with torch.no_grad():
            value = encode_frame_latent(bundle["ae"], graph, 0, pos_dim=2,
                                        node_feature_mode=bundle["params"]["node_feature_mode"],
                                        normalizers=bundle["normalizers"], device="cpu")
        require(tuple(value.shape) == (2,) and torch.isfinite(value).all(),
                f"Invalid original initial encoding: {index}")
        z.append(value.numpy().astype(np.float64))
        sources.append({"trajectory_id": int(index), "cached_graph_sha256": record["trajectory_sha256"]})
    z = np.stack(z)
    p = np.asarray([responses[int(index)] for index in ids])
    calibration = ids < 80
    exposed = ids >= 80
    center = z[calibration].mean(axis=0)
    centered = z - center
    _, singular, vt = np.linalg.svd(centered[calibration], full_matrices=False)
    pc = vt[0].copy()
    projection = centered @ pc
    mean_p = float(p[calibration].mean())
    slope = float(np.dot(projection[calibration], p[calibration] - mean_p) /
                  np.dot(projection[calibration], projection[calibration]))
    if slope < 0:
        pc *= -1
        slope *= -1
        projection *= -1
    pc_prediction = mean_p + slope * projection
    design = np.column_stack((np.ones(40), centered[calibration]))
    coefficients, *_ = np.linalg.lstsq(design, p[calibration], rcond=None)
    intercept = float(coefficients[0])
    beta = coefficients[1:]
    beta_norm = float(np.linalg.norm(beta))
    require(beta_norm > 1e-12 and np.isfinite(beta).all(), "Full-2D response fit undefined")
    full_unit = beta / beta_norm
    full_prediction = intercept + centered @ beta
    coordinate_correlations = [float(np.corrcoef(z[calibration, j], p[calibration])[0, 1])
                               for j in (0, 1)]
    require(np.isfinite(coordinate_correlations).all(), "Single-coordinate correlation undefined")
    selected_coordinate = sorted((0, 1), key=lambda j: (-abs(coordinate_correlations[j]), j))[0]
    axis_unit = np.zeros(2)
    axis_unit[selected_coordinate] = 1 if coordinate_correlations[selected_coordinate] > 0 else -1
    axis_projection = centered @ axis_unit
    axis_slope = float(np.dot(axis_projection[calibration], p[calibration] - mean_p) /
                       np.dot(axis_projection[calibration], axis_projection[calibration]))
    axis_prediction = mean_p + axis_slope * axis_projection
    require(abs(np.linalg.norm(pc) - 1) < 1e-10 and
            abs(np.linalg.norm(full_unit) - 1) < 1e-10 and
            abs(np.linalg.norm(axis_unit) - 1) < 1e-10 and
            slope > 0 and axis_slope > 0, "Declared direction orientation invalid")
    rows = pd.DataFrame({"trajectory_id": ids, "split": np.where(calibration, "calibration", "exposed"),
                         "z0": z[:, 0], "z1": z[:, 1], "original_physical_p_fit_80_100": p,
                         "pc1_fitted_p": pc_prediction, "full_ols_fitted_p": full_prediction,
                         "single_coordinate_fitted_p": axis_prediction,
                         "cached_graph_sha256": [item["cached_graph_sha256"] for item in sources]})
    rows.to_csv(OUT / "calibration_rows.csv", index=False, float_format="%.17g")
    directions = {
        "pc1_positive_p": {"unit": pc.tolist(), "mean_z": center.tolist(),
                           "mean_p": mean_p, "slope_p_per_pc1": slope,
                           "pc1_variance_fraction": float(singular[0] ** 2 /
                                                         np.sum(singular ** 2)),
                           "calibration_score": score(p[calibration], pc_prediction[calibration]),
                           "exposed_score": score(p[exposed], pc_prediction[exposed])},
        "full_ols_positive_p": {"unit": full_unit.tolist(), "mean_z": center.tolist(),
                                "intercept_at_mean_z": intercept,
                                "coefficients": beta.tolist(),
                                "coefficient_norm": beta_norm,
                                "calibration_score": score(p[calibration], full_prediction[calibration]),
                                "exposed_score": score(p[exposed], full_prediction[exposed])},
        "single_coordinate_positive_p": {"unit": axis_unit.tolist(), "mean_z": center.tolist(),
                                         "selected_coordinate": int(selected_coordinate),
                                         "raw_coordinate_pearson_calibration": coordinate_correlations,
                                         "mean_p": mean_p,
                                         "slope_p_per_oriented_coordinate": axis_slope,
                                         "calibration_score": score(p[calibration], axis_prediction[calibration]),
                                         "exposed_score": score(p[exposed], axis_prediction[exposed])}}
    write(OUT / "calibration.json", {
        "status": "both_declared_directions_fitted_before_intervention_gradients",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "calibration_script_sha256": sha(__file__),
        "calibration_rows_sha256": sha(OUT / "calibration_rows.csv"),
        "model_checkpoint_sha256": sha(MODEL),
        "originals_valid": 80, "originals_total": 80,
        "directions": directions,
        "claim_boundary": declaration["claim_boundary"]})
    print(json.dumps({"calibration_sha256": sha(OUT / "calibration.json"),
                      "pc1_r2": directions["pc1_positive_p"]["calibration_score"]["r2"],
                      "full_ols_r2": directions["full_ols_positive_p"]["calibration_score"]["r2"],
                      "single_coordinate_r2": directions["single_coordinate_positive_p"]["calibration_score"]["r2"]}))


if __name__ == "__main__":
    main()
