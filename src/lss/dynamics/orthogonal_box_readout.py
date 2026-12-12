"""Frozen one-angle latent readout of exact early simulation-box strains."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


FAMILIES = ("node_low", "stiffness_low")
TARGETS = ("minus", "plus")


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _boxes(root: Path, family: str, manifest: dict) -> tuple[pd.DataFrame, dict]:
    if family == "node_low":
        path = root / "notebooks/results/narrative03_200md/node_rotated_readout/box_lengths.csv"
        return pd.read_csv(path), {"cached_box_csv_sha256": _digest(path)}
    import torch

    rows, digests = [], {}
    records = manifest["datasets"][family]["records"]
    for network in range(40, 120):
        record = records[network]
        path = Path(record["trajectory_path"])
        digest = _digest(path)
        assert digest == record["trajectory_sha256"]
        digests[str(network)] = digest
        trajectory = torch.load(path, map_location="cpu", weights_only=False)
        assert int(trajectory[0].source_index) == network
        for frame, graph in enumerate(trajectory[:21]):
            assert int(graph.time) == 200 * frame
            rows.append((network, frame, float(graph.box.x2 - graph.box.x1),
                         float(graph.box.y2 - graph.box.y1)))
    return pd.DataFrame(rows, columns=["trajectory_id", "frame", "Lx", "Ly"]), digests


def _family_table(latents: pd.DataFrame, boxes: pd.DataFrame, family: str) -> pd.DataFrame:
    z = latents.loc[
        latents.source.eq(family) & latents.trajectory_id.between(40, 119)
        & latents.frame.between(0, 20),
        ["trajectory_id", "frame", "z0", "z1"],
    ].copy()
    table = z.merge(boxes, on=["trajectory_id", "frame"], validate="one_to_one")
    table = table.sort_values(["trajectory_id", "frame"]).reset_index(drop=True)
    assert len(table) == 80 * 21
    assert all(g.frame.tolist() == list(range(21)) for _, g in table.groupby("trajectory_id"))
    for axis in ("z0", "z1"):
        table[f"d{axis}"] = table[axis] - table.groupby("trajectory_id")[axis].transform("first")
    for axis in ("x", "y"):
        length = table[f"L{axis}"]
        table[f"e{axis}"] = length / length.groupby(table.trajectory_id).transform("first") - 1
    table["minus"] = table.ey - table.ex
    table["plus"] = table.ey + table.ex
    assert np.isfinite(table[["dz0", "dz1", "minus", "plus"]]).all().all()
    return table


def _rotated(z: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return z @ np.array([[c, -s], [s, c]])


def _fit(z: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(y * y, axis=0))
    assert np.all(rms > 0)

    def objective(angle: float) -> float:
        rotated = _rotated(z, angle)
        gain = np.sum(rotated * y, axis=0) / np.sum(rotated * rotated, axis=0)
        return float(np.mean(np.sum(((rotated * gain - y) / rms) ** 2, axis=1)))

    grid = np.linspace(-np.pi / 2, np.pi / 2, 721)
    values = np.array([objective(angle) for angle in grid])
    best = int(np.argmin(values))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    refined = minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-13})
    angle = float(refined.x if refined.fun <= values[best] else grid[best])
    rotated = _rotated(z, angle)
    gains = np.sum(rotated * y, axis=0) / np.sum(rotated * rotated, axis=0)
    unrestricted = np.linalg.lstsq(z, y, rcond=None)[0]
    raw_gains = np.sum(z * y, axis=0) / np.sum(z * z, axis=0)
    return angle, gains, unrestricted, raw_gains


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))


def _scores(table: pd.DataFrame, predictions: dict[str, np.ndarray], family: str,
            cohort: str) -> list[dict]:
    ids = sorted(table.trajectory_id.unique())
    assert len(table) == len(ids) * 21
    truth = table[list(TARGETS)].to_numpy().reshape(len(ids), 21, 2)
    rows = []
    chord = np.linspace(0, 1, 21)[None, :, None]
    for model, array in predictions.items():
        pred = array.reshape(len(ids), 21, 2)
        for j, target in enumerate(TARGETS):
            y, p = truth[:, :, j], pred[:, :, j]
            y_norm = np.linalg.norm(y, axis=1)
            y_bend = y - y[:, -1, None] * chord[:, :, 0]
            p_bend = p - p[:, -1, None] * chord[:, :, 0]
            bend_norm = np.linalg.norm(y_bend, axis=1)
            pred_bend_norm = np.linalg.norm(p_bend, axis=1)
            full_valid = np.isfinite(y_norm) & (y_norm > 1e-12)
            bend_valid = np.isfinite(bend_norm) & (bend_norm > 1e-12)
            shape_valid = bend_valid & np.isfinite(pred_bend_norm) & (pred_bend_norm > 1e-12)
            relative = np.linalg.norm(p - y, axis=1)[full_valid] / y_norm[full_valid]
            bend_error = np.linalg.norm(p_bend - y_bend, axis=1)[bend_valid] / bend_norm[bend_valid]
            shape_error = np.linalg.norm(
                p_bend[shape_valid] / pred_bend_norm[shape_valid, None]
                - y_bend[shape_valid] / bend_norm[shape_valid, None], axis=1,
            )
            rows.append({"family": family, "cohort": cohort, "model": model, "target": target,
                         "pooled_full_r2": _r2(y.ravel(), p.ravel()),
                         "median_relative_full_error": float(np.median(relative)),
                         "median_raw_detrended_bend_error": float(np.median(bend_error)),
                         "median_unit_norm_bend_shape_error": float(np.median(shape_error)),
                         "full_valid": int(full_valid.sum()), "bend_valid": int(bend_valid.sum()),
                         "shape_valid": int(shape_valid.sum()), "total": len(ids)})
    return rows


def run_analysis(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit on IDs 40–79 and save frozen evaluation on IDs 80–119."""
    out = root / "notebooks/results/narrative03_200md/orthogonal_rotation"
    out.mkdir(parents=True, exist_ok=True)
    base = root / "notebooks/results/mini_temperature200_frames500"
    latent_path = base / "joint_low/test/low_temperature_latents.csv"
    manifest_path = base / "data_manifest.json"
    selection_path = root / "notebooks/results/narrative03_200md/selection.csv"
    latents = pd.read_csv(latent_path)
    manifest = json.loads(manifest_path.read_text())
    selections = pd.read_csv(selection_path)
    coefficients, metrics, curves = [], [], []
    box_provenance = {}
    for family in FAMILIES:
        examples = selections.loc[selections.source.eq(family), "trajectory_id"].astype(int).tolist()
        assert len(examples) == 5 and all(80 <= network <= 119 for network in examples)
        boxes, box_provenance[family] = _boxes(root, family, manifest)
        table = _family_table(latents, boxes, family)
        fit = table.loc[table.trajectory_id.between(40, 79)]
        z_fit, y_fit = fit[["dz0", "dz1"]].to_numpy(), fit[list(TARGETS)].to_numpy()
        angle, gains, unrestricted, raw_gains = _fit(z_fit, y_fit)
        design = _rotated(z_fit, angle) * gains
        coefficients.append({"family": family, "theta_degrees": float(np.degrees(angle)),
                             "minus_gain": float(gains[0]), "plus_gain": float(gains[1]),
                             "raw_minus_gain": float(raw_gains[0]),
                             "raw_plus_gain": float(raw_gains[1]),
                             "linear_m00": float(unrestricted[0, 0]),
                             "linear_m10": float(unrestricted[1, 0]),
                             "linear_m01": float(unrestricted[0, 1]),
                             "linear_m11": float(unrestricted[1, 1]),
                             "latent_condition": float(np.linalg.cond(z_fit)),
                             "rotated_gain_condition": float(np.linalg.cond(design))})
        for cohort, lo, hi in (("calibration40", 40, 79), ("heldout40", 80, 119),
                               ("auxetic5", 80, 116)):
            subset = table.loc[table.trajectory_id.between(lo, hi)].copy()
            if cohort == "auxetic5":
                subset = subset.loc[subset.trajectory_id.isin(examples)]
            z = subset[["dz0", "dz1"]].to_numpy()
            truth = subset[list(TARGETS)].to_numpy()
            predictions = {"orthogonal": _rotated(z, angle) * gains,
                           "unrestricted": z @ unrestricted,
                           "raw_axes": z * raw_gains}
            metrics.extend(_scores(subset, predictions, family, cohort))
            for model, p in predictions.items():
                for i, (_, row) in enumerate(subset.iterrows()):
                    curves.append({"family": family, "cohort": cohort, "model": model,
                                   "trajectory_id": int(row.trajectory_id), "frame": int(row.frame),
                                   "minus_true": float(truth[i, 0]), "plus_true": float(truth[i, 1]),
                                   "minus_pred": float(p[i, 0]), "plus_pred": float(p[i, 1])})
    coefficients = pd.DataFrame(coefficients)
    metrics = pd.DataFrame(metrics)
    curves = pd.DataFrame(curves)
    coefficients.to_csv(out / "coefficients.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    curves.to_csv(out / "curves.csv", index=False)
    provenance = {
        "model": "frozen reference AE20 seed123 joint_low; no retraining",
        "question": "Can one global orthogonal rotation map the two latent changes to exact box minus/plus strains?",
        "split": {"calibration_ids": [40, 79], "heldout_ids": [80, 119],
                  "shown_auxetic_ids": {family: selections.loc[selections.source.eq(family), "trajectory_id"].astype(int).tolist() for family in FAMILIES},
                  "frames": [0, 20], "md_cadence": 200},
        "targets": {"minus": "(Ly/Ly0-1)-(Lx/Lx0-1)",
                    "plus": "(Ly/Ly0-1)+(Lx/Lx0-1)"},
        "fit": "one angle, independent scalar gains, no intercept; pooled calibration MSE with each target divided by its calibration RMS, 721-angle grid over [-pi/2,pi/2] and local bounded refinement; unrestricted no-intercept 2x2 and raw-axis scalar baselines",
        "bend": "subtract each curve's frame-0 to frame-20 chord after frozen full-curve prediction; unit-norm shape scored separately",
        "evaluation_fitting": False, "final_test": False, "job_ids": [],
        "inputs_sha256": {"latents": _digest(latent_path), "manifest": _digest(manifest_path),
                          "selection": _digest(selection_path)},
        "boxes": box_provenance,
        "helper_sha256": _digest(Path(__file__)),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return coefficients, metrics, curves
