"""Physical path metrics for a fixed mid-compression spring intervention.

All arrays are physical coordinates. The x reference follows the imposed box
deformation; y retains the measured transverse response. Wrapped atom
coordinates are compared by minimum image before centroid motion is removed.
"""
from __future__ import annotations

import numpy as np


STAGE = 200
END = 250
PATH = slice(STAGE + 1, END + 1)
FIT = np.arange(205, END + 1)


def nonaffine_motion(
    positions: np.ndarray, boxes: np.ndarray, stage_positions: np.ndarray
) -> np.ndarray:
    """Return centroid-free motion relative to the stage-200 x-affine map."""
    positions = np.asarray(positions, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    stage_positions = np.asarray(stage_positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] != END + 1 or positions.shape[2] != 2 or \
       boxes.shape != (END + 1, 4) or stage_positions.shape != positions.shape[1:]:
        raise ValueError("Expected 251 physical frames, four box bounds and common stage positions")
    if not (np.isfinite(positions).all() and np.isfinite(boxes).all() and
            np.isfinite(stage_positions).all()):
        raise ValueError("Nonfinite physical trajectory")
    lengths = np.stack((boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 2]), axis=-1)
    if np.any(lengths <= 0):
        raise ValueError("Nonpositive periodic box length")
    stage_box = boxes[STAGE]
    stage_lx = lengths[STAGE, 0]
    affine = np.empty_like(positions)
    affine[:, :, 0] = boxes[:, 0, None] + \
        (stage_positions[None, :, 0] - stage_box[0]) * (lengths[:, 0, None] / stage_lx)
    affine[:, :, 1] = stage_positions[None, :, 1]
    residual = positions - affine
    residual -= np.round(residual / lengths[:, None, :]) * lengths[:, None, :]
    if np.any(np.abs(residual[PATH]) >= .25 * lengths[PATH, None, :]):
        raise ValueError("Periodic minimum-image path ambiguous beyond quarter-box guard")
    return residual - residual.mean(axis=1, keepdims=True)


def projection(reference: np.ndarray, perturbation: np.ndarray) -> dict[str, float | None]:
    """Project a measured edit-minus-baseline path onto the frozen original path."""
    reference = np.asarray(reference, dtype=np.float64)
    perturbation = np.asarray(perturbation, dtype=np.float64)
    if reference.shape != perturbation.shape or reference.ndim != 3 or reference.shape[0] != END - STAGE:
        raise ValueError("Path projection requires matching 50-frame node trajectories")
    if not (np.isfinite(reference).all() and np.isfinite(perturbation).all()):
        raise ValueError("Nonfinite path projection input")
    denominator = float(np.square(reference).sum())
    if denominator <= 1e-20:
        raise ValueError("Frozen original path has zero projection norm")
    numerator = float(np.sum(reference * perturbation))
    perturbation_norm2 = float(np.square(perturbation).sum())
    cosine = numerator / np.sqrt(denominator * perturbation_norm2) if perturbation_norm2 > 0 else None
    return {"q": numerator / denominator,
            "rms_motion_difference": float(np.sqrt(np.mean(np.sum(np.square(perturbation), axis=-1)))),
            "path_cosine": float(cosine) if cosine is not None else None,
            "reference_norm_squared": denominator}


def paired_projection(reference: np.ndarray, forward: np.ndarray,
                      reverse: np.ndarray, baseline: np.ndarray) -> dict[str, float | None]:
    """Score both orientations and their symmetric physical response."""
    forward_delta = forward[PATH] - baseline[PATH]
    reverse_delta = reverse[PATH] - baseline[PATH]
    forward_score = projection(reference, forward_delta)
    reverse_score = projection(reference, reverse_delta)
    symmetric = projection(reference, (forward[PATH] - reverse[PATH]) / 2)
    if not np.isclose(symmetric["q"], (forward_score["q"] - reverse_score["q"]) / 2,
                      rtol=1e-12, atol=1e-14):
        raise ValueError("Symmetric path projection does not match paired q")
    return {"q_forward": forward_score["q"], "q_reverse": reverse_score["q"],
            "D": symmetric["q"],
            "forward_rms_motion_difference": forward_score["rms_motion_difference"],
            "reverse_rms_motion_difference": reverse_score["rms_motion_difference"],
            "symmetric_rms_motion_difference": symmetric["rms_motion_difference"],
            "forward_path_cosine": forward_score["path_cosine"],
            "reverse_path_cosine": reverse_score["path_cosine"],
            "symmetric_path_cosine": symmetric["path_cosine"],
            "reference_norm_squared": symmetric["reference_norm_squared"]}


def local_boundary_p(positions: np.ndarray, sides: dict[str, np.ndarray]) -> dict[str, float]:
    """Fit fixed-side normalized boundary strains on frames 205..250."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] != END + 1 or positions.shape[2] != 2:
        raise ValueError("Expected 251 physical position frames")
    if not np.isfinite(positions).all():
        raise ValueError("Nonfinite physical positions")
    groups = {name: np.asarray(sides[name], dtype=int)
              for name in ("left", "right", "bottom", "top")}
    if any(len(group) == 0 or np.any(group < 0) or np.any(group >= positions.shape[1])
           for group in groups.values()):
        raise ValueError("Invalid fixed original boundary side IDs")
    width = positions[:, groups["right"], 0].mean(axis=1) - \
        positions[:, groups["left"], 0].mean(axis=1)
    height = positions[:, groups["top"], 1].mean(axis=1) - \
        positions[:, groups["bottom"], 1].mean(axis=1)
    if abs(width[STAGE]) <= 1e-12 or abs(height[STAGE]) <= 1e-12:
        raise ValueError("Degenerate stage-200 boundary dimensions")
    strain_x = (width - width[STAGE]) / width[STAGE]
    strain_y = (height - height[STAGE]) / height[STAGE]
    slope_x = float(np.polyfit(FIT, strain_x[FIT], 1)[0])
    slope_y = float(np.polyfit(FIT, strain_y[FIT], 1)[0])
    if abs(slope_x) <= 1e-12:
        raise ValueError("Undefined local axial fitted strain slope")
    p = -slope_y / slope_x
    if not np.isfinite(p):
        raise ValueError("Nonfinite local boundary p")
    return {"p_boundary_fit_205_250": float(p),
            "boundary_fit_slope_x": slope_x, "boundary_fit_slope_y": slope_y,
            "boundary_fit_valid_frames": len(FIT), "boundary_fit_total_frames": len(FIT)}


def response_r2(truth: np.ndarray, reconstructed: np.ndarray) -> dict[str, float | int | None]:
    """Post-fit reconstruction score over all valid verified conditions."""
    truth = np.asarray(truth, dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)
    if truth.shape != reconstructed.shape or truth.ndim != 1:
        raise ValueError("Matched one-dimensional response arrays required")
    valid = np.isfinite(truth) & np.isfinite(reconstructed)
    count = int(valid.sum())
    if count < 2:
        return {"r2": None, "rmse": None, "valid": count, "total": len(truth)}
    residual = reconstructed[valid] - truth[valid]
    denom = float(np.square(truth[valid] - truth[valid].mean()).sum())
    return {"r2": 1 - float(np.square(residual).sum()) / denom if denom > 1e-20 else None,
            "rmse": float(np.sqrt(np.square(residual).mean())),
            "valid": count, "total": len(truth)}
