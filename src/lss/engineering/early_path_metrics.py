"""Physical early compression path metrics with explicit frame windows."""
from __future__ import annotations
import numpy as np


def nonaffine_motion(positions, boxes, reference_positions):
    positions = np.asarray(positions, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    reference_positions = np.asarray(reference_positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] != 101 or positions.shape[2] != 2 or boxes.shape != (101, 4) or reference_positions.shape != positions.shape[1:]:
        raise ValueError("Early path requires 101 frames and common frame-zero positions")
    if not (np.isfinite(positions).all() and np.isfinite(boxes).all() and np.isfinite(reference_positions).all()):
        raise ValueError("Nonfinite early physical path")
    length = np.stack((boxes[:, 1]-boxes[:, 0], boxes[:, 3]-boxes[:, 2]), axis=-1)
    if np.any(length <= 0):
        raise ValueError("Nonpositive periodic box length")
    affine = np.empty_like(positions)
    affine[:, :, 0] = boxes[:, 0, None] + (reference_positions[None, :, 0]-boxes[0, 0]) * length[:, 0, None]/length[0, 0]
    affine[:, :, 1] = reference_positions[None, :, 1]
    residual = positions-affine
    residual -= np.round(residual/length[:, None, :])*length[:, None, :]
    if np.any(np.abs(residual[1:]) >= .25*length[1:, None, :]):
        raise ValueError("Minimum-image early path exceeds quarter-box guard")
    return residual-residual.mean(axis=1, keepdims=True)


def projection(reference, perturbation):
    reference = np.asarray(reference, dtype=np.float64)
    perturbation = np.asarray(perturbation, dtype=np.float64)
    if reference.shape != perturbation.shape or reference.ndim != 3 or reference.shape[0] != 100:
        raise ValueError("Path projection needs matching 100-frame node paths")
    if not np.isfinite(reference).all() or not np.isfinite(perturbation).all():
        raise ValueError("Nonfinite path projection")
    denominator = float(np.square(reference).sum())
    if denominator <= 1e-20:
        raise ValueError("Original early path has zero norm")
    numerator = float(np.sum(reference*perturbation))
    norm2 = float(np.square(perturbation).sum())
    return {"q": numerator/denominator, "rms_motion_difference": float(np.sqrt(np.mean(np.sum(np.square(perturbation), axis=-1)))), "path_cosine": float(numerator/np.sqrt(denominator*norm2)) if norm2 > 0 else None, "reference_norm_squared": denominator}


def paired_projection(reference, forward, reverse, baseline):
    a = projection(reference, forward[1:]-baseline[1:])
    b = projection(reference, reverse[1:]-baseline[1:])
    c = projection(reference, (forward[1:]-reverse[1:])/2)
    if not np.isclose(c["q"], (a["q"]-b["q"])/2, rtol=1e-12, atol=1e-14):
        raise ValueError("Paired path projection mismatch")
    return {"q_forward": a["q"], "q_reverse": b["q"], "D": c["q"], "forward_path_cosine": a["path_cosine"], "reverse_path_cosine": b["path_cosine"], "symmetric_path_cosine": c["path_cosine"], "symmetric_rms_motion_difference": c["rms_motion_difference"]}


def boundary_p(positions, sides):
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] != 101 or positions.shape[2] != 2 or not np.isfinite(positions).all():
        raise ValueError("Boundary p requires finite 101-frame positions")
    groups = {name: np.asarray(sides[name], dtype=int) for name in ("left", "right", "top", "bottom")}
    if any(len(v) == 0 or np.any(v < 0) or np.any(v >= positions.shape[1]) for v in groups.values()):
        raise ValueError("Invalid original side IDs")
    width = positions[:, groups["right"], 0].mean(1)-positions[:, groups["left"], 0].mean(1)
    height = positions[:, groups["top"], 1].mean(1)-positions[:, groups["bottom"], 1].mean(1)
    if abs(width[0]) <= 1e-12 or abs(height[0]) <= 1e-12:
        raise ValueError("Degenerate frame-zero boundary")
    fit = np.arange(80, 101)
    sx = float(np.polyfit(fit, ((width-width[0])/width[0])[fit], 1)[0])
    sy = float(np.polyfit(fit, ((height-height[0])/height[0])[fit], 1)[0])
    if abs(sx) <= 1e-12:
        raise ValueError("Undefined axial fit")
    p = -sy/sx
    if not np.isfinite(p):
        raise ValueError("Nonfinite boundary p")
    return {"p_boundary_fit_80_100": float(p), "boundary_fit_slope_x": sx, "boundary_fit_slope_y": sy, "boundary_fit_valid_frames": 21, "boundary_fit_total_frames": 21}


def response_r2(truth, reconstructed):
    truth = np.asarray(truth, dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)
    if truth.shape != reconstructed.shape or truth.ndim != 1:
        raise ValueError("Matched one-dimensional responses required")
    valid = np.isfinite(truth)&np.isfinite(reconstructed)
    count = int(valid.sum())
    if count < 2:
        return {"r2": None, "rmse": None, "valid": count, "total": len(truth)}
    residual = reconstructed[valid]-truth[valid]
    denom = float(np.square(truth[valid]-truth[valid].mean()).sum())
    return {"r2": 1-float(np.square(residual).sum())/denom if denom > 1e-20 else None, "rmse": float(np.sqrt(np.square(residual).mean())), "valid": count, "total": len(truth)}
