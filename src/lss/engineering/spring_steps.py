"""Nonnegative physical spring updates and exact harmonic coefficient export."""
import numpy as np
import torch


def projected_step(k, gradient, radius):
    """Take a scaled ascent step on all springs, allowing release from zero."""
    if (k.ndim != 1 or gradient.shape != k.shape or not torch.isfinite(k).all()
            or torch.any(k < 0) or not torch.isfinite(gradient).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Invalid spring update")
    scale = gradient.abs().max()
    if scale == 0:
        return k.clone()
    return (k + radius * (gradient / scale)).clamp_min(0.)


def spring_lines(info, stiffness):
    """Change only the K field, preserving the bond and its rest length at K=0."""
    if (stiffness.shape != (len(info["pairs"]),) or np.any(stiffness < 0)
            or not np.isfinite(stiffness).all()):
        raise ValueError("Invalid stiffness vector")
    lines = list(info["lines"])
    for pair, k in zip(info["pairs"], stiffness):
        bond_type = info["bonds"][pair]
        idx, original, rest = info["coeff"][bond_type]
        fields = lines[idx].split()
        if (len(fields) != 3 or int(fields[0]) != bond_type or float(fields[1]) != original
                or float(fields[2]) != rest or rest <= 0):
            raise ValueError(f"Unexpected coefficient row for {pair}")
        lines[idx] = f"{bond_type} {k:.17g} {fields[2]}\n"
    return lines
