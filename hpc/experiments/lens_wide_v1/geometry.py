"""Local, geometry-only position projection for the wide LENS sweep.

``old`` and ``step`` are full physical displacement arrays. The relaxed gate
keeps the original fixed sides, box, periodic winding, and swept planarity.
Only length, node-separation, and nonincident-spring clearance buffers change.
"""
from __future__ import annotations

from copy import copy

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _lengths(position, edges, box):
    vector = position[edges[:, 1]] - position[edges[:, 0]]
    vector -= np.round(vector / box) * box
    return np.linalg.norm(vector, axis=1)


def _relaxed_planar(planar):
    view = copy(planar)
    view.clearance = np.maximum(planar.tolerance, planar.clearance * .2)
    view.target_clearance = planar.target_clearance * .2
    return view


def _check(info, old, candidate, model0, model_scale, model_edges,
           physical_edges, model_box, physical_box, model_minimum,
           model_planar, physical_planar):
    """Return reason and affected endpoints; empty endpoints means no local repair."""
    moving = np.any(candidate != old, axis=1)
    atoms = _array(info["atoms"])
    model = model0 + candidate * model_scale[:, None]
    physical = atoms + candidate
    if not np.isfinite(model).all() or not np.isfinite(physical).all():
        return "nonfinite", np.empty(0, dtype=int)
    if np.any(_array(info["fixed"]).astype(bool) & np.any(candidate != 0, axis=1)):
        return "fixed_boundary", np.empty(0, dtype=int)

    for name, position, initial, edges, box in (
        ("model_length", model, model0, model_edges, model_box),
        ("physical_length", physical, atoms, physical_edges, physical_box),
    ):
        length = _lengths(position, edges, box)
        original = _lengths(initial, edges, box)
        bad = (length < .1 * original) | (length > 2.5 * original)
        if np.any(bad):
            return name, np.unique(edges[bad].ravel())

    # The frozen gate's pairwise model separation, with a fifth of its buffer.
    differences = model[:, None, :] - model[None, :, :]
    differences -= np.round(differences / model_box) * model_box
    ii, jj = np.triu_indices(len(model), 1)
    separation = np.linalg.norm(differences[ii, jj], axis=1)
    bad = separation < .02 * model_minimum
    if np.any(bad):
        return "model_separation", np.unique(np.r_[ii[bad], jj[bad]])

    for name, planar, initial, previous, current in (
        ("model_planar", model_planar, model0, model0 + old * model_scale[:, None], model),
        ("physical_planar", physical_planar, atoms, atoms + old, physical),
    ):
        blocked = planar.blocked_nodes(initial, current)
        if old.any():
            blocked |= planar.blocked_nodes(previous, current)
        if np.any(blocked):
            return name, np.flatnonzero(blocked)

    lower = _array(info["lower"])
    model_outside = np.any((model < lower - 1e-10) |
                           (model > lower + model_box + 1e-10), axis=1)
    if np.any(model_outside):
        return "model_box", np.flatnonzero(model_outside)
    outside = np.any((physical < lower - 1e-10) |
                     (physical > lower + physical_box + 1e-10), axis=1)
    if np.any(outside):
        return "physical_box", np.flatnonzero(outside)
    return "valid", np.flatnonzero(moving)


def advance(info, old, step, constraint):
    """Project one full physical position step without changing either input.

    Returns ``(cumulative_displacement, receipt)``. The receipt is JSON-safe.
    A failed projection returns the original cumulative displacement unchanged.
    """
    old = np.asarray(old, dtype=np.float64)
    step = np.asarray(step, dtype=np.float64)
    shape = np.shape(info["atoms"])
    if old.shape != shape or step.shape != shape or shape[-1] != 2:
        raise ValueError("Expected full N-by-2 displacement arrays")
    if not np.isfinite(old).all() or not np.isfinite(step).all():
        raise ValueError("Nonfinite displacement")
    fixed = _array(info["fixed"]).astype(bool)
    if np.any(old[fixed] != 0) or np.any(step[fixed] != 0):
        raise ValueError("Fixed boundary displacement must be zero")
    if constraint not in ("standard", "relaxed"):
        raise ValueError(f"Unknown geometry constraint: {constraint}")

    if constraint == "standard":
        from hpc.experiments.lens_length_hold_v1.steps import advance as frozen_advance

        sites = np.flatnonzero(~fixed)
        updated, attempts, success = frozen_advance(info, sites, old[sites].copy(), step[sites].copy())
        result = old.copy()
        if success:
            result[sites] = updated
        last = attempts[-1] if attempts else {}
        held = sorted({int(node) for entry in attempts for node in entry.get("held", [])})
        return result, {"success": bool(success), "factor": float(last.get("factor", 0.)),
                        "held_count": len(held), "reason": str(last.get("reason", "no_move"))}

    model0 = _array(info["ref"].reference_context_positions[:, :2])
    # Input displacement is already in physical units.
    model_scale = np.ones(len(model0))
    model_edges = _array(info["ref"].edge_index).astype(int).T
    physical_edges = np.asarray(info["pairs"], dtype=int)
    model_box = _array(info["box"])
    physical_box = _array(info["box"])
    delta0 = model0[:, None, :] - model0[None, :, :]
    delta0 -= np.round(delta0 / model_box) * model_box
    pair_i, pair_j = np.triu_indices(len(model0), 1)
    model_minimum = float(np.linalg.norm(delta0[pair_i, pair_j], axis=1).min())
    model_planar = _relaxed_planar(info["model_planar"])
    physical_planar = _relaxed_planar(info["physical_planar"])
    held = set()
    reason = "no_move"
    for j in range(5):
        factor = 2. ** -j
        increment = step * factor
        repairs = 0
        while np.any(increment):
            candidate = old + increment
            reason, nodes = _check(info, old, candidate, model0, model_scale,
                                   model_edges, physical_edges, model_box, physical_box,
                                   model_minimum, model_planar, physical_planar)
            if reason == "valid":
                return candidate, {"success": True, "factor": factor,
                                   "held_count": len(held), "reason": reason}
            if reason in ("model_planar", "physical_planar"):
                if repairs == 4:
                    break
                repairs += 1
            elif reason not in ("model_length", "physical_length", "model_separation", "model_box", "physical_box"):
                break
            stopped = nodes[np.any(increment[nodes] != 0, axis=1)]
            if not len(stopped):
                break
            held.update(map(int, stopped))
            increment[stopped] = 0.
    return old.copy(), {"success": False, "factor": 0.,
                        "held_count": len(held), "reason": reason}
