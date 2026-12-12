"""Certified affected-spring checks for repeated fixed-side node proposals.

``check`` preserves the first failure reason from the frozen AE40 geometry
recipe. An immutable original network is supplied once. Before using an
affected-spring shortcut, the previous state is certified by the full checker.
Each cached state owns copied positions and delta; no proposal is implicitly
committed when the optimizer accepts geometry but rejects its ML objective.
"""
from __future__ import annotations

from copy import copy
import numpy as np
import torch

from lss.engineering.fast_geometry import FastGeometryChecker


def _affected_planar_blocked(planar, previous, candidate, changed_nodes):
    """Check exactly the edges/pairs whose result can change from certified previous."""
    if not len(changed_nodes):
        return False
    edge_changed = np.any(np.isin(planar.edges, changed_nodes), axis=1)
    edges = planar.edges[edge_changed]
    winding = np.round((candidate[edges[:, 1]] - candidate[edges[:, 0]]) / planar.box)
    if np.any(np.any(winding != planar.images[edge_changed], axis=1)):
        return True
    _, old_vector = planar.segments(previous)
    _, new_vector = planar.segments(candidate)
    old_vector = old_vector[edge_changed]
    new_vector = new_vector[edge_changed]
    movement = new_vector - old_vector
    denominator = np.sum(movement * movement, axis=1)
    when = np.clip(np.divide(-np.sum(old_vector * movement, axis=1), denominator,
                             out=np.zeros(len(movement)), where=denominator > 0), 0, 1)
    if np.any(np.linalg.norm(old_vector + when[:, None] * movement, axis=1) <= planar.tolerance):
        return True
    pair_mask = edge_changed[planar.i] | edge_changed[planar.j]
    if not np.any(pair_mask):
        return False
    view = copy(planar)
    view.i = planar.i[pair_mask]
    view.j = planar.j[pair_mask]
    view.shared = planar.shared[pair_mask]
    view.clearance = planar.clearance[pair_mask]
    if len(view.violating_pairs(candidate)):
        return True
    return bool(len(view.swept_pairs(previous, candidate)))


class IncrementalGeometryChecker:
    """Geometry checker with an exact, bounded cache of certified prior states."""

    def __init__(self, info: dict, *, certified_cache_size: int = 8):
        if certified_cache_size < 1:
            raise ValueError('certified_cache_size must be positive')
        self.full = FastGeometryChecker(info)
        self.info = info
        self._cache_size = certified_cache_size
        self._certified = []
        self.certification_count = 0
        self._zero = np.zeros_like(info['atoms'])
        # The pristine state is certified once using every historical gate.
        if self.full.check(self._zero, self._zero) != (True, 'valid'):
            raise ValueError('Original geometry is invalid')
        self._remember(self._zero)

    def _lookup(self, delta):
        for entry in reversed(self._certified):
            saved = entry['delta']
            if saved.shape == delta.shape and saved.dtype == delta.dtype and np.array_equal(saved, delta):
                return entry
        return None

    def _remember(self, delta, model_position=None, physical_position=None):
        previous = self._lookup(delta)
        if previous is not None:
            self._certified.pop(next(i for i, entry in enumerate(self._certified) if entry is previous))
            self._certified.append(previous)
            return previous
        saved = np.array(delta, copy=True)
        entry = {'delta': saved,
                 'model': self.full._model_position(saved).clone() if model_position is None else model_position.clone(),
                 'physical': (self.full.atoms + saved).copy() if physical_position is None else physical_position.copy()}
        self._certified.append(entry)
        if len(self._certified) > self._cache_size:
            self._certified.pop(0)
        return entry

    def check(self, delta: np.ndarray, previous: np.ndarray) -> tuple[bool, str]:
        """Return the exact baseline boolean and first failure reason."""
        entry = self._lookup(previous)
        if entry is None:
            # Unknown previous states are certified through every original
            # and incremental gate. Invalid ones use the full candidate route.
            self.certification_count += 1
            if self.full.check(previous, self._zero) != (True, 'valid'):
                return self.full.check(delta, previous)
            entry = self._remember(previous)
        full = self.full
        info = self.info
        moved = np.flatnonzero(np.any(delta != 0, axis=1))
        if np.any(full.fixed[moved]):
            return False, 'fixed_boundary_node_moved'
        if not np.isfinite(delta).all():
            return False, 'nonfinite_displacement'
        model_position = full._model_position(delta)
        if not bool(torch.isfinite(model_position).all()):
            return False, 'model_nonfinite'
        model_changed = np.flatnonzero(np.any(model_position.numpy() != entry['model'].numpy(), axis=1))
        model_edge_changed = torch.as_tensor(
            np.any(np.isin(full.edges.numpy(), model_changed), axis=0), dtype=torch.bool)
        if bool(model_edge_changed.any()):
            edges = full.edges[:, model_edge_changed]
            vector = model_position[edges[1]] - model_position[edges[0]]
            vector = vector - torch.round(vector / full.model_box) * full.model_box
            lengths = vector.norm(dim=1)
            original_lengths = full.edge_original_lengths[model_edge_changed]
            if bool(((lengths < .25 * original_lengths) | (lengths > 1.75 * original_lengths)).any()):
                return False, 'model_length'
        model_pair_changed = torch.as_tensor(
            np.isin(full.pairs.numpy(), model_changed).any(axis=0), dtype=torch.bool)
        if bool(model_pair_changed.any()):
            pairs = full.pairs[:, model_pair_changed]
            distance = model_position[pairs[1]] - model_position[pairs[0]]
            distance -= torch.round(distance / full.model_box) * full.model_box
            if float(distance.norm(dim=1).min()) < .1 * full.minimum_original_separation:
                return False, 'model_separation'
        if _affected_planar_blocked(info['model_planar'], full.original_numpy,
                                    model_position.numpy(), model_changed):
            return False, 'model_planarity_or_path'
        physical_position = full.atoms + delta
        physical_changed = np.flatnonzero(np.any(physical_position != entry['physical'], axis=1))
        if _affected_planar_blocked(info['physical_planar'], full.atoms,
                                    physical_position, physical_changed):
            return False, 'physical_planarity_or_path'
        physical_edge_changed = np.any(np.isin(full.physical_pairs, physical_changed), axis=1)
        if np.any(physical_edge_changed):
            pairs = full.physical_pairs[physical_edge_changed]
            vector = physical_position[pairs[:, 1]] - physical_position[pairs[:, 0]]
            vector -= np.round(vector / full.physical_box) * full.physical_box
            lengths = np.linalg.norm(vector, axis=1)
            old_lengths = full.original_physical_lengths[physical_edge_changed]
            if np.any((lengths < .25 * old_lengths) | (lengths > 1.75 * old_lengths)):
                return False, 'physical_length'
        if len(physical_changed):
            edited = physical_position[physical_changed]
            if np.any((edited < info['lower'] - 1e-10) |
                      (edited > info['lower'] + info['box'] + 1e-10)):
                return False, 'physical_box_wrap'
        if _affected_planar_blocked(info['physical_planar'], entry['physical'],
                                    physical_position, physical_changed):
            return False, 'physical_incremental_path'
        if _affected_planar_blocked(info['model_planar'], entry['model'].numpy(),
                                    model_position.numpy(), model_changed):
            return False, 'model_incremental_path'
        self._remember(delta, model_position, physical_position)
        return True, 'valid'
