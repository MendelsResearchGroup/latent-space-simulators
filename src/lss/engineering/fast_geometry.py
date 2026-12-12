"""Reusable exact-order geometry checker for the fixed-side AE40 node recipe.

Construct once from an immutable ``info`` network. ``check(delta, previous)``
matches ``ae40_matched_inter_exhaust_v1.prepare.feasible`` without rebuilding
the model graph or local length scales for every proposal. The stored reference,
physical network, constraints, and original coordinates must not be mutated.
"""
from __future__ import annotations

import numpy as np
import torch

from lss.engineering.geometry import local_length_scales


def _planar_blocked(planar, previous: np.ndarray, candidate: np.ndarray) -> bool:
    """Boolean equivalent of ``blocked_nodes``; skip swept pairs after a contact."""
    edges = planar.edges
    winding = np.round((candidate[edges[:, 1]] - candidate[edges[:, 0]]) / planar.box)
    if np.any(np.any(winding != planar.images, axis=1)):
        return True
    _, old_vector = planar.segments(previous)
    _, new_vector = planar.segments(candidate)
    movement = new_vector - old_vector
    denominator = np.sum(movement * movement, axis=1)
    when = np.clip(np.divide(-np.sum(old_vector * movement, axis=1), denominator,
                             out=np.zeros(len(movement)), where=denominator > 0), 0, 1)
    if np.any(np.linalg.norm(old_vector + when[:, None] * movement, axis=1) <= planar.tolerance):
        return True
    if len(planar.violating_pairs(candidate)):
        return True
    return bool(len(planar.swept_pairs(previous, candidate)))


class FastGeometryChecker:
    """Concrete fixed-boundary, periodic geometry check with cached originals."""

    def __init__(self, info: dict):
        self.info = info
        self.atoms = info['atoms']
        self.fixed = info['fixed'].detach().cpu().numpy().astype(bool)
        self.ref = info['ref']
        self.original = self.ref.reference_context_positions[:, :2]
        self.original_numpy = self.original.numpy()
        self.local_scales = local_length_scales(self.ref)
        self.q_scales = info['scales'][:, None]
        self.edges = self.ref.edge_index.long()
        self.edge_original_lengths = self.ref.reference_context_edge_attr[:, 2]
        physical = info['physical']
        self.model_box = torch.tensor([physical.box.x, physical.box.y], dtype=self.original.dtype)
        self.pairs = torch.triu_indices(len(self.original), len(self.original), 1)
        original_distance = self.original[self.pairs[1]] - self.original[self.pairs[0]]
        original_distance -= torch.round(original_distance / self.model_box) * self.model_box
        self.minimum_original_separation = float(original_distance.norm(dim=1).min())
        self.physical_pairs = np.asarray(list(info['bonds']), dtype=np.int64)
        self.physical_box = np.asarray(info['box'])
        original_vectors = self.atoms[self.physical_pairs[:, 1]] - self.atoms[self.physical_pairs[:, 0]]
        original_vectors -= np.round(original_vectors / self.physical_box) * self.physical_box
        self.original_physical_lengths = np.linalg.norm(original_vectors, axis=1)
        self._previous_delta = None
        self._previous_model_position = None

    def _model_position(self, delta: np.ndarray) -> torch.Tensor:
        q = torch.tensor(delta, dtype=self.ref.x.dtype) / self.q_scales
        return self.original + q * self.local_scales[:, None]

    def _model_lengths(self, position: torch.Tensor) -> torch.Tensor:
        vector = position[self.edges[1]] - position[self.edges[0]]
        vector = vector - torch.round(vector / self.model_box) * self.model_box
        return vector.norm(dim=1)

    def _model_separation_bad(self, position: torch.Tensor) -> bool:
        distance = position[self.pairs[1]] - position[self.pairs[0]]
        distance -= torch.round(distance / self.model_box) * self.model_box
        return float(distance.norm(dim=1).min()) < .1 * self.minimum_original_separation

    def _physical_length_bad(self, edited: np.ndarray) -> bool:
        vector = edited[self.physical_pairs[:, 1]] - edited[self.physical_pairs[:, 0]]
        vector -= np.round(vector / self.physical_box) * self.physical_box
        lengths = np.linalg.norm(vector, axis=1)
        return bool(np.any((lengths < .25 * self.original_physical_lengths) |
                           (lengths > 1.75 * self.original_physical_lengths)))

    def _previous_position(self, previous: np.ndarray) -> torch.Tensor:
        if self._previous_delta is None or not np.array_equal(previous, self._previous_delta):
            self._previous_delta = previous.copy()
            self._previous_model_position = self._model_position(previous)
        return self._previous_model_position

    def check(self, delta: np.ndarray, previous: np.ndarray) -> tuple[bool, str]:
        """Return the historical first failure reason, or ``(True, 'valid')``."""
        info = self.info
        moved = np.flatnonzero(np.any(delta != 0, axis=1))
        if np.any(self.fixed[moved]):
            return False, 'fixed_boundary_node_moved'
        if not np.isfinite(delta).all():
            return False, 'nonfinite_displacement'
        position = self._model_position(delta)
        if not bool(torch.isfinite(position).all()):
            return False, 'model_nonfinite'
        lengths = self._model_lengths(position)
        if bool(((lengths < .25 * self.edge_original_lengths) |
                 (lengths > 1.75 * self.edge_original_lengths)).any()):
            return False, 'model_length'
        if self._model_separation_bad(position):
            return False, 'model_separation'
        if _planar_blocked(info['model_planar'], self.original_numpy, position.numpy()):
            return False, 'model_planarity_or_path'
        edited = self.atoms + delta
        if _planar_blocked(info['physical_planar'], self.atoms, edited):
            return False, 'physical_planarity_or_path'
        if self._physical_length_bad(edited):
            return False, 'physical_length'
        if np.any((edited < info['lower'] - 1e-10) |
                  (edited > info['lower'] + info['box'] + 1e-10)):
            return False, 'physical_box_wrap'
        a = self.atoms + previous
        if _planar_blocked(info['physical_planar'], a, edited):
            return False, 'physical_incremental_path'
        p0 = self._previous_position(previous)
        if _planar_blocked(info['model_planar'], p0.numpy(), position.numpy()):
            return False, 'model_incremental_path'
        return True, 'valid'
