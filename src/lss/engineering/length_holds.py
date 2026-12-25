"""Locate spring endpoints for local repair of a proposed position update."""
import numpy as np
import torch

from .geometry import model_geometry


def violating_springs(info, sites, candidate, reason, periodic_length):
    """Mirror the two frozen length tests, including their different precisions."""
    displacement = np.zeros_like(info["atoms"])
    displacement[sites] = candidate
    if reason == "model_length":
        ref = info["ref"]
        q = torch.tensor(displacement, dtype=ref.x.dtype) / info["scales"][:, None]
        _, _, _, lengths, _ = model_geometry(
            ref, info["physical"], torch.zeros(len(ref.edge_attr)), q
        )
        initial = ref.reference_context_edge_attr[:, 2]
        invalid = (lengths < .25 * initial) | (lengths > 1.75 * initial)
        edges = ref.edge_index[:, invalid].T.numpy()
    elif reason == "physical_length":
        initial = info["atoms"]
        final = initial + displacement
        box = info["box"]
        edges = []
        for a, b in info["bonds"]:
            original = periodic_length(initial, a, b, box)
            length = periodic_length(final, a, b, box)
            if length < .25 * original or length > 1.75 * original:
                edges.append((a, b))
        edges = np.asarray(edges, dtype=int)
    else:
        raise ValueError(reason)
    if not len(edges):
        raise ValueError(f"Cannot reproduce {reason} rejection")
    return edges
