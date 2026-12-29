"""Combine per-encoder distances in each model's own collective variables."""
from itertools import combinations
from math import ceil

import torch


class RelativeDistances:
    """Squared distances divided by each model's fixed, original squared distance."""

    def __init__(self, original: torch.Tensor, reference: torch.Tensor):
        if original.ndim != 2 or original.shape != reference.shape or len(original) < 2:
            raise ValueError("Expected matching member-by-CV tensors")
        self.reference = reference.detach().clone()
        self.initial = (original.detach() - self.reference).square().sum(dim=1)
        if not torch.isfinite(self.initial).all() or (self.initial <= 0).any():
            raise ValueError("Every original needs finite, nonzero distance to its reference")

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape != self.reference.shape:
            raise ValueError("Missing or mismatched encoder output")
        return (states - self.reference).square().sum(dim=1) / self.initial


def movement_agreement(directions: torch.Tensor) -> dict:
    """Pairwise alignment and top-decile overlap in the same physical node order."""
    if (directions.ndim != 3 or len(directions) < 2 or not directions.shape[1]
            or directions.shape[2] != 2 or not torch.isfinite(directions).all()):
        raise ValueError("Expected finite member-by-node planar vectors")
    lengths = directions.flatten(1).norm(dim=1)
    if (lengths == 0).any():
        raise ValueError("Undefined cosine for a zero displacement field")
    flat = directions.flatten(1) / lengths[:, None]
    magnitude = directions.norm(dim=2)
    count = ceil(directions.shape[1] / 10)
    top = magnitude.argsort(dim=1, descending=True, stable=True)[:, :count].tolist()
    pairs = []
    for a, b in combinations(range(len(directions)), 2):
        dot = (directions[a] * directions[b]).sum(dim=1)
        pairs.append(dict(members=[a, b], cosine=float(flat[a] @ flat[b]),
                          top_overlap=len(set(top[a]) & set(top[b])) / count,
                          acute_fraction=float((dot > 0).double().mean())))
    return dict(pairs=pairs, top_nodes=top, top_chance=count / directions.shape[1],
                min_cosine=min(p["cosine"] for p in pairs),
                **{k: sum(p[k] for p in pairs) / len(pairs)
                   for k in ("cosine", "top_overlap", "acute_fraction")})
