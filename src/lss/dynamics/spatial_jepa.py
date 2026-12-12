"""Same-frame connected masks and hidden-region targets for the 2D spatial study."""

from __future__ import annotations

import hashlib
import math
import random

import torch
from torch import Tensor


def connected_mask(edge_index: Tensor, n_nodes: int, seed: int, epoch: int,
                   source: str, trajectory_id: int, frame: int) -> Tensor:
    """Select ceil(25%) nodes by reference-graph BFS with stable tie ordering."""
    if n_nodes < 1:
        raise ValueError("Empty graph")
    key = f"{seed}|{epoch}|{source}|{trajectory_id}|{frame}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    neighbours = [set() for _ in range(n_nodes)]
    for a, b in edge_index.detach().cpu().T.tolist():
        neighbours[a].add(b)
        neighbours[b].add(a)
    target = math.ceil(n_nodes / 4)
    order = list(range(n_nodes))
    rng.shuffle(order)
    for root in order:
        seen: set[int] = {root}
        chosen: list[int] = []
        queue = [root]
        while queue and len(chosen) < target:
            node = queue.pop(0)
            chosen.append(node)
            adjacent = sorted(neighbours[node])
            rng.shuffle(adjacent)
            for other in adjacent:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        if len(chosen) == target:
            mask = torch.zeros(n_nodes, dtype=torch.bool)
            mask[chosen] = True
            return mask
    raise ValueError("No reference-graph component contains 25% of nodes")


def masked_inputs(node: Tensor, current_edge: Tensor, reference_edge: Tensor,
                  edge_index: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
    """Hide motion and every current edge touching a hidden node."""
    if node.shape != (hidden.numel(), 2) or current_edge.shape != reference_edge.shape:
        raise ValueError("Spatial masking input shape changed")
    flag = hidden.to(node.dtype).unsqueeze(-1)
    node_view = torch.cat((node.masked_fill(hidden[:, None], 0), flag), dim=-1)
    incident = hidden[edge_index[0]] | hidden[edge_index[1]]
    edge_view = torch.where(incident[:, None], reference_edge, current_edge)
    return node_view, edge_view


def encode_nodes(ae, node: Tensor, h0: Tensor, edge: Tensor,
                 edge_index: Tensor) -> Tensor:
    """Exactly the existing encode_latent_graph path through message passing."""
    edge_delta = ae.aggregate_edges(edge, edge_index, node.size(0))
    initial = ae.node_in(torch.cat((node, ae.reference_to_dynamic(h0) + edge_delta), dim=-1))
    return ae.message_pass(initial, edge, edge_index)


def encode_regions(ae, node: Tensor, h0: Tensor, edge: Tensor,
                   edge_index: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
    states = encode_nodes(ae, node, h0, edge, edge_index)
    return ae.pool(states), ae.pool(states[hidden])


def widen_node_input(ae) -> None:
    """Add a zero-initialized mask flag to the warm AE's dynamic node input."""
    old = ae.node_in
    if old.in_features != 2 + ae.hidden_size:
        raise ValueError("Expected warm two-channel dynamic input")
    new = torch.nn.Linear(old.in_features + 1, old.out_features,
                          device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        new.weight[:, :2].copy_(old.weight[:, :2])
        new.weight[:, 2].zero_()
        new.weight[:, 3:].copy_(old.weight[:, 2:])
        new.bias.copy_(old.bias)
    ae.node_in = new
    ae.node_feature_dim = 3
