"""A small supervised graph readout for undirected periodic spring networks."""
from typing import NamedTuple

import torch
from torch import nn


class SpringBatch(NamedTuple):
    edge_input: torch.Tensor
    receiver: torch.Tensor
    membership: torch.Tensor
    counts: torch.Tensor


def spring_graph(pos, cell, edges, stiffness):
    """Orient each physical spring both ways and encode positions relative to neighbors."""
    i, j = edges
    delta = pos[j] - pos[i]
    delta = delta - cell * (delta / cell).round()
    directed = torch.cat([delta, -delta], dim=0)
    attrs = torch.cat([directed, stiffness.repeat(2)[:, None]], dim=1)
    return SpringBatch(attrs, torch.cat([i, j]), i.new_zeros(len(pos)), i.new_tensor([len(pos)]))


def collate_springs(graphs):
    counts = torch.cat([g.counts for g in graphs])
    offsets = counts.cumsum(0) - counts
    return SpringBatch(
        torch.cat([g.edge_input for g in graphs]),
        torch.cat([g.receiver + offset for g, offset in zip(graphs, offsets)]),
        torch.arange(len(graphs), device=counts.device).repeat_interleave(counts),
        counts,
    )


class PooledStaticMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3, 12), nn.Tanh())
        self.node = nn.Sequential(nn.Linear(12, 8), nn.Tanh())
        self.out = nn.Linear(8, 1)
        self.register_buffer("center", torch.zeros(3))
        self.register_buffer("scale", torch.ones(3))

    def forward(self, graph):
        attrs, receiver, membership, counts = graph
        h = self.edge((attrs - self.center) / self.scale)
        incoming = h.new_zeros(len(membership), h.shape[-1]).index_add(0, receiver, h)
        nodes = self.node(incoming)
        pooled = nodes.new_zeros(len(counts), nodes.shape[-1]).index_add(0, membership, nodes)
        return self.out(pooled / counts[:, None]).squeeze(-1)
