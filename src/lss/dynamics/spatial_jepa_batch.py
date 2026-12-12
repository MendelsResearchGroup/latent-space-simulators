"""Disjoint-graph spatial AE forward path with graph-isolated attention pooling."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def _attention(pool, values: Tensor, valid: Tensor | None = None) -> Tensor:
    q = pool.query_proj(pool.pool_queries)
    k = pool.key_proj(values)
    v = pool.value_proj(values)
    scores = torch.matmul(q[None], k.transpose(1, 2)) / math.sqrt(pool.hidden_size)
    if valid is not None:
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def pooled(ae, states: Tensor, graph: Tensor, n_graphs: int) -> Tensor:
    """Apply the existing pyramid attention independently to each graph."""
    counts = torch.bincount(graph, minlength=n_graphs)
    if bool((counts == 0).any()):
        raise ValueError("Pooling requires nonempty graphs")
    parts = torch.split(states, counts.tolist())
    padded = pad_sequence(parts, batch_first=True)
    valid = torch.arange(padded.size(1), device=states.device)[None] < counts[:, None]
    pool = ae.pool
    hundred = _attention(pool.nodes_to_100, padded, valid)
    twenty = _attention(pool.tokens_100_to_20, hundred)
    last = pool.tokens_20_to_latent
    q = last.query_proj(last.queries)
    k = last.key_proj(twenty)
    value = last.value_proj(twenty).transpose(1, 2)
    weights = torch.softmax(torch.matmul(q[None], k.transpose(1, 2)) /
                            math.sqrt(last.hidden_size), dim=-1)
    return (weights * value).sum(-1)


def encode(ae, node: Tensor, h0: Tensor, edge: Tensor, index: Tensor,
           graph: Tensor, n_graphs: int) -> tuple[Tensor, Tensor]:
    states = encode_states(ae, node, h0, edge, index)
    return pooled(ae, states, graph, n_graphs), states


def encode_states(ae, node: Tensor, h0: Tensor, edge: Tensor, index: Tensor) -> Tensor:
    edge_delta = ae.aggregate_edges(edge, index, node.size(0))
    initial = ae.node_in(torch.cat((node, ae.reference_to_dynamic(h0) + edge_delta), -1))
    return ae.message_pass(initial, edge, index)


def per_graph_hidden_mse(decoded: Tensor, target: Tensor, hidden: Tensor,
                         graph: Tensor, n_graphs: int) -> Tensor:
    node_error = (decoded - target).square().mean(-1) * hidden
    sums = torch.zeros(n_graphs, dtype=node_error.dtype, device=node_error.device)
    sums.index_add_(0, graph, node_error)
    counts = torch.bincount(graph[hidden], minlength=n_graphs)
    if bool((counts == 0).any()):
        raise ValueError("Every graph needs a hidden region")
    return sums / counts
