"""Relative motion supervision derived from the same node displacement decoder."""
import torch


def spring_mse(residual, edge_index, graph, n_graphs, active):
    """Mean squared vector error per graph on springs touching an active node.

    residual is predicted minus observed displacement in identical coordinates.
    A fixed periodic image convention adds the same translation to each
    endpoint difference in prediction and truth, so it cancels here.
    """
    i, j = edge_index
    incident = active[i] | active[j]
    error = (residual[j] - residual[i]).square().mean(-1)
    owner = graph[i]
    sums = error.new_zeros(n_graphs).index_add_(0, owner, error * incident)
    counts = error.new_zeros(n_graphs).index_add_(0, owner, incident.to(error.dtype))
    # Every training graph has bonds and its hidden region is connected.
    # An empty selection should produce a nonfinite loss, never a silent zero.
    return sums / counts
