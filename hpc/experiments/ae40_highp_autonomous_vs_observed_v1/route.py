"""Differentiable edited frame-zero route for the frozen AE40/delta propagator."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry"))
sys.path.insert(0, str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10"))
import rank_nodes as original
from precision_packer import batch_delta_graphs
from lss.dynamics.training import latent_step


def edited_frame_zero(sim, atoms, delta):
    """Apply a position edit to physical reference, model graph, and rest lengths."""
    graph = sim[0]
    pairs = graph.edge_index.long()
    half = graph.reference_box_half_extent.double()
    box = 2 * half
    move = delta.double()
    source = torch.as_tensor(atoms, dtype=torch.float64)
    _, old_rest = original.min_image(source, pairs, box)
    _, new_rest = original.min_image(source + move, pairs, box)
    if bool((new_rest <= 0).any()):
        raise ValueError("Edited nonpositive spring length")
    item = copy.copy(graph)
    base = graph.x.double()
    item.x = base.clone()
    item.x[:, :2] = base[:, :2] + move / half
    if hasattr(graph, "pos") and isinstance(graph.pos, torch.Tensor):
        item.pos = item.x[:, :2]
    image_box = graph.box_tensor.double()
    vector0, length0 = original.min_image(base[:, :2], pairs, image_box)
    vector, length = original.min_image(item.x[:, :2], pairs, image_box)
    stored = graph.edge_attr.double()
    item.edge_attr = torch.cat((stored[:, :2] + vector - vector0,
                                (stored[:, 2] + length - length0)[:, None],
                                stored[:, 3:]), dim=1)
    stored_ref = graph.reference_context_edge_attr.double()
    reference0 = graph.reference_context_positions[:, :2].double()
    vector0, length0 = original.min_image(reference0, pairs, box)
    reference = reference0 + move
    vector, length = original.min_image(reference, pairs, box)
    item.reference_context_positions = reference
    item.reference_context_edge_attr = torch.cat((stored_ref[:, :2] + vector - vector0,
        (stored_ref[:, 2] + length - length0)[:, None], stored_ref[:, 3:]), dim=1)
    return item


def rollout_latents(bundle, sim, atoms, delta, targets=(1, 5, 10, 20, 50)):
    """Return selected autonomous latents; no observed frame after zero is read."""
    if len(sim) != 1:
        raise ValueError("Autonomous input must contain frame zero only")
    item = edited_frame_zero(sim, atoms, delta)
    params = bundle["params"]
    packed = batch_delta_graphs([[item]], [(0, 0)], pos_dim=2, device="cpu",
        node_feature_mode=params["node_feature_mode"], edge_mode=params["edge_mode"])
    norm = bundle["normalizers"]
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    ref_edge = (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    ae = bundle["ae"]
    z, _ = ae.encode(node, packed["ref_pos"], edge, ref_edge,
                     packed["edge_index"], packed["batch"])
    h0 = ae.encode_reference_graph(packed["ref_pos"], ref_edge, packed["edge_index"])
    context = h0.mean(dim=0)
    outputs = {}
    state = z[0]
    for frame in range(1, max(targets) + 1):
        state = latent_step(bundle["dyn"], state, bundle["latent_stats"],
                            loss_mode="delta", context=context)
        if frame in targets:
            outputs[frame] = state
    return z[0], context, outputs
