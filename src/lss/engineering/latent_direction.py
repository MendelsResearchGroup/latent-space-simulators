"""Differentiable frozen-AE response directions for a single original graph."""
from __future__ import annotations

import torch

from lss.data import normalize_dataset_coordinates, normalize_dataset_edges, tag_simulation_source
from lss.dynamics.autoencoder import NodeDeltaMessagePassingReference16AutoEncoder
from lss.dynamics.simulation import batch_delta_graphs


def restore_ae(checkpoint, *, device="cpu", dtype=torch.float32):
    """Restore the exact reference-16 AE and its saved feature normalizers."""
    bundle = torch.load(checkpoint, map_location=device, weights_only=False)
    p, stats = bundle["params"], bundle["stats"]
    if (p["autoencoder_model"] != "message_passing_reference16"
            or p["edge_mode"] != "compact_stored"
            or p["node_feature_mode"] != "normalized_delta"
            or int(p["pos_dim"]) != 2
            or p["static_context_use_physical_reference"] is not True):
        raise ValueError("Expected frozen reference-16 compact-stored AE")
    norm = {k: v.to(device=device, dtype=dtype) for k, v in stats.items() if torch.is_tensor(v)}
    model = NodeDeltaMessagePassingReference16AutoEncoder(
        pos_dim=int(p["pos_dim"]),
        node_feature_dim=norm["node_feature_mean"].numel(),
        edge_dim=norm["edge_mean"].numel(),
        hidden_size=int(p["hidden_size"]),
        latent_dim=int(p["latent_dim"]),
        latent_tokens=int(p["latent_tokens"]),
        reconstruction_dim=norm["target_mean"].numel(),
        message_passing_steps=int(p["message_passing_steps"]),
    ).to(device=device, dtype=dtype)
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"], norm["ref_edge_mean"], norm["ref_edge_std"])
    model.edge_mode = p["edge_mode"]
    model.load_state_dict(bundle["ae_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return {"ae": model, "params": p, "normalizers": norm}


def load_trajectory(path, *, source, index, frames=500):
    sim = list(torch.load(path, map_location="cpu", weights_only=False))[:frames]
    if len(sim) != frames:
        raise ValueError(f"Expected {frames} stored frames")
    normalize_dataset_edges([sim], edge_multiplicity=1, edge_vector_dim=2)
    normalize_dataset_coordinates([sim], mode="position_normalization", pos_dim=2)
    tag_simulation_source(sim, source)
    for graph in sim:
        graph.source_sim_id = index
    return sim


def grouped_springs(sim):
    graph = sim[0]
    groups = {}
    for i, (a, b) in enumerate(graph.edge_index.T.tolist()):
        groups.setdefault(tuple(sorted((a, b))), []).append(i)
    pairs = sorted(groups)
    physical = graph.reference_context_edge_attr
    k = physical[:, 3].detach().float()
    for pair, indices in groups.items():
        if (k[indices] - k[indices[0]]).abs().max() > 1e-5:
            raise ValueError(f"Directed K mismatch at {pair}")
    group_index = torch.tensor([pairs.index(tuple(sorted(pair))) for pair in graph.edge_index.T.tolist()])
    values = torch.tensor([float(k[groups[p][0]]) for p in pairs])
    return pairs, group_index, values


def encode_with_k(bundle, sim, *, frame, group_index, physical_k):
    """Encode observed positions with differentiable pair-tied physical K."""
    p, n = bundle["params"], bundle["normalizers"]
    packed = batch_delta_graphs([sim], [(0, frame)], pos_dim=2, device="cpu",
                                node_feature_mode=p["node_feature_mode"], edge_mode=p["edge_mode"])
    dtype = physical_k.dtype
    node = packed["node_feature"].to(dtype)
    edge = packed["edge_attr"].to(dtype)
    ref = packed["ref_edge_attr"].to(dtype).clone()
    ref[:, 3] = physical_k[group_index]
    node = (node - n["node_feature_mean"]) / n["node_feature_std"]
    edge = (edge - n["edge_mean"]) / n["edge_std"]
    ref = (ref - n["ref_edge_mean"]) / n["ref_edge_std"]
    z, _ = bundle["ae"].encode(node, packed["ref_pos"].to(dtype), edge, ref,
                               packed["edge_index"], packed["batch"])
    return z[0]
