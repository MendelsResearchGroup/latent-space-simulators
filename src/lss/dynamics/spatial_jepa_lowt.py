"""Portable same-frame spatial JEPA objective for the low-temperature paper fits.

Uses the original spatial_jepa mask and graph-isolated pooling implementation.
"""
from __future__ import annotations

import torch
from torch import nn

from . import spatial_jepa as S
from . import spatial_jepa_batch as B
from .simulation import (batch_delta_graphs, compact_reference_edge_features,
                         reference_positions_for_model)


class RegionPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(18, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, z, hidden_h0, z_std):
        return self.net(torch.cat((z / z_std, hidden_h0), dim=-1))


def pack(simulations, rows, device):
    return batch_delta_graphs(simulations, rows, pos_dim=2, device=device,
                              node_feature_mode="normalized_delta", edge_mode="compact_stored")


def prepared(ae, norm, simulations):
    device = next(ae.parameters()).device
    h0, edges = [], []
    ae.eval()
    with torch.no_grad():
        for sim in simulations:
            ref = sim[0]
            ref_pos = reference_positions_for_model(ref, pos_dim=2, device=device)
            ref_attr = compact_reference_edge_features(ref, pos_dim=2, device=device)
            h0.append(ae.encode_reference_graph(ref_pos,
                (ref_attr - norm["ref_edge_mean"]) / norm["ref_edge_std"],
                ref.edge_index.long().to(device)).detach())
            packed = pack([sim], [(0, 0)], device)
            edges.append((packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"])
    return h0, edges


def hidden_for(simulations, row, seed, epoch, device):
    i, t = row
    ref = simulations[i][0]
    return S.connected_mask(ref.edge_index, len(ref.x), seed, epoch,
                            str(ref.source_name), int(ref.source_sim_id), t).to(device)


def unmasked_latent(ae, norm, simulations, h0, edges, row):
    i, _ = row
    device = next(ae.parameters()).device
    packed = pack(simulations, [row], device)
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    if edge.shape != edges[i].shape:
        raise ValueError("Reference/current edge alignment changed")
    flag = torch.zeros(len(node), 1, device=device, dtype=node.dtype)
    return ae.pool(S.encode_nodes(ae, torch.cat((node, flag), -1), h0[i],
                                  edge, packed["edge_index"]))


def unmasked_latents_many(ae, norm, simulations, h0, rows):
    device = next(ae.parameters()).device
    packed = pack(simulations, rows, device)
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    flag = torch.zeros(len(node), 1, device=device, dtype=node.dtype)
    static = torch.cat([h0[i] for i, _ in rows])
    z, _ = B.encode(ae, torch.cat((node, flag), -1), static, edge,
                    packed["edge_index"], packed["batch"], len(rows))
    if z.shape != (len(rows), 2):
        raise ValueError("Unmasked warm latent batch shape changed")
    return z


def spatial_losses(ae, ema, predictor, norm, z_std, simulations, h0, edges,
                   rows, seed, epoch, arm="spatial_jepa"):
    if arm != "spatial_jepa":
        raise ValueError("Only the frozen spatial JEPA arm is requested")
    device = next(ae.parameters()).device
    packed = pack(simulations, rows, device)
    graph, index = packed["batch"], packed["edge_index"]
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    h = torch.cat([h0[i] for i, _ in rows])
    hidden = torch.cat([hidden_for(simulations, row, seed, epoch, device) for row in rows])
    reference = torch.cat([edges[i] for i, _ in rows])
    masked_node, masked_edge = S.masked_inputs(node, edge, reference, index, hidden)
    z, _ = B.encode(ae, masked_node, h, masked_edge, index, graph, len(rows))
    decoded = ae.decode(z, h, graph)
    target = (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]
    recon = B.per_graph_hidden_mse(decoded, target, hidden, graph, len(rows)).mean()
    with torch.no_grad():
        full = torch.cat((node, torch.zeros_like(node[:, :1])), -1)
        full_states = B.encode_states(ema, full, h, edge, index)
        hidden_graph = graph[hidden]
        teacher = B.pooled(ema, full_states[hidden], hidden_graph, len(rows))
        base_packed = pack(simulations, [(i, 0) for i, _ in rows], device)
        base_node = (base_packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
        base_edge = (base_packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
        base_states = B.encode_states(ema,
            torch.cat((base_node, torch.zeros_like(base_node[:, :1])), -1),
            h, base_edge, base_packed["edge_index"])
        teacher0 = B.pooled(ema, base_states[hidden], hidden_graph, len(rows))
        displacement = teacher - teacher0
    hidden_h0 = torch.zeros(len(rows), h.size(1), device=device, dtype=h.dtype)
    hidden_h0.index_add_(0, hidden_graph, h[hidden])
    hidden_h0 /= torch.bincount(hidden_graph, minlength=len(rows))[:, None]
    predicted = predictor(z, hidden_h0, z_std)
    latent = ((predicted - displacement) / z_std).square().mean(-1).mean()
    return recon, latent, teacher, displacement


@torch.no_grad()
def ae_validation(ae, norm, simulations, h0, edges, seed, epoch, folder, sources):
    ae.eval()
    totals = {source: [0., 0] for source in sources}
    device = next(ae.parameters()).device
    for i, sim in enumerate(simulations):
        source = str(sim[0].source_name)
        for first in range(0, 201, 32):
            rows = [(i, t) for t in range(first, min(first + 32, 201))]
            packed = pack(simulations, rows, device)
            graph, index = packed["batch"], packed["edge_index"]
            node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
            edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
            hidden = torch.cat([hidden_for(simulations, row, seed, -1, device) for row in rows])
            reference = torch.cat([edges[i] for _ in rows])
            masked_node, masked_edge = S.masked_inputs(node, edge, reference, index, hidden)
            static = torch.cat([h0[i] for _ in rows])
            z, _ = B.encode(ae, masked_node, static, masked_edge, index, graph, len(rows))
            decoded = ae.decode(z, static, graph)
            target = (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]
            values = B.per_graph_hidden_mse(decoded, target, hidden, graph, len(rows))
            totals[source][0] += float(values.sum())
            totals[source][1] += len(rows)
    by_source = {s: {"hidden_position_mse": v[0]/v[1], "graphs": v[1]}
                 for s, v in totals.items()}
    score = sum(by_source[s]["hidden_position_mse"] for s in sources)/len(sources)
    return {"epoch": epoch, "fixed_mask_epoch": -1, "score": score,
            "source": by_source}


@torch.no_grad()
def update_ema(online, target, momentum=.99):
    for current, prior in zip(online.parameters(), target.parameters()):
        prior.lerp_(current, 1-momentum)
    for name, value in online.named_buffers():
        dict(target.named_buffers())[name].copy_(value)
