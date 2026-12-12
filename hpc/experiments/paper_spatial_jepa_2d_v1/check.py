"""CPU real-graph causality, warm parity, EMA and gradient check."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from hpc.experiments.paper_spatial_jepa_2d_v1 import run as S


def main():
    torch.set_num_threads(4)
    S.DEVICE = torch.device("cpu")
    S.J.DEVICE = torch.device("cpu")
    simulations, hashes = S.J.load_raw(0, 0)
    warm, norm = S.J.warm_model()
    h0 = S.J.static_h0(warm, norm, simulations)
    edges = S.reference_edges(simulations, norm)
    row = (0, 7)
    node, edge, index = S.graph_inputs(simulations, norm, row, edges[0])
    original = warm.encode_latent_graph(node, h0[0], edge, index)
    S.S.widen_node_input(warm)
    full = torch.cat((node, torch.zeros(len(node), 1)), -1)
    widened = warm.pool(S.S.encode_nodes(warm, full, h0[0], edge, index))
    parity = float((original - widened).abs().max())
    if parity > 1e-6:
        raise ValueError(f"Warm no-mask latent parity failed: {parity}")
    hidden = S.hidden_for(simulations, row, 123, 1)
    if int(hidden.sum()) != (len(node) + 3) // 4:
        raise ValueError("Wrong hidden count")
    masked_node, masked_edge = S.S.masked_inputs(node, edge, edges[0], index, hidden)
    baseline_z = warm.pool(S.S.encode_nodes(warm, masked_node, h0[0], masked_edge, index))
    torch.manual_seed(99)
    predictor = S.RegionPredictor()
    zstd = S.J.frozen_stats()["z_std"]
    baseline_prediction = predictor(baseline_z[None], h0[0][hidden].mean(0, keepdim=True), zstd)
    changed_node = node.clone()
    changed_node[hidden] += 1000
    changed_edge = edge.clone()
    incident = hidden[index[0]] | hidden[index[1]]
    changed_edge[incident] += 1000
    changed_node, changed_edge = S.S.masked_inputs(changed_node, changed_edge, edges[0], index, hidden)
    changed_z = warm.pool(S.S.encode_nodes(warm, changed_node, h0[0], changed_edge, index))
    changed_prediction = predictor(changed_z[None], h0[0][hidden].mean(0, keepdim=True), zstd)
    leak_z = float((baseline_z - changed_z).abs().max())
    leak_prediction = float((baseline_prediction - changed_prediction).abs().max())
    if leak_z != 0 or leak_prediction != 0:
        raise ValueError("Hidden current motion leaked into student")
    ema = copy.deepcopy(warm).eval().requires_grad_(False)
    h0_train, edge_train = S.prepared(warm, norm, simulations)
    rec, latent, absolute, delta = S.spatial_losses(warm, ema, predictor, norm, zstd,
        simulations, h0_train, edge_train, [(0, 0), (1, 7)], 123, 1, "spatial_jepa")
    if not bool(torch.isfinite(rec)) or not bool(torch.isfinite(latent)):
        raise ValueError("Nonfinite focused loss")
    if float(delta[0].abs().max()) > 1e-7:
        raise ValueError("Teacher frame0 hidden-region delta is nonzero")
    predictor_grad = torch.autograd.grad(latent, tuple(predictor.parameters()),
                                         retain_graph=True)
    encoder_grad = torch.autograd.grad(latent, tuple(warm.node_in.parameters()),
                                       retain_graph=True)
    if not any(float(g.abs().max()) > 0 for g in predictor_grad + encoder_grad):
        raise ValueError("Missing spatial objective gradient")
    if any(p.grad is not None for p in ema.parameters()):
        raise ValueError("EMA teacher received gradients")
    control, inactive, _, _ = S.spatial_losses(warm, ema, predictor, norm, zstd,
        simulations, h0_train, edge_train, [(0, 7)], 123, 1, "masked_ae")
    if float(inactive) != 0 or not bool(torch.isfinite(control)):
        raise ValueError("Control objective changed")
    receipt = {"status": "passed", "scope": "CPU, two real training networks, frames0/7",
        "raw_hashes": hashes, "warm_no_mask_parity_max_abs": parity,
        "hidden_node_and_incident_edge_leak_z_max_abs": leak_z,
        "hidden_node_and_incident_edge_leak_predictor_max_abs": leak_prediction,
        "teacher_frame0_delta_max_abs": float(delta[0].abs().max()),
        "absolute_target_variance": absolute.var(0).tolist(),
        "delta_target_variance": delta.var(0).tolist(),
        "predictor_gradient_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in predictor_grad]))),
        "encoder_gradient_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in encoder_grad]))),
        "ema_gradient_none": True, "control_latent_objective_inactive": True}
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.J.dump(S.OUT / "focused_check.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
