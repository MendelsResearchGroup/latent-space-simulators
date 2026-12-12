"""Three-frame predictive AE operations for the matched mixed200 experiment.

The six dynamic input channels are three causal, individually standardized
two-coordinate displacements. The reference encoder and decoder architecture
is unchanged, but their weights are trainable in both arms. The joint arm may
adapt AE weights and static context through future-position gradients; any
response gain cannot be attributed to motion encoding alone.
"""
from __future__ import annotations

import copy

import torch

from .canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from .propagator import make_latent_propagator
from .simulation import batch_delta_graphs


def expand_warm_ae(old_ae: torch.nn.Module) -> torch.nn.Module:
    """Warm-start AE6 from AE2 with zero historical-channel weights."""
    if old_ae.node_feature_dim != 2 or tuple(old_ae.node_in.weight.shape) != (96, 98):
        raise ValueError("Expected frozen Reference16MP2 AE2 node input [96,98]")
    ae = make_canonical_autoencoder(pos_dim=2, node_feature_dim=6,
                                    edge_feature_dim=4, reconstruction_dim=2,
                                    config=CanonicalDynamicsConfig(latent_dim=2))
    if tuple(ae.node_in.weight.shape) != (96, 102):
        raise ValueError("Expected expanded AE6 node input [96,102]")
    state = copy.deepcopy(old_ae.state_dict())
    old_weight = state.pop("node_in.weight")
    new_weight = torch.zeros_like(ae.node_in.weight)
    new_weight[:, 4:6] = old_weight[:, :2]
    new_weight[:, 6:] = old_weight[:, 2:]
    ae.load_state_dict({**state, "node_in.weight": new_weight}, strict=True)
    # These reversal offsets are nonpersistent buffers, hence absent from
    # state_dict even though both reference and dynamic edge messages use them.
    if tuple(old_ae.edge_reverse_offset.shape) != (4,) or \
       tuple(old_ae.ref_edge_reverse_offset.shape) != (4,):
        raise ValueError("Frozen edge-reversal buffers changed")
    ae.edge_reverse_offset.copy_(old_ae.edge_reverse_offset)
    ae.ref_edge_reverse_offset.copy_(old_ae.ref_edge_reverse_offset)
    return ae


def load_joint_checkpoint(path):
    """Load a selected AE6/F pair, restoring nonpersistent edge offsets."""
    item = torch.load(path, map_location="cpu", weights_only=False)
    norm = item["normalizers"]
    ae = make_canonical_autoencoder(pos_dim=2, node_feature_dim=6,
                                    edge_feature_dim=4, reconstruction_dim=2,
                                    config=CanonicalDynamicsConfig(latent_dim=2))
    ae.load_state_dict(item["ae_state_dict"], strict=True)
    ae.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                              norm["ref_edge_mean"], norm["ref_edge_std"])
    prop = make_first_order_propagator()
    prop.load_state_dict(item["propagator_state_dict"], strict=True)
    return ae, prop, norm, item["latent_statistics"]


def make_first_order_propagator() -> torch.nn.Module:
    return make_latent_propagator(
        latent_dim=2, hidden_size=64, model_type="delta_mlp",
        context_dim=16, graph_context_dim=64, context_pool_mode="attention")


def pack_history(ae, norm: dict, simulations: list, target_cache: list,
                 rows: list[tuple[int, int]]):
    """Encode only frames at or before each base time; current-frame edges."""
    if not rows:
        raise ValueError("Empty history batch")
    packed = batch_delta_graphs(simulations, rows, pos_dim=2, device="cpu",
                                node_feature_mode="normalized_delta",
                                edge_mode="compact_stored")
    dynamic = torch.cat([
        torch.cat([target_cache[i][max(0, t - 2)],
                   target_cache[i][max(0, t - 1)], target_cache[i][t]], dim=-1)
        for i, t in rows], dim=0)
    if dynamic.shape != (packed["node_feature"].shape[0], 6):
        raise ValueError("History dynamic shape mismatch")
    if not torch.allclose(dynamic[:, 4:6], packed["node_feature"], atol=2e-7, rtol=0):
        raise ValueError("Current history channel differs from packed displacement")
    if tuple(norm["node_feature_mean"].shape) != (1, 2) or \
            tuple(norm["node_feature_std"].shape) != (1, 2):
        raise ValueError("Expected frozen two-channel normalizer")
    mean = norm["node_feature_mean"].repeat(1, 3)
    std = norm["node_feature_std"].repeat(1, 3)
    z, h0 = ae.encode((dynamic - mean) / std, packed["ref_pos"],
                      (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
                      (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
                      packed["edge_index"], packed["batch"])
    if tuple(z.shape) != (len(rows), 2) or tuple(h0.shape) != (len(dynamic), 16):
        raise ValueError("Expanded AE encoded shapes changed")
    return z, h0, packed


def encoded_context(prop, h0: torch.Tensor, batch: torch.Tensor, graphs: int):
    if tuple(h0.shape)[1:] != (16,) or batch.numel() != h0.shape[0]:
        raise ValueError("Static node-context shape mismatch")
    context = torch.cat([prop.context_projection(h0[batch == j])
                         for j in range(graphs)], dim=0)
    if tuple(context.shape) != (graphs, 64):
        raise ValueError("Encoded graph-context shape mismatch")
    return context


def rollout_latents(prop, stats: dict, z0: torch.Tensor,
                    context: torch.Tensor, steps: int):
    if tuple(z0.shape)[1:] != (2,) or tuple(context.shape) != (z0.shape[0], 64):
        raise ValueError("Latent/context rollout shapes changed")
    z = z0
    output = []
    for _ in range(steps):
        dz = prop((z - stats["z_mean"]) / stats["z_std"],
                  context, context_is_encoded=True)
        z = z + stats["dz_mean"] + stats["dz_std"] * dz
        output.append(z)
    return torch.stack(output)


def graph_position_loss(decoded: torch.Tensor, truth: torch.Tensor,
                        batch: torch.Tensor, graphs: int):
    error = (decoded - truth).square().mean(-1)
    return torch.stack([error[batch == j].mean() for j in range(graphs)]).mean()


def joint_losses(ae, prop, norm: dict, stats: dict,
                 simulations: list, targets: list,
                 rows: list[tuple[int, int]]):
    if any(t < 0 or t > 489 for _, t in rows):
        raise ValueError("Training base must be in 0..489")
    z, h0, packed = pack_history(ae, norm, simulations, targets, rows)
    batch = packed["batch"]
    graphs = len(rows)
    current = torch.cat([targets[i][t] for i, t in rows])
    standard = lambda x: (x - norm["target_mean"]) / norm["target_std"]
    current_loss = graph_position_loss(ae.decode(z, h0, batch),
                                       standard(current), batch, graphs)
    context = encoded_context(prop, h0, batch, graphs)
    predicted = rollout_latents(prop, stats, z, context, 10)
    future_parts = []
    for offset in (1, 5, 10):
        truth = torch.cat([targets[i][t + offset] for i, t in rows])
        future_parts.append(graph_position_loss(
            ae.decode(predicted[offset - 1], h0, batch),
            standard(truth), batch, graphs))
    future_loss = torch.stack(future_parts).mean()
    if not bool(torch.isfinite(current_loss)) or not bool(torch.isfinite(future_loss)):
        raise FloatingPointError("Nonfinite joint position loss")
    return current_loss, future_loss


def route_gradients(current_loss, future_loss, ae, prop, *, arm: str):
    """Give F the same future gradient; AE gets L0 or L0+Lfuture."""
    if arm not in ("reconstruction_gradient_control", "predictive_joint"):
        raise ValueError("Unknown fixed experiment arm")
    ae_parameters = list(ae.parameters())
    prop_parameters = list(prop.parameters())
    prop_grads = torch.autograd.grad(future_loss, prop_parameters,
                                     retain_graph=True, allow_unused=False)
    ae_objective = current_loss if arm == "reconstruction_gradient_control" \
        else current_loss + future_loss
    ae_grads = torch.autograd.grad(ae_objective, ae_parameters,
                                   allow_unused=False)
    for parameter, grad in zip(ae_parameters, ae_grads):
        parameter.grad = grad
    for parameter, grad in zip(prop_parameters, prop_grads):
        parameter.grad = grad
    return {"ae_grad_norm_before_clip": float(torch.nn.utils.clip_grad_norm_(
                ae_parameters, 1.0, error_if_nonfinite=True)),
            "prop_grad_norm_before_clip": float(torch.nn.utils.clip_grad_norm_(
                prop_parameters, 1.0, error_if_nonfinite=True))}
