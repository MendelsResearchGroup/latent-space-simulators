"""Focused checks for the matched static reference-message experiment."""

import pytest
import torch

from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from lss.dynamics.reference_edge_context import ReferenceEdgeContextAutoEncoder


KWARGS = dict(pos_dim=2, node_feature_dim=2, edge_dim=4, reconstruction_dim=2,
              hidden_size=96, latent_dim=2, latent_tokens=32, message_passing_steps=2,
              message_chunk_size=2)


def models():
    torch.manual_seed(123)
    baseline = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
    torch.manual_seed(77)
    aware = ReferenceEdgeContextAutoEncoder(**KWARGS)
    aware.load_baseline_state(baseline.state_dict())
    torch.manual_seed(77)
    control = ReferenceEdgeContextAutoEncoder(mask_new_stiffness=True, **KWARGS)
    control.load_baseline_state(baseline.state_dict())
    for model in (baseline, aware, control):
        model.set_edge_normalization(torch.tensor([0.2, -0.1, 0.4, 0.5]),
                                     torch.tensor([0.7, 0.8, 0.9, 1.0]),
                                     torch.tensor([-0.3, 0.6, 0.4, 0.5]),
                                     torch.tensor([1.2, 0.5, 0.9, 1.0]))
        model.eval()
    return baseline, aware, control


def graph():
    ref = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    edges = torch.tensor([[0, 0, 1, 2], [1, 2, 3, 3]])
    attr = torch.tensor([[0.8, -1.2, 0.0, 0.3], [0.2, 0.5, 0.1, -0.2],
                         [0.4, 0.1, -0.3, 0.4], [1.0, -0.2, 0.2, -0.5]])
    return ref, edges, attr


def test_warmstart_parity_and_matched_initialization():
    baseline, aware, control = models()
    ref, edges, attr = graph()
    delta = torch.randn_like(ref)
    batch = torch.zeros(len(ref), dtype=torch.long)
    base_h = baseline.encode_reference_graph(ref, attr, edges)
    for model in (aware, control):
        torch.testing.assert_close(model.encode_reference_graph(ref, attr, edges), base_h, rtol=0, atol=0)
        base_out = baseline(delta, ref, attr, attr, edges, batch)
        out = model(delta, ref, attr, attr, edges, batch)
        for a, b in zip(base_out, out):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    aware_params = dict(aware.named_parameters())
    control_params = dict(control.named_parameters())
    assert aware_params.keys() == control_params.keys()
    assert sum(p.numel() for p in aware_params.values()) == sum(p.numel() for p in control_params.values())
    for name in aware_params:
        torch.testing.assert_close(aware_params[name], control_params[name], rtol=0, atol=0)
    assert aware.new_stiffness_mask.item() == 1 and control.new_stiffness_mask.item() == 0


def test_reference_reversal_uses_reference_offset_and_chunking():
    _, aware, _ = models()
    ref, edges, attr = graph()
    aware.edge_reverse_offset.fill_(99)
    with torch.no_grad():
        aware.static_update[-1].weight.normal_(std=0.01)
    reversed_attr = attr.clone()
    reversed_attr[:, :2] = -attr[:, :2] + aware.ref_edge_reverse_offset[:2]
    forward = aware.encode_reference_graph(ref, attr, edges)
    backward = aware.encode_reference_graph(ref, reversed_attr, edges.flip(0))
    torch.testing.assert_close(forward, backward, atol=2e-6, rtol=2e-6)


def test_new_path_has_k_gradients_and_separates_mean_preserving_graphs():
    _, aware, control = models()
    ref = torch.tensor([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    edges = torch.tensor([[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]])
    a = torch.tensor([1., .5, .125, .125, .5, 1.])
    b = torch.tensor([.125, .5, 1., 1., .5, .125])
    attrs = torch.stack([ref[edges[1], 0] - ref[edges[0], 0],
                         ref[edges[1], 1] - ref[edges[0], 1],
                         torch.linalg.vector_norm(ref[edges[1]] - ref[edges[0]], dim=1), a], dim=1)
    other = attrs.clone(); other[:, 3] = b
    for model in (aware, control):
        model.ref_edge_reverse_offset.zero_()
        with torch.no_grad():
            model.static_update[-1].weight.normal_(std=0.02)
    # Share the same nonzero residual weights after the illustrative update.
    control.load_state_dict({**aware.state_dict(), "new_stiffness_mask": control.new_stiffness_mask.clone()})
    base_a = aware.encode_reference_graph(ref, attrs, edges)
    base_b = aware.encode_reference_graph(ref, other, edges)
    assert (base_a - base_b).abs().max() > 1e-8
    torch.testing.assert_close(control.encode_reference_graph(ref, attrs, edges),
                               control.encode_reference_graph(ref, other, edges), atol=2e-6, rtol=2e-6)
    attrs = attrs.clone().requires_grad_(True)
    aware.encode_reference_graph(ref, attrs, edges).square().sum().backward()
    assert attrs.grad[:, 3].abs().sum() > 0
    assert aware.static_message[0].weight.grad[:, -1].abs().sum() > 0


def test_missing_canonical_state_fails_directly():
    _, aware, _ = models()
    state = dict(make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2).state_dict())
    state.pop("ref_node_in.weight")
    with pytest.raises(RuntimeError, match="Baseline state mismatch"):
        aware.load_baseline_state(state)
    with pytest.raises(ValueError, match="compact 2D"):
        ReferenceEdgeContextAutoEncoder(**{**KWARGS, "edge_dim": 5})
