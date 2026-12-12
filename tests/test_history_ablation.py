"""Interfaces and invariants for the two nonrecurrent history-ablation arms."""

import inspect

import pytest
import torch

from lss.dynamics.history_ablation import (
    PhaseAccelerationPropagator,
    StateDeltaPropagator,
)


@pytest.mark.parametrize(
    ("model_class", "state_dim"),
    [(StateDeltaPropagator, 2), (PhaseAccelerationPropagator, 4)],
)
def test_shapes_permutation_padding_and_gradients(model_class, state_dim):
    torch.manual_seed(42)
    model = model_class()
    state = torch.randn(2, state_dim, requires_grad=True)
    tokens = torch.randn(2, 5, 16, requires_grad=True)
    mask = torch.tensor([[False, False, False, True, True],
                         [False, True, False, False, True]])
    encoded = model.encode_tokens(tokens, mask)
    assert encoded.shape == (2, 5, 64)
    output = model(state, encoded, mask)
    assert output.shape == (2, 2)

    permutation = torch.tensor([4, 2, 0, 3, 1])
    permuted = model(
        state,
        model.encode_tokens(tokens[:, permutation], mask[:, permutation]),
        mask[:, permutation],
    )
    torch.testing.assert_close(output, permuted, atol=1e-6, rtol=1e-6)

    altered = tokens.detach().clone()
    altered[mask] = 1e4
    padded = model(state, model.encode_tokens(altered, mask), mask)
    torch.testing.assert_close(output, padded, atol=1e-6, rtol=1e-6)

    output.square().sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert state.grad.abs().sum() > 0
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert tokens.grad[~mask].abs().sum() > 0
    torch.testing.assert_close(tokens.grad[mask], torch.zeros_like(tokens.grad[mask]))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0


@pytest.mark.parametrize("model_class", [StateDeltaPropagator, PhaseAccelerationPropagator])
def test_rejects_all_masked_graphs(model_class):
    model = model_class()
    tokens = torch.randn(2, 3, 16)
    mask = torch.tensor([[True, True, True], [False, False, True]])
    with pytest.raises(ValueError, match="at least one"):
        model.encode_tokens(tokens, mask)
    with pytest.raises(ValueError, match="at least one"):
        model(torch.randn(2, model._state_dim), torch.randn(2, 3, 64), mask)


def test_current_state_and_phase_have_no_hidden_history():
    assert list(inspect.signature(StateDeltaPropagator.forward).parameters) == [
        "self", "state", "encoded_tokens", "padding_mask"
    ]
    assert list(inspect.signature(PhaseAccelerationPropagator.forward).parameters) == [
        "self", "state", "encoded_tokens", "padding_mask"
    ]
    assert not any(isinstance(module, torch.nn.RNNBase)
                   for model in (StateDeltaPropagator(), PhaseAccelerationPropagator())
                   for module in model.modules())

    model = PhaseAccelerationPropagator()
    model.eval()
    tokens = torch.randn(2, 4, 16)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    encoded = model.encode_tokens(tokens, mask)
    phase = torch.randn(2, 4)
    result = model(phase, encoded, mask)
    model(torch.randn_like(phase), encoded, mask)
    torch.testing.assert_close(model(phase, encoded, mask), result, rtol=0, atol=0)
    with pytest.raises(ValueError, match="state must have shape"):
        StateDeltaPropagator()(phase, encoded, mask)


def test_zero_acceleration_integrates_as_constant_velocity():
    z0 = torch.tensor([[0.3, -0.8]])
    z1 = torch.tensor([[0.7, -0.6]])
    velocity = z1 - z0
    positions = [z0, z1]
    for _ in range(4):
        velocity = velocity + torch.zeros_like(velocity)
        positions.append(positions[-1] + velocity)
    for frame, z in enumerate(positions):
        torch.testing.assert_close(z, z0 + frame * (z1 - z0))


def test_common_modules_match_from_same_seed():
    torch.manual_seed(7)
    delta = StateDeltaPropagator()
    torch.manual_seed(7)
    phase = PhaseAccelerationPropagator()
    for name in ("token_encoder", "cross_attention", "head"):
        for left, right in zip(getattr(delta, name).parameters(),
                               getattr(phase, name).parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
