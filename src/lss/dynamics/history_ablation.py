"""Static-graph latent dynamics for the observed-history ablation."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class _StaticGraphAttentionPropagator(nn.Module):
    """Shared frozen-AE token attention and delta/acceleration prediction head."""

    def __init__(self, *, state_dim: int):
        super().__init__()
        self.token_encoder = nn.Sequential(
            nn.LayerNorm(16), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64)
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=64, num_heads=4, dropout=0.0, batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(2 + 64 + 64, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        self.head[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.head[-1].bias)
        # Initialize shared modules first so they match across the two arms
        # when constructed with the same random seed.
        self.query_encoder = nn.Sequential(
            nn.Linear(state_dim, 64), nn.GELU(), nn.Linear(64, 64)
        )
        self._state_dim = state_dim

    @staticmethod
    def _check_mask(padding_mask: Tensor, batch: int, nodes: int) -> None:
        if padding_mask.shape != (batch, nodes) or padding_mask.dtype != torch.bool:
            raise ValueError("padding mask must be boolean [batch,nodes]")
        if bool(padding_mask.all(dim=1).any()):
            raise ValueError("every graph needs at least one reference node")

    def encode_tokens(self, tokens: Tensor, padding_mask: Tensor) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != 16:
            raise ValueError("tokens must have shape [batch,nodes,16]")
        self._check_mask(padding_mask, tokens.shape[0], tokens.shape[1])
        return self.token_encoder(tokens)

    def forward(
        self, state: Tensor, encoded_tokens: Tensor, padding_mask: Tensor
    ) -> Tensor:
        if state.ndim != 2 or state.shape[1] != self._state_dim:
            raise ValueError(f"state must have shape [batch,{self._state_dim}]")
        if (
            encoded_tokens.ndim != 3
            or encoded_tokens.shape[0] != state.shape[0]
            or encoded_tokens.shape[-1] != 64
        ):
            raise ValueError("encoded tokens must have shape [batch,nodes,64]")
        self._check_mask(padding_mask, state.shape[0], encoded_tokens.shape[1])
        query = self.query_encoder(state)
        context = self.cross_attention(
            query[:, None, :], encoded_tokens, encoded_tokens,
            key_padding_mask=padding_mask, need_weights=False,
        )[0][:, 0, :]
        return self.head(torch.cat((state[:, :2], query, context), dim=-1))


class StateDeltaPropagator(_StaticGraphAttentionPropagator):
    """Predict standardized delta-z using only the current standardized z."""

    def __init__(self):
        super().__init__(state_dim=2)


class PhaseAccelerationPropagator(_StaticGraphAttentionPropagator):
    """Predict standardized acceleration from standardized (z, v)."""

    def __init__(self):
        super().__init__(state_dim=4)


__all__ = ["StateDeltaPropagator", "PhaseAccelerationPropagator"]
