"""Rolling three-frame latent dynamics with frozen-AE graph context."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class RollingHistoryGraphPropagator(nn.Module):
    """Predict standardized delta-z from a rolling latent window.

    ``attention=False`` uses standardized mean reference context; ``True``
    attends from the current GRU history to all frozen reference-node tokens.
    GRU state is reset for every three-frame call, never carried across steps.
    """

    def __init__(self, *, attention: bool, latent_dim: int = 2):
        super().__init__()
        self.attention = bool(attention)
        self.history = nn.GRU(input_size=latent_dim, hidden_size=64, batch_first=True)
        if self.attention:
            self.token_encoder = nn.Sequential(
                nn.LayerNorm(16), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64)
            )
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=64, num_heads=4, dropout=0.0, batch_first=True
            )
        else:
            self.mean_projection = nn.Linear(16, 64)
        self.head = nn.Sequential(
            nn.Linear(latent_dim + 64 + 64, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, latent_dim)
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        self.head[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.head[-1].bias)

    def encode_tokens(self, tokens: Tensor, padding_mask: Tensor) -> Tensor:
        if not self.attention:
            raise ValueError("node tokens belong only to the attention arm")
        if tokens.ndim != 3 or tokens.shape[-1] != 16:
            raise ValueError("tokens must have shape [batch,nodes,16]")
        if padding_mask.shape != tokens.shape[:2] or padding_mask.dtype != torch.bool:
            raise ValueError("padding mask must be boolean [batch,nodes]")
        if bool(padding_mask.all(dim=1).any()):
            raise ValueError("every graph needs at least one reference node")
        return self.token_encoder(tokens)

    def forward(
        self, window: Tensor, mean_context: Tensor, *,
        encoded_tokens: Tensor | None = None,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        if window.ndim != 3 or window.shape[1:] != (3, self.history.input_size):
            raise ValueError(f"window must have shape [batch,3,{self.history.input_size}]")
        if mean_context.shape != (window.shape[0], 16):
            raise ValueError("mean context must have shape [batch,16]")
        _, hidden = self.history(window)
        history = hidden[-1]
        if self.attention:
            if encoded_tokens is None or padding_mask is None:
                raise ValueError("attention arm requires encoded tokens and padding mask")
            if encoded_tokens.shape[:2] != padding_mask.shape or encoded_tokens.shape[-1] != 64:
                raise ValueError("encoded tokens/mask must have matching batch and node axes")
            if bool(padding_mask.all(dim=1).any()):
                raise ValueError("all-masked graph is invalid")
            context = self.cross_attention(
                history[:, None, :], encoded_tokens, encoded_tokens,
                key_padding_mask=padding_mask, need_weights=False,
            )[0][:, 0, :]
        else:
            if encoded_tokens is not None or padding_mask is not None:
                raise ValueError("mean-context arm does not accept node tokens")
            context = self.mean_projection(mean_context)
        return self.head(torch.cat((window[:, -1], history, context), dim=-1))


__all__ = ["RollingHistoryGraphPropagator"]
