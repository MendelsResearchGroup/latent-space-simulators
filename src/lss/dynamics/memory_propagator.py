"""Warm-started three-frame GRU with reset or carried autonomous memory."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class MemoryPropagator(nn.Module):
    """Keep the historical mean-GRU tensors; vary only state recurrence.

    The external latent has dimension two. ``persistent_memory`` additionally
    carries an internal 64-dimensional GRU state during autonomous prediction.
    """

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ("rolling_reset", "persistent_memory"):
            raise ValueError(f"unknown memory arm: {arm}")
        self.arm = arm
        self.history = nn.GRU(input_size=2, hidden_size=64, batch_first=True)
        self.mean_projection = nn.Linear(16, 64)
        self.head = nn.Sequential(
            nn.Linear(130, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2)
        )

    def forward(self, standardized_window: Tensor, standardized_context: Tensor,
                hidden: Tensor | None) -> tuple[Tensor, Tensor | None]:
        if standardized_window.ndim != 3 or standardized_window.shape[1:] != (3, 2):
            raise ValueError("window must be [batch,3,2]")
        if standardized_context.shape != (standardized_window.shape[0], 16):
            raise ValueError("context must be [batch,16]")
        if self.arm == "rolling_reset":
            if hidden is not None:
                raise ValueError("rolling reset never accepts prior GRU state")
            _, state = self.history(standardized_window)
            next_hidden = None
        elif hidden is None:
            _, state = self.history(standardized_window)
            next_hidden = state
        else:
            if hidden.shape != (1, standardized_window.shape[0], 64):
                raise ValueError("hidden must be [1,batch,64]")
            _, state = self.history(standardized_window[:, -1:, :], hidden)
            next_hidden = state
        context = self.mean_projection(standardized_context)
        delta = self.head(torch.cat((standardized_window[:, -1], state[-1], context), dim=-1))
        return delta, next_hidden


def next_latent(model: MemoryPropagator, window: Tensor, context: Tensor,
                hidden: Tensor | None, stats: dict[str, Tensor]) -> tuple[Tensor, Tensor | None]:
    standardized_window = (window - stats["z_mean"]) / stats["z_std"]
    standardized_context = (context - stats["context_mean"]) / stats["context_std"]
    output, next_hidden = model(standardized_window, standardized_context, hidden)
    following = window[:, -1] + stats["dz_mean"] + stats["dz_std"] * output
    return following, next_hidden
