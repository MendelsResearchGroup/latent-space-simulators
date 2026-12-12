"""Three-frame latent-delta propagator without static graph context."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class HistoryOnlyPropagator(nn.Module):
    """Reset a GRU on every three-frame window and predict standardized delta-z."""

    def __init__(self):
        super().__init__()
        self.history = nn.GRU(input_size=2, hidden_size=64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(2 + 64, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        self.head[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, window: Tensor) -> Tensor:
        if window.ndim != 3 or window.shape[1:] != (3, 2):
            raise ValueError("window must have shape [batch,3,2]")
        _, hidden = self.history(window)
        return self.head(torch.cat((window[:, -1], hidden[-1]), dim=-1))


__all__ = ["HistoryOnlyPropagator"]
