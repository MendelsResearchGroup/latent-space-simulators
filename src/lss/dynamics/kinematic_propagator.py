"""Three-frame latent propagator with explicit kinematic output maps."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class KinematicPropagator(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in ("absolute_next", "acceleration", "direction_speed", "delta_long64"):
            raise ValueError(f"unknown kinematic arm: {arm}")
        self.arm = arm
        self.history = nn.GRU(input_size=2, hidden_size=64, batch_first=True)
        self.mean_projection = nn.Linear(16, 64)
        self.head = nn.Sequential(
            nn.Linear(130, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, 3 if arm == "direction_speed" else 2),
        )
        nn.init.xavier_uniform_(self.head[-1].weight)
        self.head[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, standardized_window: Tensor, standardized_mean_context: Tensor) -> Tensor:
        if standardized_window.ndim != 3 or standardized_window.shape[1:] != (3, 2):
            raise ValueError("window must be [batch,3,2]")
        if standardized_mean_context.shape != (standardized_window.shape[0], 16):
            raise ValueError("mean context must be [batch,16]")
        _, hidden = self.history(standardized_window)
        context = self.mean_projection(standardized_mean_context)
        return self.head(torch.cat((standardized_window[:, -1], hidden[-1], context), dim=-1))


def next_latent(model: KinematicPropagator, window: Tensor, context: Tensor,
                stats: dict[str, Tensor]) -> Tensor:
    normalized_window = (window - stats["z_mean"]) / stats["z_std"]
    normalized_context = (context - stats["context_mean"]) / stats["context_std"]
    output = model(normalized_window, normalized_context)
    if model.arm == "absolute_next":
        return stats["z_mean"] + stats["z_std"] * output
    if model.arm == "acceleration":
        return 2 * window[:, -1] - window[:, -2] + stats["a_mean"] + stats["a_std"] * output
    if model.arm == "direction_speed":
        direction = output[:, :2] / torch.sqrt(output[:, :2].square().sum(-1, keepdim=True) + 1e-8)
        speed = F.softplus(output[:, 2:3]) * stats["mean_step_norm"]
        return window[:, -1] + speed * direction
    return window[:, -1] + stats["dz_mean"] + stats["dz_std"] * output


def fit_kinematic_stats(training: list[dict], base_stats: dict) -> dict:
    """Use only training transitions t=1..498 for extra normalization."""
    acceleration = torch.cat([r["z"][2:] - 2*r["z"][1:-1] + r["z"][:-2] for r in training])
    step_norm = torch.cat([(r["z"][2:] - r["z"][1:-1]).norm(dim=-1) for r in training])
    if acceleration.shape != (len(training) * 498, 2):
        raise ValueError("expected 500-frame training latents")
    result = dict(base_stats)
    result["a_mean"] = acceleration.mean(0)
    result["a_std"] = acceleration.std(0, unbiased=True).clamp_min(1e-6)
    result["mean_step_norm"] = step_norm.mean()
    if not bool(torch.isfinite(result["mean_step_norm"])) or result["mean_step_norm"] <= 0:
        raise ValueError("invalid training step norm")
    return result
