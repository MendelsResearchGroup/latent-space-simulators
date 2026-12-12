"""Two-round static reference-graph context for latent dynamics."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ReferenceGraphContext(nn.Module):
    """Return an initially zero 64D residual for each reference node.

    ``local_control`` retains incident-edge processing and all parameters,
    but substitutes the receiver state for the neighbor state in messages.
    """

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ("neighbor_mp", "local_control"):
            raise ValueError(f"Unknown reference-context arm: {mode}")
        self.mode = mode
        self.node_encoder = nn.Sequential(nn.Linear(18, 32), nn.GELU())
        self.edge_encoder = nn.Sequential(nn.Linear(4, 32), nn.GELU())
        self.message = nn.ModuleList([
            nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 32))
            for _ in range(2)
        ])
        self.update = nn.ModuleList([
            nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32))
            for _ in range(2)
        ])
        self.norm = nn.ModuleList([nn.LayerNorm(32) for _ in range(2)])
        self.readout = nn.Linear(32, 64)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, ref_pos: Tensor, h0: Tensor, receiver: Tensor,
                neighbor: Tensor, edge_attr: Tensor) -> Tensor:
        if ref_pos.ndim != 2 or ref_pos.shape[1] != 2 or h0.shape != (len(ref_pos), 16):
            raise ValueError("Expected aligned physical reference positions [N,2] and h0 [N,16]")
        if receiver.ndim != 1 or neighbor.shape != receiver.shape or \
                edge_attr.shape != (len(receiver), 4):
            raise ValueError("Expected directed receiver/neighbor [E] and edge attributes [E,4]")
        if len(receiver) == 0 or len(ref_pos) == 0:
            raise ValueError("Reference graph cannot be empty")
        if int(torch.minimum(receiver.min(), neighbor.min())) < 0 or \
                int(torch.maximum(receiver.max(), neighbor.max())) >= len(ref_pos):
            raise ValueError("Reference edge endpoint outside node range")
        state = self.node_encoder(torch.cat((ref_pos, h0), dim=-1))
        edge = self.edge_encoder(edge_attr)
        for message, update, norm in zip(self.message, self.update, self.norm):
            neighbor_state = state[neighbor] if self.mode == "neighbor_mp" else state[receiver]
            sent = message(torch.cat((state[receiver], neighbor_state, edge), dim=-1))
            aggregate = torch.zeros_like(state).index_add(0, receiver, sent)
            degree = torch.bincount(receiver, minlength=len(state)).to(state).clamp_min_(1)[:, None]
            mean = aggregate / degree
            state = norm(state + update(torch.cat((state, mean), dim=-1)))
        return self.readout(state)
