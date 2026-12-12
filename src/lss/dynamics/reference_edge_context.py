"""One residual static edge message for the canonical compact-reference AE."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .autoencoder import NodeDeltaMessagePassingReference16AutoEncoder


class ReferenceEdgeContextAutoEncoder(NodeDeltaMessagePassingReference16AutoEncoder):
    """Preserve the canonical AE and add one nonlinear static neighbour pass.

    ``mask_new_stiffness`` defines the matched control: only the new message
    path sees normalized stiffness as zero. The original reference pooling
    always receives the actual stiffness, including in the control arm.
    """

    def __init__(self, *, mask_new_stiffness: bool = False, **kwargs):
        if kwargs.get("pos_dim") != 2 or kwargs.get("edge_dim") != 4:
            raise ValueError("Reference-edge context requires compact 2D edge attributes.")
        if kwargs.get("latent_dim") != 2 or kwargs.get("message_passing_steps", 2) != 2:
            raise ValueError("Reference-edge context requires canonical latent2/MP2.")
        super().__init__(**kwargs)
        if self.reference_dim != 16:
            raise ValueError("Reference-edge context requires a 16D reference.")
        self.register_buffer(
            "new_stiffness_mask", torch.tensor(0.0 if mask_new_stiffness else 1.0)
        )
        self.static_message = nn.Sequential(nn.Linear(36, 64), nn.GELU(), nn.Linear(64, 16))
        self.static_update = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))
        nn.init.zeros_(self.static_update[-1].weight)
        nn.init.zeros_(self.static_update[-1].bias)

    def load_baseline_state(self, state: dict[str, Tensor]) -> None:
        """Warm-start only the canonical parameters, checking every new key."""
        result = self.load_state_dict(state, strict=False)
        expected = {"new_stiffness_mask"}
        expected.update(name for name in self.state_dict() if name.startswith(("static_message.", "static_update.")))
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise RuntimeError(
                f"Baseline state mismatch: missing={result.missing_keys}, "
                f"unexpected={result.unexpected_keys}"
            )

    def encode_reference_graph(
        self, ref_pos: Tensor, ref_edge_attr: Tensor, edge_index: Tensor
    ) -> Tensor:
        if ref_pos.ndim != 2 or ref_pos.size(1) != 2:
            raise ValueError("Reference positions must be [N, 2].")
        if ref_edge_attr.ndim != 2 or ref_edge_attr.size(1) != 4:
            raise ValueError("Reference edge attributes must be compact [E, 4].")
        if edge_index.ndim != 2 or edge_index.shape != (2, ref_edge_attr.size(0)):
            raise ValueError("Edge index must be [2, E].")
        base = super().encode_reference_graph(ref_pos, ref_edge_attr, edge_index)
        if ref_edge_attr.size(0) == 0:
            return base
        summed = torch.zeros_like(base)
        counts = base.new_zeros((base.size(0), 1))
        row, col = edge_index
        offset = self.ref_edge_reverse_offset[:2].to(ref_edge_attr)
        for start in range(0, ref_edge_attr.size(0), self.message_chunk_size):
            stop = min(start + self.message_chunk_size, ref_edge_attr.size(0))
            forward = ref_edge_attr[start:stop]
            reverse = forward.clone()
            reverse[:, :2] = -forward[:, :2] + offset
            for receiver, sender, attr in (
                (col[start:stop], row[start:stop], forward),
                (row[start:stop], col[start:stop], reverse),
            ):
                attr = torch.cat((attr[:, :3], attr[:, 3:4] * self.new_stiffness_mask), dim=1)
                message = self.static_message(torch.cat((base[receiver], base[sender], attr), dim=1))
                summed.index_add_(0, receiver, message)
                counts.index_add_(0, receiver, torch.ones_like(attr[:, :1]))
        return base + self.static_update(torch.cat((base, summed / counts.clamp_min(1)), dim=1))
