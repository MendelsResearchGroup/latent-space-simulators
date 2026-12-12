"""Float64 feature packing for the frozen AE40 normalized-delta/compact-stored route."""
from __future__ import annotations

import torch


def batch_delta_graphs(sims, rows, *, pos_dim, device, node_feature_mode, edge_mode):
    if len(sims) != 1 or len(rows) != 1 or rows[0][0] != 0:
        raise ValueError("Precision route requires one trajectory and one frame")
    if pos_dim != 2 or node_feature_mode != "normalized_delta" or edge_mode != "compact_stored":
        raise ValueError((pos_dim, node_feature_mode, edge_mode))
    sim = sims[0]
    frame = int(rows[0][1])
    ref = sim[0]
    cur = sim[frame]
    ref_pos = ref.x[:, :2].to(device).double()
    cur_pos = cur.x[:, :2].to(device).double()
    scale = (ref_pos.max(dim=0).values - ref_pos.min(dim=0).values).clamp_min(1e-6)
    node = (cur_pos - ref_pos) / scale.reshape(1, -1)
    ref_edge = ref.edge_attr.to(device).double()
    cur_edge = cur.edge_attr.to(device).double()
    stretch = cur_edge[:, 2:3] - ref_edge[:, 2:3]
    edge = torch.cat((cur_edge[:, :2] - ref_edge[:, :2], stretch,
                      stretch / ref_edge[:, 2:3].clamp_min(1e-6),
                      cur_edge[:, 4:]), dim=-1)
    ref_feature = ref.reference_context_edge_attr.to(device).double()
    reference_positions = ref.reference_context_positions
    return {"node_feature": node, "edge_attr": edge,
            "ref_edge_attr": ref_feature,
            "ref_pos": reference_positions[:, :2].to(device).double(),
            "edge_index": ref.edge_index.to(device).long(),
            "batch": torch.zeros(ref_pos.size(0), dtype=torch.long, device=device)}
