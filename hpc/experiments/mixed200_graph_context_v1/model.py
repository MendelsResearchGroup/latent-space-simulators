"""Experiment-specific warm attention GRU with a static graph residual."""
from __future__ import annotations

import torch

from history_graph_propagator import RollingHistoryGraphPropagator
from reference_graph_context import ReferenceGraphContext


class GraphContextPropagator(RollingHistoryGraphPropagator):
    def __init__(self, mode: str):
        super().__init__(attention=True)
        self.graph_context = ReferenceGraphContext(mode)

    def encode_tokens_with_graph(self, tokens, padding_mask, graphs):
        encoded = super().encode_tokens(tokens, padding_mask)
        if len(graphs) != len(tokens):
            raise ValueError("Graph/token batch mismatch")
        unique = {}
        order = []
        for row, graph in enumerate(graphs):
            key = (graph["source"], graph["trajectory_id"])
            count = int((~padding_mask[row]).sum())
            if count != len(graph["ref_pos"]) or not torch.equal(tokens[row, :count], graph["h0"]):
                raise ValueError(f"Frozen h0 or node-order mismatch: {key}")
            if key not in unique:
                unique[key] = graph
            order.append(key)
        offsets = {}
        pos, h0, receiver, neighbor, edge_attr = [], [], [], [], []
        for key, graph in unique.items():
            offset = sum(len(x) for x in pos)
            offsets[key] = (offset, offset + len(graph["ref_pos"]))
            pos.append(graph["ref_pos"])
            h0.append(graph["h0"])
            receiver.append(graph["receiver"] + offset)
            neighbor.append(graph["neighbor"] + offset)
            edge_attr.append(graph["edge_attr"])
        residual = self.graph_context(torch.cat(pos), torch.cat(h0),
                                      torch.cat(receiver), torch.cat(neighbor),
                                      torch.cat(edge_attr))
        outputs = []
        for key in order:
            begin, end = offsets[key]
            outputs.append(torch.nn.functional.pad(residual[begin:end],
                                                    (0, 0, 0, len(tokens[0])-(end-begin))))
        return encoded + torch.stack(outputs)
