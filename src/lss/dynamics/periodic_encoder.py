"""A reference encoder independent of node coordinates in the periodic cell."""
import torch.nn.functional as F
from .autoencoder import NodeDeltaMessagePassingReference16AutoEncoder


class PeriodicReferenceAE(NodeDeltaMessagePassingReference16AutoEncoder):
    """Split the reference projection into an edge term and a decoder-only position term.

    Geometry is supplied as minimum-image vectors, lengths and stiffnesses.
    The encoder and latent propagator see only the edge term. The decoder
    still knows where each node sits relative to the loading origin.
    """

    def encode_reference_graph(self, ref_pos, ref_edge_attr, edge_index):
        local = self.aggregate_edges(ref_edge_attr, edge_index, len(ref_pos), projection=self.ref_edge_in)
        return F.linear(local, self.ref_node_in.weight[:, self.pos_dim:], self.ref_node_in.bias)

    def decoder_context(self, reference, ref_pos):
        return reference + F.linear(ref_pos, self.ref_node_in.weight[:, :self.pos_dim])

    def encode(self, delta_pos, ref_pos, edge_attr, ref_edge_attr, edge_index, batch):
        h = self.encode_reference_graph(ref_pos, ref_edge_attr, edge_index)
        z = self.encode_latent(delta_pos, h, edge_attr, edge_index, batch)
        return z, self.decoder_context(h, ref_pos)
