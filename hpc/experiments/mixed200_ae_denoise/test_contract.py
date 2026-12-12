"""Focused target-window and nonpersistent edge-normalization roundtrip checks."""
from __future__ import annotations

import types
import unittest

import torch

from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from run import target_cache


class AEContractTest(unittest.TestCase):
    def test_local_mean_stays_inside_training_prefix(self) -> None:
        sim = [types.SimpleNamespace(x=torch.tensor([[float(t) / 1000, 0.0],
                                                     [1.0 + float(t) / 1000, 1.0]])) for t in range(500)]
        raw = target_cache([sim], "raw", 200)[0]
        smooth = target_cache([sim], "local_mean9", 200)[0]
        self.assertEqual(tuple(smooth.shape), (201, 2, 2))
        self.assertTrue(torch.equal(smooth[0], torch.zeros_like(smooth[0])))
        self.assertTrue(torch.allclose(smooth[200], raw[196:201].mean(0)))
        self.assertTrue(torch.allclose(smooth[100], raw[96:105].mean(0)))
        raw_long = target_cache([sim], "raw", 499)[0]
        smooth_long = target_cache([sim], "local_mean9", 499)[0]
        self.assertTrue(torch.allclose(smooth_long[499], raw_long[495:500].mean(0)))

    def test_checkpoint_reload_restores_nonpersistent_edge_offsets(self) -> None:
        torch.manual_seed(123)
        stats = {"edge_mean": torch.tensor([[.1, -.2, .3, .4]]),
                 "edge_std": torch.tensor([[1.1, 1.2, 1.3, 1.4]]),
                 "ref_edge_mean": torch.tensor([[.2, .3, -.1, .5]]),
                 "ref_edge_std": torch.tensor([[.9, 1.0, 1.1, 1.2]])}
        def construct():
            model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
                reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
            model.edge_mode = "compact_stored"
            model.set_edge_normalization(stats["edge_mean"], stats["edge_std"],
                                         stats["ref_edge_mean"], stats["ref_edge_std"])
            model.eval()
            return model
        trained = construct()
        loaded = construct()
        loaded.load_state_dict(trained.state_dict())
        self.assertTrue(torch.allclose(loaded.edge_reverse_offset,
                                      (-2 * stats["edge_mean"] / stats["edge_std"]).reshape(-1)))
        self.assertTrue(torch.allclose(loaded.ref_edge_reverse_offset,
                                      (-2 * stats["ref_edge_mean"] / stats["ref_edge_std"]).reshape(-1)))
        node = torch.randn(5, 2)
        ref = torch.randn(5, 2)
        edge = torch.randn(4, 4)
        ref_edge = torch.randn(4, 4)
        index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        batch = torch.zeros(5, dtype=torch.long)
        with torch.no_grad():
            a = trained(node, ref, edge, ref_edge, index, batch)[0]
            b = loaded(node, ref, edge, ref_edge, index, batch)[0]
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
