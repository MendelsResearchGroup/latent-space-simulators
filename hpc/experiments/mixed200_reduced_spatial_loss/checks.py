"""Focused graph-filter parity and one real full-rollout gradient/resource check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import run as R
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator


def matrix_check() -> dict:
    values = torch.tensor([[2., 4.], [6., 8.], [10., 12.], [14., 16.]])
    batch = torch.tensor([0, 0, 0, 1])
    edges = torch.tensor([[0, 1, 0], [1, 0, 1]])
    expected = torch.tensor([[4., 6.], [4., 6.], [10., 12.], [14., 16.]])
    original = R.undirected_graph_filter(edges, batch)(values)
    permuted = R.undirected_graph_filter(edges[:, [2, 0, 1]], batch)(values)
    assert torch.equal(original, expected)
    assert torch.equal(original, permuted)
    shifted = R.undirected_graph_filter(edges, batch)(values + 3)
    assert torch.equal(shifted, expected + 3)
    return {"status": "passed", "expected": expected.tolist(),
            "isolated_nodes": [2, 3], "duplicate_and_permutation_invariant": True,
            "constant_shift_preserved": True}


def real_check() -> dict:
    B = R.B
    torch.set_num_threads(8)
    B.M.seed_everything(123)
    _, _, _, train, _ = B.M.load_inputs()
    ae, norm = B.M.load_ae()
    ae.requires_grad_(False)
    bundle = torch.load(R.ROOT / R.PROTOCOL["baseline_prop"], map_location="cpu", weights_only=False)
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle["model_state_dict"], strict=True)
    B.train_batch = R.spatial_train_batch
    result = B.check_gradients(ae, prop, norm, bundle["stats"], train, False)
    assert result["peak_rss_kib"] < 16 * 1024 * 1024
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-batch", action="store_true")
    args = parser.parse_args()
    result = {"matrix": matrix_check()}
    if args.real_batch:
        result["real_batch"] = real_check()
    output = R.OUT / "prelaunch_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
