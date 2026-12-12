"""Targeted deterministic architecture and physical-inversion checks."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
import run as E
from history_graph_propagator import RollingHistoryGraphPropagator
from scoring import score_physical_paths

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])


def main():
    torch.manual_seed(123)
    window = torch.randn(2, 3, 2)
    context = torch.randn(2, 16)
    tokens = torch.randn(2, 5, 16)
    mask = torch.tensor([[False, False, False, True, True],
                         [False, False, False, False, False]])
    model = RollingHistoryGraphPropagator(attention=True).eval()
    with torch.no_grad():
        output = model(window, context, encoded_tokens=model.encode_tokens(tokens, mask), padding_mask=mask)
        altered = tokens.clone()
        altered[0, 3:] = 10000 * torch.randn_like(altered[0, 3:])
        changed_padding = model(window, context,
                                encoded_tokens=model.encode_tokens(altered, mask), padding_mask=mask)
        assert torch.allclose(output, changed_padding, atol=1e-6, rtol=0)
        perm = torch.tensor([2, 0, 4, 1, 3])
        reordered = model(window, context,
                          encoded_tokens=model.encode_tokens(tokens[:, perm], mask[:, perm]),
                          padding_mask=mask[:, perm])
        assert torch.allclose(output, reordered, atol=1e-6, rtol=0)
        try:
            model(window[:, :2], context, encoded_tokens=model.encode_tokens(tokens, mask), padding_mask=mask)
        except ValueError:
            pass
        else:
            raise AssertionError("history length 2 unexpectedly accepted")
        context_model = RollingHistoryGraphPropagator(attention=False).eval()
        assert context_model(window, context).shape == (2, 2)
        synthetic = [{"z": torch.randn(500, 2), "context": context[0], "h0": tokens[0, :3]}]
        before_window, before_target, _, _, _ = E.make_batch(synthetic, [(0, 2)], attention=False, train=True)
        synthetic[0]["z"][3:] += 1000
        after_window, after_target, _, _, _ = E.make_batch(synthetic, [(0, 2)], attention=False, train=True)
        assert torch.equal(before_window, after_window)
        assert not torch.equal(before_target, after_target)
        stats = {"z_mean": torch.zeros(2), "z_std": torch.ones(2),
                 "dz_mean": torch.zeros(2), "dz_std": torch.ones(2),
                 "context_mean": torch.zeros(16), "context_std": torch.ones(16)}
        before_step = E.step(context_model, before_window, context[:1], stats, None, None)
        after_step = E.step(context_model, after_window, context[:1], stats, None, None)
        assert torch.equal(before_step, after_step)
    val = torch.load(ROOT / "notebooks/results/mixed200_reduced_coverage_terminal/expanded_ae_prop60_terminal/cache/validation.pt",
                     map_location="cpu", weights_only=False)
    assert len(val) == 40
    paths = []
    for item in val:
        record = item["record"]
        truth = M.physical_truth(record)
        inversion = M.physical_xy(record, record["positions"])
        assert np.array_equal(truth[1:], inversion[1:])
        assert np.max(abs(truth[0] - inversion[0])) < 2e-5
        paths.append((record, truth, truth.copy()))
    rows, summary = score_physical_paths(paths, (100, 150, 200))
    assert len(rows) == 40 * 3
    h200 = summary[summary.horizon.eq(200)]
    assert len(h200) == 2 and (h200.valid == 20).all()
    assert np.allclose(h200.p_ratio_r2, 1.0, rtol=0, atol=1e-12)
    former_development = pd.read_csv(ROOT / "notebooks/results/mixed200_reduced_ae_expansion/expanded60_terminal/latent/development/per_network_prefix.csv")
    added = former_development[former_development.horizon.eq(200) &
                               former_development.trajectory_id.between(80, 99)]
    assert len(added) == 40
    for source in E.SOURCES:
        part = added[added.source.eq(source)]
        assert len(part) == 20 and part.true_valid.all()
    print(json.dumps({"status": "passed", "padding_invariant": True,
                      "node_permutation_invariant": True, "history_length_checked": True,
                      "future_target_independent_window_and_step": True,
                      "inverse_physical_coordinate_parity": True,
                      "validation_h200_gt_valid_existing_60_79": {r.source: int(r.valid) for _, r in h200.iterrows()},
                      "validation_h200_gt_valid_existing_80_99": {s: 20 for s in E.SOURCES},
                      "validation_h200_gt_valid_combined_60_99": {s: 40 for s in E.SOURCES}},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
