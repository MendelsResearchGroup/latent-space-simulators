"""Bounded prelaunch checks: gradient rule and one archived physical rollout."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_prop_gradient_balance_v1 import run_v2 as G


def main():
    torch.set_num_threads(6)
    a = [torch.tensor([1., 0.])]
    b = [torch.tensor([-1., 1.])]
    mean, info = G.combine_gradients(a, b, "balanced_mean")
    if not info["conflict"] or not torch.allclose(mean[0], (a[0] + b[0]) / 2):
        raise ValueError("Balanced mean check failed")
    projected, _ = G.combine_gradients(a, b, "conflict_projection")
    expected = .5 * ((a[0] - (-1 / 2) * b[0]) + (b[0] - (-1) * a[0]))
    if not torch.allclose(projected[0], expected):
        raise ValueError("Symmetric projection check failed")
    if G.combine_gradients([None], [None], "balanced_mean")[0] != [None]:
        raise ValueError("Unused gradient handling failed")
    H, R, train, val, stats, ae, ae_norm, cache_sha = G.dependencies()
    R.seed_everything(123)
    model = R.RollingHistoryGraphPropagator(attention=True)
    examples = {source: [(i, 2) for i, r in enumerate(train) if r["source"] == source][:2]
                for source in G.SOURCES}
    gradients = {}
    for source in G.SOURCES:
        gradients[source], loss = G.source_gradient(H, R, model, train, examples[source], stats)
        if not np.isfinite(loss):
            raise ValueError("Training loss nonfinite")
    combined, _ = G.combine_gradients(gradients[G.SOURCES[0]], gradients[G.SOURCES[1]], "conflict_projection")
    if not all(bool(torch.isfinite(g).all()) for g in combined if g is not None):
        raise ValueError("Combined real gradient nonfinite")
    selected = G.ROOT / "notebooks/results/paper_latent_h8_v1/latent_s123"
    checkpoint = torch.load(selected / "best_response.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    epoch = checkpoint["epoch"]
    reference = pd.read_csv(selected / "validation" / f"epoch_{epoch:03d}" / "per_network.csv")
    parity = {}
    for source in G.SOURCES:
        record = next(r for r in val if r["source"] == source and r["trajectory_id"] == 60)
        paths = R.rollout_paths(model.eval(), [record], stats, ae, ae_norm)
        rows, _ = R.score_physical_paths(paths, (200,))
        old = reference[(reference.source == source) & (reference.trajectory_id == 60) &
                        (reference.horizon == 200)].iloc[0]
        fresh = rows.iloc[0]
        drift = abs(float(fresh.pred_p_ratio) - float(old.pred_p_ratio))
        truth_drift = abs(float(fresh.true_p_ratio) - float(old.true_p_ratio))
        if drift > 1e-6 or truth_drift > 1e-10:
            raise ValueError(f"Archived physical rollout parity failed: {source}: prediction {drift}, truth {truth_drift}")
        parity[source] = {"prediction_p_ratio_abs_drift": drift, "truth_p_ratio_abs_drift": truth_drift}
    G.OUT.mkdir(parents=True, exist_ok=True)
    G.dump(G.OUT / "prelaunch_check_v2.json", {"status": "passed", "archive_epoch": epoch,
        "archive_trajectory_id": 60, "horizon": 200, "parity": parity,
        "cache_receipt_sha256": cache_sha,
        "protocol_sha256": G.sha(G.CODE / "protocol.json"),
        "runner_sha256": G.sha(G.CODE / "run_v2.py")})
    print("prelaunch check passed", parity, flush=True)


if __name__ == "__main__":
    main()
