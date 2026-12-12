"""Bounded CPU compatibility check for AE3 cache and frozen H8 rollout."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from hpc.experiments.paper_spatial_jepa_2d_v1 import run as S


def main():
    S.verify_manifest()
    S.DEVICE = torch.device("cpu")
    S.J.DEVICE = S.DEVICE
    torch.set_num_threads(4)
    sims, hashes = S.J.load_raw(60, 60)
    ae, norm = S.J.warm_model()
    S.S.widen_node_input(ae)
    h0, edges = S.prepared(ae, norm, sims)
    with tempfile.TemporaryDirectory(prefix="spatial_stage2_") as temp:
        val = S.cache_latents(ae, norm, sims, h0, edges, 201, Path(temp), "validation")
        stats = S.train_stats(val)
        R = S.H.frozen_modules()
        model = R.RollingHistoryGraphPropagator(attention=True)
        diagnostic = S.prop_state_diagnostic(R, model, val, stats)
        paths = R.rollout_paths(model, val, stats, ae.cpu(), {k: v.cpu() for k, v in norm.items()})
        rows, summary = R.score_physical_paths(paths, S.HORIZONS)
        if len(paths) != 2 or any(len(p[2]) != 201 for p in paths):
            raise ValueError("Frozen H8 rollout path length changed")
        receipt = {"status": "passed", "scope": "CPU, validation ID60/source, warm AE3 flag0, 201 frames",
                   "raw_hashes": hashes, "latent_shapes": [list(v["z"].shape) for v in val],
                   "positions_shapes": [list(v["record"]["positions"].shape) for v in val],
                   "diagnostic": diagnostic, "rollout_paths": len(paths),
                   "scored_rows": len(rows), "source_horizon_rows": len(summary)}
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.J.dump(S.OUT / "stage2_compatibility_check.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
