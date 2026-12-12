#!/usr/bin/env python3
"""Matched 40/source ordinary-loss AE, with the original 20/source AE as control."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch

from lss.dynamics.experiment import run_latent_experiment, seed_everything
from train import config, dump, fit_uniform, sha


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OLD = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
TRAIN = [*range(20), *range(40, 60)]
VALIDATION = list(range(20, 40))
SOURCES = ("node_low", "stiffness_low")


def main() -> None:
    torch.set_num_threads(8)
    seed_everything(123)
    manifest = json.loads((OLD / "data_manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["cached_prefix_frames"] == 500
    OUT.mkdir(parents=True, exist_ok=False)
    mixture = []
    for name in SOURCES:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        mixture.append({
            "name": name, "label": name, "path": entry["cache_path"],
            "train_count": len(TRAIN), "val_count": len(VALIDATION),
            "split_indices": {"train": TRAIN, "val": VALIDATION, "test": []},
        })
    source = {
        "name": "joint_low_count40", "label": "joint_low_count40",
        "path": mixture[0]["path"], "dataset_name": "joint_low_count40",
        "source_name": "joint_low_count40", "dataset_mixture": mixture,
        "coordinate_normalization": "position_normalization",
    }
    cfg = config(OUT, 123)
    assert cfg["ae_config"]["max_epochs"] == 1 and cfg["ae_config"]["patience"] == 1
    assert cfg["ae_config"]["pratio_eval_every"] == 0
    dump(OUT / "recipe.json", {
        "question": "Does 40 rather than 20 trajectories per low-T family improve held-out node early bend?",
        "source": source, "config": cfg, "seed": 123, "job_id": os.environ["PBS_JOBID"],
        "training_ids": TRAIN, "validation_ids": VALIDATION,
        "readout_fit_ids": list(range(60, 80)), "evaluation_ids": list(range(80, 120)),
        "final_test_used": False, "data_manifest_sha256": sha(OLD / "data_manifest.json"),
        "warmup_epochs": 1, "uniform_max_epochs": 60, "uniform_patience": 12,
        "selection": "minimum mean source normalized position MSE on validation IDs20-39",
    })
    result = run_latent_experiment(source, cfg, device="cpu")
    exposure = []
    for split, simulations, ids in (("train", result["train_data"], TRAIN), ("validation", result["val_data"], VALIDATION)):
        for name in SOURCES:
            subset = [sim for sim in simulations if str(sim[0].source_name) == name]
            assert [int(sim[0].source_sim_id) for sim in subset] == ids
            assert all(len(sim) == 500 and int(sim[499].time) == 99800 for sim in subset)
            exposure.extend({"split": split, "source": name, "trajectory_id": int(sim[0].source_sim_id), "frames": 500} for sim in subset)
    pd.DataFrame(exposure).to_csv(OUT / "exposure.csv", index=False)
    result["ae_history"].to_csv(OUT / "ae_warmup_history.csv", index=False)
    digest = fit_uniform(result, OUT, 60)
    del result
    gc.collect()
    dump(OUT / "completed.json", {"status": "completed", "ae_sha256": digest, "job_id": os.environ["PBS_JOBID"]})


if __name__ == "__main__":
    main()
