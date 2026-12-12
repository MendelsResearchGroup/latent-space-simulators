#!/usr/bin/env python3
"""Matched ordinary-loss AE for 60 or 80 low-T trajectories per family."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch

from lss.dynamics.experiment import run_latent_experiment, seed_everything
from train import config, dump, fit_uniform, sha

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
STUDY = ROOT / "notebooks/results/mini_temperature200_bend_scaling"
DATA = STUDY / "count100_data/data_manifest.json"
SOURCES = ("node_low", "stiffness_low")
VAL = list(range(20, 40))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True, choices=(60, 80))
    args = parser.parse_args()
    count = args.count
    train_ids = [*range(20), *range(40, 60), *range(120, 80 + count)]
    assert len(train_ids) == count and len(set(train_ids)) == count
    assert set(train_ids).isdisjoint(VAL + list(range(60, 120)) + list(range(180, 200)))
    torch.set_num_threads(8)
    seed_everything(123)
    manifest = json.loads(DATA.read_text())
    assert manifest["status"] == "complete" and manifest["cached_prefix_frames"] == 500
    assert manifest["cached_ids"] == [0, 179] and manifest["reserved_ids_not_cached"] == [180, 199]
    assert manifest["prior_final_test_reassigned_to_training_ids"] == list(range(120, 180))
    out = STUDY / f"count{count}_seed123"
    out.mkdir(parents=True, exist_ok=False)
    mixture = []
    for name in SOURCES:
        entry = manifest["datasets"][name]
        assert len(entry["records"]) == 180
        assert [int(row["source_index"]) for row in entry["records"]] == list(range(180))
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        mixture.append({"name": name, "label": name, "path": entry["cache_path"],
                        "train_count": count, "val_count": 20,
                        "split_indices": {"train": train_ids, "val": VAL, "test": []}})
    source = {"name": f"joint_low_count{count}", "label": f"joint_low_count{count}",
              "path": mixture[0]["path"], "dataset_name": f"joint_low_count{count}",
              "source_name": f"joint_low_count{count}", "dataset_mixture": mixture,
              "coordinate_normalization": "position_normalization"}
    cfg = config(out, 123)
    assert cfg["ae_config"]["max_epochs"] == cfg["ae_config"]["patience"] == 1
    assert cfg["ae_config"]["pratio_eval_every"] == 0
    dump(out / "recipe.json", {
        "question": f"Does {count} rather than 20/40 training trajectories per low-T family improve held-out physical-to-latent early bends?",
        "source": source, "config": cfg, "seed": 123, "job_id": os.environ["PBS_JOBID"],
        "training_ids": train_ids, "validation_ids": VAL, "readout_fit_ids": list(range(60, 80)),
        "evaluation_ids": list(range(80, 120)), "final_test_ids": list(range(180, 200)),
        "final_test_used": False, "prior_final_test_reassigned_to_training_ids": list(range(120, 80 + count)),
        "authorization": "user approved prior reserve reassignment on 2026-09-28",
        "data_manifest_sha256": sha(DATA), "warmup_epochs": 1, "uniform_max_epochs": 60,
        "uniform_patience": 12,
        "selection": "minimum source-mean normalized position MSE on validation IDs20-39; no response labels"})
    result = run_latent_experiment(source, cfg, device="cpu")
    exposure = []
    for split, sims, ids in (("train", result["train_data"], train_ids),
                             ("validation", result["val_data"], VAL)):
        for name in SOURCES:
            subset = [sim for sim in sims if str(sim[0].source_name) == name]
            assert [int(sim[0].source_sim_id) for sim in subset] == ids
            assert all(len(sim) == 500 and int(sim[499].time) == 99800 for sim in subset)
            exposure.extend({"split": split, "source": name,
                             "trajectory_id": int(sim[0].source_sim_id), "frames": 500} for sim in subset)
    pd.DataFrame(exposure).to_csv(out / "exposure.csv", index=False)
    result["ae_history"].to_csv(out / "ae_warmup_history.csv", index=False)
    digest = fit_uniform(result, out, 60)
    del result
    gc.collect()
    dump(out / "completed.json", {"status": "completed", "ae_sha256": digest,
                                  "job_id": os.environ["PBS_JOBID"], "data_manifest_sha256": sha(DATA)})


if __name__ == "__main__":
    main()
