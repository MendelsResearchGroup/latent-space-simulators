#!/usr/bin/env python3
"""Frozen ordinary-loss seed123 AE with 100 trajectories per low-T family."""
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
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count100_seed123"
DATA = OUT.parent / "count100_data"
SOURCES = {"node_low": "mini_node_optimized_200_500", "stiffness_low": "mini_stiff_optimized_200_1500"}
TRAIN = [*range(20), *range(40, 60), *range(120, 180)]
VAL = list(range(20, 40))
META = ROOT.parent / "MetaForge/results/mini_temperature_200_1500frames/low"


def prepare():
    original = json.loads((BASE / "data_manifest.json").read_text())
    assert original["status"] == "complete" and original["cached_prefix_frames"] == 500
    DATA.mkdir(parents=True, exist_ok=False)
    datasets = {}
    for name, folder in SOURCES.items():
        prior = original["datasets"][name]
        old_path = Path(prior["cache_path"])
        assert sha(old_path) == prior["cache_sha256"]
        meta_path = META / folder / "manifest.json"
        meta = json.loads(meta_path.read_text())
        assert sha(meta_path) == prior["manifest_sha256"]
        assert meta["status"] == "complete" and meta["source_trajectory_count"] == 200
        assert meta["frames_per_trajectory"] == 1500 and meta["md_steps_between_frames"] == 200
        trajectories = torch.load(old_path, map_location="cpu", weights_only=False)
        assert len(trajectories) == 120
        assert [int(sim[0].source_sim_id) for sim in trajectories] == list(range(120))
        records = list(prior["records"])
        for identity in range(120, 180):
            record = meta["records"][identity]
            path = Path(record["trajectory"])
            assert int(record["source_index"]) == identity and path.stem == f"network_{identity:05d}"
            actual = sha(path)
            assert actual == record["sha256"]
            sim = torch.load(path, map_location="cpu", weights_only=False)
            assert len(sim) == 1500
            prefix = sim[:500]
            assert all(int(graph.time) == 200 * frame for frame, graph in enumerate(prefix))
            for graph in prefix:
                graph.source_sim_id = identity
            trajectories.append(prefix)
            records.append({"source_index": identity, "source_chunk": record["source_chunk"],
                            "temperature_K": record["temperature_K"], "thermal_seed": record["thermal_seed"],
                            "trajectory_path": str(path), "trajectory_sha256": actual})
            del sim
            if identity % 10 == 9:
                print(f"cached {name} through {identity}", flush=True)
        cache = DATA / f"{name}_ids000_179_frames000_499.pt"
        torch.save(trajectories, cache)
        datasets[name] = {"cache_path": str(cache), "cache_sha256": sha(cache), "cache_bytes": cache.stat().st_size,
                          "metaforge_manifest_path": str(meta_path), "metaforge_manifest_sha256": sha(meta_path),
                          "records": records}
        del trajectories
        gc.collect()
    manifest = {"status": "complete", "cached_prefix_frames": 500, "saved_md_step_stride": 200,
                "cached_ids": [0, 179], "reserved_ids_not_cached": [180, 199],
                "prior_final_test_reassigned_to_training_ids": list(range(120, 180)),
                "authorization": "user approved reassignment on 2026-09-28",
                "split": {"training": TRAIN, "validation": VAL, "readout_calibration": list(range(60, 80)),
                          "evaluation": list(range(80, 120)), "final_untouched": list(range(180, 200))},
                "prior_data_manifest_sha256": sha(BASE / "data_manifest.json"), "datasets": datasets,
                "job_id": os.environ["PBS_JOBID"]}
    dump(DATA / "data_manifest.json", manifest)
    return manifest


def main():
    torch.set_num_threads(8)
    seed_everything(123)
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = prepare()
    mixture = []
    for name in SOURCES:
        entry = manifest["datasets"][name]
        mixture.append({"name": name, "label": name, "path": entry["cache_path"],
                        "train_count": 100, "val_count": 20,
                        "split_indices": {"train": TRAIN, "val": VAL, "test": []}})
    source = {"name": "joint_low_count100", "label": "joint_low_count100", "path": mixture[0]["path"],
              "dataset_name": "joint_low_count100", "source_name": "joint_low_count100",
              "dataset_mixture": mixture, "coordinate_normalization": "position_normalization"}
    cfg = config(OUT, 123)
    assert cfg["ae_config"]["max_epochs"] == cfg["ae_config"]["patience"] == 1
    assert cfg["ae_config"]["pratio_eval_every"] == 0
    dump(OUT / "recipe.json", {
        "question": "Does 100 rather than 20/40 training trajectories per low-T family improve held-out physical-to-latent early bends?",
        "source": source, "config": cfg, "seed": 123, "job_id": os.environ["PBS_JOBID"],
        "training_ids": TRAIN, "validation_ids": VAL, "readout_fit_ids": list(range(60, 80)),
        "evaluation_ids": list(range(80, 120)), "final_test_ids": list(range(180, 200)), "final_test_used": False,
        "prior_final_test_reassigned_to_training_ids": list(range(120, 180)),
        "authorization": "user approved reassignment on 2026-09-28",
        "data_manifest_sha256": sha(DATA / "data_manifest.json"), "warmup_epochs": 1,
        "uniform_max_epochs": 60, "uniform_patience": 12,
        "selection": "minimum source-mean normalized position MSE on validation IDs20-39; no response labels"})
    result = run_latent_experiment(source, cfg, device="cpu")
    exposure = []
    for split, simulations, ids in (("train", result["train_data"], TRAIN), ("validation", result["val_data"], VAL)):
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
    dump(OUT / "completed.json", {"status": "completed", "ae_sha256": digest,
                                  "job_id": os.environ["PBS_JOBID"], "data_manifest_sha256": sha(DATA / "data_manifest.json")})


if __name__ == "__main__":
    main()
