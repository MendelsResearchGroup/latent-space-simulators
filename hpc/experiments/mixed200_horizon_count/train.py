"""Fit one predeclared mixed-T count/horizon cell using the frozen 500-frame recipe."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch

import base_train
from lss.dynamics.experiment import run_latent_experiment, seed_everything
from lss.dynamics.simulation import make_frame_index, make_transition_index


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OUT = ROOT / "notebooks/results/mixed200_horizon_count"
CODE = Path(__file__).resolve().parent
BASELINE = CODE / "baseline_recipe"


def task_tag(count: int, horizon: int, latent_dim: int, seed: int) -> str:
    return f"n{count}_h{horizon}_d{latent_dim}_s{seed}"


def source_spec(manifest: dict, split: dict, count: int) -> dict:
    sources = []
    for name in split["sources"]:
        sources.append({
            "name": name, "label": name, "path": manifest["datasets"][name]["cache_path"],
            "train_count": count, "val_count": len(split["validation_ids"]),
            "split_indices": {
                "train": split["train_ids_by_count"][str(count)],
                "val": split["validation_ids"], "test": [],
            },
        })
    return {
        "name": "mixed200_horizon_count", "label": "mixed200_horizon_count",
        "path": sources[0]["path"], "dataset_name": "mixed200_horizon_count",
        "source_name": "mixed200_horizon_count", "dataset_mixture": sources,
        "coordinate_normalization": "position_normalization",
    }


def configs(out: Path, horizon: int, latent_dim: int, seed: int) -> tuple[dict, dict]:
    ae = json.loads((BASELINE / "recipe.json").read_text())["config"]
    ae["ae_config"].update(latent_dim=latent_dim, max_train_frames_per_sim=horizon + 1,
                           max_val_frames_per_sim=horizon + 1)
    ae.update(cache_path=str(out / "ae.pt"), model_seed=seed, should_train_propagator=False,
              should_rollout=False, force_train=True)
    dyn = json.loads((BASELINE / "propagator_recipe.json").read_text())["config"]
    dyn["ae_config"].update(latent_dim=latent_dim, max_train_frames_per_sim=horizon + 1,
                            max_val_frames_per_sim=horizon + 1)
    dyn.update(cache_path=str(out / "propagator.pt"), pretrained_ae_cache_path=str(out / "ae.pt"),
               model_seed=seed, force_train=True, should_rollout=False,
               should_train_propagator=True, dyn_max_train_transitions_per_sim=horizon,
               dyn_max_val_transitions_per_sim=horizon, rollout_steps_grid=[horizon],
               rollout_eval_splits=[])
    assert ae["ae_config"]["model"] == "message_passing_reference16"
    assert ae["ae_config"]["latent_tokens"] == 32 and ae["ae_config"]["hidden_size"] == 96
    assert ae["ae_config"]["message_passing_steps"] == 2
    assert ae["ae_config"]["pratio_eval_every"] == 0
    assert dyn["propagator_model"] == "delta_mlp" and dyn["propagator_objective"] == "one_step"
    assert dyn["propagator_context_include_temperature"] is False
    assert dyn["propagator_context_include_source_id"] is False
    assert dyn["physics_loss_enabled"] is False and dyn["propagator_position_loss_weight"] == 0
    assert dyn["pretrained_ae_skip_stat_fitting"] is True
    assert ae["ae_config"] == dyn["ae_config"]
    return ae, dyn


def fit(count: int, horizon: int, latent_dim: int, seed: int) -> None:
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert count in protocol["split"]["train_counts_per_source"]
    assert horizon in protocol["training_last_frames_inclusive"]
    assert (latent_dim, seed) == (2, 123) or (count, horizon) == (20, 100) and (latent_dim, seed) in ((2, 456), (2, 786), (4, 123))
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest_path, split_path = OUT / "data_manifest.json", OUT / "split.json"
    manifest = json.loads(manifest_path.read_text())
    split = json.loads(split_path.read_text())
    assert manifest["status"] == "complete" and manifest["cached_prefix_frames"] == 500
    assert split["sources"] == protocol["sources"]
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert base_train.sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    source = source_spec(manifest, split, count)
    out = OUT / task_tag(count, horizon, latent_dim, seed)
    out.mkdir(exist_ok=False)
    ae_config, dyn_config = configs(out, horizon, latent_dim, seed)
    base_train.dump(out / "recipe.json", {
        "source": source, "config": ae_config, "count": count, "training_last_frame": horizon,
        "latent_dim": latent_dim, "seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": base_train.sha(CODE / "protocol.json"),
        "split_sha256": base_train.sha(split_path), "data_manifest_sha256": base_train.sha(manifest_path),
        "response_used_for_training_or_selection": False,
    })
    seed_everything(seed)
    result = run_latent_experiment(source, ae_config, device="cpu")
    for partition, simulations, ids in (
        ("train", result["train_data"], split["train_ids_by_count"][str(count)]),
        ("validation", result["val_data"], split["validation_ids"]),
    ):
        for name in split["sources"]:
            subset = [sim for sim in simulations if str(sim[0].source_name) == name]
            assert [int(sim[0].source_sim_id) for sim in subset] == ids, (partition, name)
            assert all(len(sim) == 500 for sim in subset)
            assert all(int(sim[frame].time) == 200 * frame for sim in subset for frame in range(horizon + 1))
    assert set(frame for _, frame in make_frame_index(result["train_data"], max_frames_per_sim=horizon + 1, include_last=True)) == set(range(horizon + 1))
    assert set((first, last) for _, first, last in make_transition_index(result["train_data"], max_frames_per_sim=horizon)) == set((f, f + 1) for f in range(horizon))
    exposure = [
        {"split": label, "source": str(sim[0].source_name), "trajectory_id": int(sim[0].source_sim_id),
         "first_frame": 0, "last_frame": horizon, "last_md_step": 200 * horizon}
        for label, sims in (("train", result["train_data"]), ("validation", result["val_data"]))
        for sim in sims
    ]
    pd.DataFrame(exposure).to_csv(out / "exposure.csv", index=False)
    result["ae_history"].to_csv(out / "ae_warmup_history.csv", index=False)
    base_train.TRAIN_FRAMES = horizon + 1
    ae_sha = base_train.fit_uniform(result, out, 60)
    base_train.dump(out / "ae_completed.json", {"status": "completed", "sha256": ae_sha})
    del result
    gc.collect()
    base_train.dump(out / "propagator_recipe.json", {"config": dyn_config, "ae_sha256": ae_sha})
    seed_everything(seed)
    result = run_latent_experiment(source, dyn_config, device="cpu")
    frozen = torch.load(out / "ae.pt", map_location="cpu", weights_only=False)
    assert all(torch.equal(value.cpu(), frozen["ae_state_dict"][key].cpu()) for key, value in result["ae"].state_dict().items())
    assert base_train.sha(out / "ae.pt") == ae_sha
    result["dyn_history"].to_csv(out / "propagator_history.csv", index=False)
    base_train.dump(out / "fit_completed.json", {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"), "ae_unchanged": True,
        "ae_sha256": ae_sha, "propagator_sha256": base_train.sha(out / "propagator.pt"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--latent-dim", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    fit(args.count, args.horizon, args.latent_dim, args.seed)
