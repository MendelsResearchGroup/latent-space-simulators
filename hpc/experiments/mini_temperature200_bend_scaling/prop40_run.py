#!/usr/bin/env python3
"""Fit the canonical 500-frame delta propagator on the frozen count-40 AE."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import torch

from lss.dynamics.experiment import run_latent_experiment, seed_everything
from train import propagator_config, sha, dump

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
AE = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_propagator_seed123"
DATA = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"


def main() -> None:
    torch.set_num_threads(8)
    ae_recipe = json.loads((AE / "recipe.json").read_text())
    ae_complete = json.loads((AE / "completed.json").read_text())
    ae_hash = sha(AE / "ae.pt")
    assert ae_complete["status"] == "completed" and ae_hash == ae_complete["ae_sha256"]
    assert ae_recipe["seed"] == 123 and ae_recipe["training_ids"] == [*range(20), *range(40, 60)]
    assert ae_recipe["validation_ids"] == list(range(20, 40))
    assert ae_recipe["readout_fit_ids"] == list(range(60, 80))
    assert ae_recipe["evaluation_ids"] == list(range(80, 120))
    assert ae_recipe["data_manifest_sha256"] == sha(DATA)
    assert ae_recipe["final_test_used"] is False
    cfg = propagator_config(ae_recipe["config"], AE, False)
    cfg["cache_path"] = str(OUT / "propagator.pt")
    assert cfg["pretrained_ae_cache_path"] == str(AE / "ae.pt")
    assert cfg["pretrained_ae_skip_stat_fitting"] is True
    assert cfg["propagator_model"] == "delta_mlp" and cfg["propagator_objective"] == "one_step"
    assert cfg["propagator_checkpoint_metric"] == "val_loss" and cfg["propagator_rollout_eval_every_epoch"] is False
    assert cfg["dyn_max_train_transitions_per_sim"] == cfg["dyn_max_val_transitions_per_sim"] == 499
    OUT.mkdir(parents=True, exist_ok=False)
    dump(OUT / "propagator_recipe.json", {
        "question": "Does the frozen count-40 AE support autonomous first-50-frame response prediction?",
        "config": cfg, "source": ae_recipe["source"], "seed": 123,
        "training_ids": ae_recipe["training_ids"], "validation_ids": ae_recipe["validation_ids"],
        "readout_fit_ids": ae_recipe["readout_fit_ids"], "evaluation_ids": ae_recipe["evaluation_ids"],
        "final_test_ids": list(range(180, 200)), "final_test_used": False,
        "evaluation_frames": list(range(1, 51)), "ae_sha256": ae_hash,
        "ae_recipe_sha256": sha(AE / "recipe.json"), "data_manifest_sha256": sha(DATA),
        "job_id": os.environ["PBS_JOBID"], "code_snapshot": os.environ["LSS_CODE_ROOT"],
        "selection": "one-step latent delta validation loss; no response labels",
    })
    seed_everything(123)
    result = run_latent_experiment(ae_recipe["source"], cfg, device="cpu")
    assert sha(AE / "ae.pt") == ae_hash, "Frozen AE changed during propagator fit"
    ae_bundle = torch.load(AE / "ae.pt", map_location="cpu", weights_only=False)
    assert all(torch.equal(tensor.cpu(), ae_bundle["ae_state_dict"][key].cpu())
               for key, tensor in result["ae"].state_dict().items())
    pd.DataFrame(result["dyn_history"]).to_csv(OUT / "propagator_history.csv", index=False)
    dump(OUT / "fit_completed.json", {
        "status": "completed", "job_id": os.environ["PBS_JOBID"],
        "ae_sha256": ae_hash, "ae_unchanged": True,
        "propagator_sha256": sha(OUT / "propagator.pt"),
    })


if __name__ == "__main__":
    main()
