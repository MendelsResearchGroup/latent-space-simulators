"""Three learning-rate arms of the frozen reduced-temperature raw 2D AE."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
from pathlib import Path

import pandas as pd
import torch

from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from lss.dynamics.experiment import seed_everything

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_ae_tuning"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def learning_rate(arm: dict, step: int, steps_per_epoch: int) -> float:
    if arm["schedule"] == "constant":
        return arm["learning_rate"]
    assert arm["schedule"] == "linear_step_ramp"
    ramp_steps = arm["warmup_epochs"] * steps_per_epoch
    fraction = min(step - 1, ramp_steps - 1) / (ramp_steps - 1)
    return arm["start_learning_rate"] + fraction * (arm["end_learning_rate"] - arm["start_learning_rate"])


def train(base, arm_name: str, arm: dict, manifest: dict, split: dict, folder: Path) -> None:
    seed_everything(123)
    train_sims, val_sims = base.load_partition(manifest, split, 499)
    norm = base.raw_normalizers(train_sims, 499)
    train_raw = base.target_cache(train_sims, "raw", 499)
    val_raw = base.target_cache(val_sims, "raw", 499)
    val_smooth = base.target_cache(val_sims, "local_mean9", 499)
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                                 norm["ref_edge_mean"], norm["ref_edge_std"])
    model.edge_mode = "compact_stored"
    optimizer = torch.optim.Adam(model.parameters(), lr=arm.get("learning_rate", arm.get("start_learning_rate")),
                                 weight_decay=1e-5)
    rows = [(i, t) for i in range(len(train_sims)) for t in range(500)]
    steps_per_epoch = (len(rows) + 31) // 32
    assert len(train_sims) == 40 and steps_per_epoch == 625
    history, step, best_score = [], 0, float("inf")
    for epoch in range(61):
        random.shuffle(rows)
        model.train()
        total = 0.0
        first_lr = last_lr = None
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            step += 1
            lr = learning_rate(arm, step, steps_per_epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if first_lr is None:
                first_lr = lr
            last_lr = lr
            loss = base.objective(model, norm, train_sims, train_raw, part, target="raw")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(part)
        metrics = base.validation(model, norm, val_sims, val_raw, val_smooth)
        score = metrics["val_raw"]
        history.append({"epoch": epoch, "phase": "lr_ramp" if arm_name == "ramp5" and epoch < 5 else "uniform",
                        "optimizer_steps": step, "lr_first": first_lr, "lr_last": last_lr,
                        "train_loss": total / len(rows), **metrics})
        pd.DataFrame(history).to_csv(folder / "ae_history.csv", index=False)
        print(arm_name, epoch, score, first_lr, last_lr, flush=True)
        if score < best_score - 1e-8:
            best_score, best_epoch = score, epoch
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                "normalizers": {key: value.cpu() for key, value in norm.items()},
                "latent_dim": 2, "target": "raw", "seed": 123,
                "selected_epoch": best_epoch, "selected_validation_loss": best_score,
                "training_last_frame": 499, "source": base.source_spec(manifest, split),
                "arm": arm_name, "learning_rate_schedule": arm}, folder / "ae.pt")
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "final_epoch": 60,
                "selected_epoch": best_epoch, "training_last_frame": 499,
                "target": "raw", "latent_dim": 2, "arm": arm_name}, folder / "ae_final.pt")
    base.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_loss": best_score,
        "optimizer_steps": step, "checkpoint_sha256": sha(folder / "ae.pt"),
        "final_diagnostic_sha256": sha(folder / "ae_final.pt"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def main(arm_name: str) -> None:
    assert arm_name in PROTOCOL["arms"]
    base_path = ROOT / PROTOCOL["base_frozen_code"]
    assert sha(base_path / "run.py") == PROTOCOL["base_run_sha256"]
    assert sha(base_path / "manifest.json") == PROTOCOL["base_manifest_sha256"]
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest_path, split_path = ROOT / PROTOCOL["data_manifest"], ROOT / PROTOCOL["split"]
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert split["sources"] == PROTOCOL["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    base = imported("frozen_reduced_tuning_base", base_path / "run.py")
    arm = PROTOCOL["arms"][arm_name]
    folder = OUT / arm_name
    folder.mkdir(exist_ok=False)
    base.dump(folder / "recipe.json", {"protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "manifest_sha256": sha(manifest_path), "split_sha256": sha(split_path),
        "base_run_sha256": sha(base_path / "run.py"), "arm": arm_name,
        "learning_rate_schedule": arm, "dimension": 2, "target": "raw",
        "training_last_frame": 499, "seed": 123, "job_id": os.environ.get("PBS_JOBID"),
        "train_ids": split["train_ids_by_count"]["20"],
        "validation_ids": split["validation_ids"], "development_ids": split["development_ids"],
        "response_used_for_training_or_selection": False})
    train(base, arm_name, arm, manifest, split, folder)
    base.evaluate(2, "raw", 499, manifest, split, folder)
    grouping = imported("frozen_reduced_t_grouping", ROOT / PROTOCOL["grouping_frozen_code"] / "run.py")
    grouping.grouped_metrics(folder, manifest, split, base)
    completion = json.loads((folder / "completed.json").read_text())
    completion["temperature_groups_completed"] = True
    base.dump(folder / "completed.json", completion)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(PROTOCOL["arms"]), required=True)
    main(parser.parse_args().arm)
