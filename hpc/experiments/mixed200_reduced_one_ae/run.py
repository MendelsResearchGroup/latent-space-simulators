"""One-trajectory mixed-T AE fit and post-fit response association on new data."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.position_evaluation import _pref, physical
from lss.dynamics.training import encode_frame_latent

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_one_ae"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
BASE = ROOT / PROTOCOL["frozen_base"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def frozen_base():
    assert sha(BASE / "run.py") == PROTOCOL["frozen_base_run_sha256"]
    spec = importlib.util.spec_from_file_location("frozen_mixed200_ae", BASE / "run.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_spec(manifest: dict, train_ids: list[int], val_ids: list[int]) -> dict:
    mixture = [{"name": name, "label": name, "path": manifest["datasets"][name]["cache_path"],
                "train_count": len(train_ids), "val_count": len(val_ids),
                "split_indices": {"train": train_ids, "val": val_ids, "test": []}}
               for name in PROTOCOL["sources"]]
    return {"name": "mixed200_reduced_one_ae", "label": "mixed200_reduced_one_ae",
            "path": mixture[0]["path"], "dataset_name": "mixed200_reduced_one_ae",
            "source_name": "mixed200_reduced_one_ae", "coordinate_normalization": "position_normalization",
            "dataset_mixture": mixture}


def selected_data() -> tuple[dict, dict, dict]:
    manifest_path = ROOT / PROTOCOL["data_manifest"]
    split_path = ROOT / PROTOCOL["reference_split"]
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert manifest["status"] == "complete" and split["sources"] == PROTOCOL["sources"]
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120)) and split["reserved_final_ids_start"] == 120
    assert PROTOCOL["train_ids_per_source"] == [59]
    # The prespecified middle-temperature choice must be inside the existing
    # 20-ID pool; the choice is made from temperature metadata, never p-ratio.
    assert 59 in split["train_ids_by_count"]["20"]
    for name in PROTOCOL["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        assert float(entry["records"][59]["temperature_K"]) == 2.0
        assert entry["records"][59]["source_index"] == 59
    return manifest, split, {"data_manifest_sha256": sha(manifest_path),
                             "reference_split_sha256": sha(split_path)}


def fit(seed: int, manifest: dict, split: dict, base, folder: Path) -> dict:
    seed_everything(seed)
    train_ids = PROTOCOL["train_ids_per_source"]
    val_ids = split["validation_ids"]
    spec = source_spec(manifest, train_ids, val_ids)
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization", "edge_mode": "compact_stored"}
    train_sims, val_sims, _, _ = resolve_train_val_test(spec, params, split_seed=seed)
    for sims, ids in ((train_sims, train_ids), (val_sims, val_ids)):
        for name in PROTOCOL["sources"]:
            selected = [sim for sim in sims if str(sim[0].source_name) == name]
            assert [int(sim[0].source_sim_id) for sim in selected] == ids
            assert all(len(sim) == 500 and all(int(sim[t].time) == 200*t for t in range(500)) for sim in selected)
    norm = base.raw_normalizers(train_sims, 499)
    train_raw = base.target_cache(train_sims, "raw", 499)
    val_raw = base.target_cache(val_sims, "raw", 499)
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"], norm["ref_edge_mean"], norm["ref_edge_std"])
    model.edge_mode = "compact_stored"
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(2) for t in range(500)]
    history = []
    for epoch in range(61):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            loss = base.objective(model, norm, train_sims, train_raw, part, target="raw")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(part)
        metrics = base.validation(model, norm, val_sims, val_raw, val_raw)
        score = metrics["val_raw"]
        history.append({"epoch": epoch, "phase": "arm_target_warmup" if epoch == 0 else "uniform",
                        "train_loss": total/len(rows), **metrics})
        pd.DataFrame(history).to_csv(folder / "ae_history.csv", index=False)
        print(seed, epoch, score, flush=True)
        if epoch == 0 or score < best_score - 1e-8:
            best_score, best_epoch = score, epoch
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                "normalizers": {key: value.cpu() for key, value in norm.items()},
                "latent_dim": 2, "target": "raw", "seed": seed, "train_count_per_source": 1,
                "train_ids_per_source": train_ids, "selected_epoch": best_epoch,
                "selected_validation_loss": best_score, "training_last_frame": 499,
                "source": spec}, folder / "ae.pt")
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "seed": seed,
                "final_epoch": 60, "selected_epoch": best_epoch}, folder / "ae_final.pt")
    done = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
            "selected_epoch": best_epoch, "selected_validation_loss": best_score,
            "checkpoint_sha256": sha(folder / "ae.pt"), "final_diagnostic_sha256": sha(folder / "ae_final.pt"),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(folder / "fit_completed.json", done)
    return done


def load_model(checkpoint: Path, expected_sha: str):
    assert sha(checkpoint) == expected_sha
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert bundle["latent_dim"] == 2 and bundle["target"] == "raw" and bundle["training_last_frame"] == 499
    norm = bundle["normalizers"]
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=CanonicalDynamicsConfig(latent_dim=2))
    model.edge_mode = "compact_stored"
    model.set_edge_normalization(norm["edge_mean"], norm["edge_std"], norm["ref_edge_mean"], norm["ref_edge_std"])
    model.load_state_dict(bundle["model_state_dict"])
    model.eval()
    return model, norm


@torch.no_grad()
def association_rows(model, norm, sim, base, temperature: float) -> list[dict]:
    ref = sim[0]
    reference, _ = _pref(ref)
    sides = directional_side_indices_from_box(reference, quantile=0.10)
    z = [encode_frame_latent(model, sim, t, pos_dim=2, node_feature_mode="normalized_delta",
                             normalizers=norm, device="cpu").detach().cpu().numpy().reshape(-1)
         for t in (0, 1)]
    assert all(value.shape == (2,) and np.isfinite(value).all() for value in z)
    truth = np.stack([physical(sim[t], ref).x[:, :2].numpy() for t in range(500)])
    truth[0] = reference.x[:, :2].numpy()
    common = {"source": str(ref.source_name), "trajectory_id": int(ref.source_sim_id),
              "temperature_K": temperature, "initial_z0": z[0][0], "initial_z1": z[0][1],
              "frame1_z0": z[1][0], "frame1_z1": z[1][1]}
    return [{**common, "horizon": h, **{f"true_{key}": value for key, value in base.metric(truth, sides, h).items()}}
            for h in (200, 499)]


def correlations(table: pd.DataFrame, label: str, *, by_temperature: bool) -> pd.DataFrame:
    result = []
    keys = ["source", "horizon", "temperature_K"] if by_temperature else ["source", "horizon"]
    for grouping, part in table.groupby(keys, sort=True):
        source, horizon = grouping[:2]
        temperature = float(grouping[2]) if by_temperature else "all"
        for feature in ("initial_z0", "initial_z1", "frame1_z0", "frame1_z1"):
            valid = part.loc[part.true_valid & np.isfinite(part.true_p_ratio) & np.isfinite(part[feature])]
            enough = len(valid) >= 3 and valid[feature].nunique() > 1 and valid.true_p_ratio.nunique() > 1
            result.append({"model": label, "source": source, "horizon": horizon,
                           "temperature_K": temperature,
                           "feature": feature, "pearson": valid[feature].corr(valid.true_p_ratio) if enough else np.nan,
                           "spearman": valid[feature].corr(valid.true_p_ratio, method="spearman") if enough else np.nan,
                           "valid": len(valid), "total": len(part), "status": "valid" if enough else "insufficient_or_constant"})
    return pd.DataFrame(result)


def evaluate_model(model, norm, manifest: dict, split: dict, base, output: Path, *, reconstruct: bool) -> dict:
    output.mkdir(exist_ok=False)
    all_latent, all_frames, all_prefix = [], [], []
    positions_dir = output / "positions"
    if reconstruct:
        positions_dir.mkdir()
    for name in PROTOCOL["sources"]:
        entry = manifest["datasets"][name]
        ids = split["development_ids"]
        source = {"name": name, "label": name, "path": entry["cache_path"], "dataset_name": name,
                  "source_name": name, "coordinate_normalization": "position_normalization",
                  "dataset_mixture": [{"name": name, "label": name, "path": entry["cache_path"],
                                       "train_count": 0, "val_count": len(ids),
                                       "split_indices": {"train": [], "val": ids, "test": []}}]}
        _, sims, _, _ = resolve_train_val_test(source, {"pos_dim": 2}, split_seed=123)
        assert [int(sim[0].source_sim_id) for sim in sims] == ids
        for sim in sims:
            index = int(sim[0].source_sim_id)
            assert all(int(sim[t].time) == 200*t for t in range(500))
            all_latent.extend(association_rows(model, norm, sim, base,
                float(entry["records"][index]["temperature_K"])))
            if reconstruct:
                frames, prefixes, true_xy, pred_xy = base.evaluate_sim(model, norm, sim, 2, "raw")
                all_frames.extend(frames)
                all_prefix.extend(prefixes)
                np.savez_compressed(positions_dir / f"{name}_{index:03d}.npz",
                                    true_xy=true_xy, pred_xy=pred_xy, frames=np.arange(201))
    latents = pd.DataFrame(all_latent)
    assert len(latents) == 2*40*2
    latents.to_csv(output / "latent_and_true_response.csv", index=False)
    correlations(latents, output.parent.name, by_temperature=False).to_csv(output / "coordinate_correlations.csv", index=False)
    correlations(latents, output.parent.name, by_temperature=True).to_csv(output / "temperature_correlations.csv", index=False)
    for horizon in (200, 499):
        assert (latents.loc[latents.horizon.eq(horizon)].groupby("source").size() == 40).all()
    if reconstruct:
        frames, prefixes = pd.DataFrame(all_frames), pd.DataFrame(all_prefix)
        assert len(frames) == 2*40*201 and len(prefixes) == 2*40*len(base.HORIZONS)
        frames.to_csv(output / "per_network_frame.csv", index=False)
        prefixes.to_csv(output / "per_network_prefix.csv", index=False)
        base.summarize(prefixes, frames).to_csv(output / "source_horizon_summary.csv", index=False)
    return {"latent_rows": len(latents), "networks_per_source": 40,
            "reconstruction": reconstruct}


def baseline_if_complete(manifest: dict, split: dict, base, folder: Path) -> dict:
    reference = ROOT / "notebooks/results/mixed200_reduced_temperature_ae/h499_d2_raw_s123"
    receipt = reference / "fit_completed.json"
    if not receipt.exists():
        return {"status": "pending_fit_completed", "reference": str(reference)}
    done = json.loads(receipt.read_text())
    assert done["status"] == "completed" and sha(reference / "ae.pt") == done["checkpoint_sha256"]
    bundle = torch.load(reference / "ae.pt", map_location="cpu", weights_only=False)
    assert bundle["seed"] == 123 and len(bundle["source"]["dataset_mixture"]) == 2
    assert all(item["train_count"] == 20 for item in bundle["source"]["dataset_mixture"])
    model, norm = load_model(reference / "ae.pt", done["checkpoint_sha256"])
    result = evaluate_model(model, norm, manifest, split, base, folder / "baseline20_development", reconstruct=False)
    return {"status": "completed", "reference": str(reference),
            "fit_job_id": done["job_id"], "checkpoint_sha256": done["checkpoint_sha256"], **result}


def main() -> None:
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    seed = PROTOCOL["seeds"][int(os.environ["PBS_ARRAY_INDEX"])]
    manifest, split, hashes = selected_data()
    base = frozen_base()
    folder = OUT / f"h499_d2_raw_one_s{seed}"
    folder.mkdir(exist_ok=False)
    dump(folder / "recipe.json", {"seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": sha(CODE / "protocol.json"), "base_run_sha256": sha(BASE / "run.py"),
        **hashes, "train_ids_per_source": PROTOCOL["train_ids_per_source"],
        "validation_ids": split["validation_ids"], "development_ids": split["development_ids"],
        "target": "raw", "latent_dim": 2, "training_last_frame": 499,
        "response_used_for_training_or_selection": False})
    done = fit(seed, manifest, split, base, folder)
    model, norm = load_model(folder / "ae.pt", done["checkpoint_sha256"])
    development = evaluate_model(model, norm, manifest, split, base, folder / "development", reconstruct=True)
    baseline = baseline_if_complete(manifest, split, base, folder) if seed == 123 else {"status": "seed123_only"}
    dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": done["checkpoint_sha256"], "development": development,
        "baseline20": baseline, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
