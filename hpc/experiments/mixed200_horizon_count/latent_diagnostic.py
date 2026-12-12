"""Frozen-AE latent information probe; post-fit labels never train the AE."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box

from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.experiment import resolve_train_val_test
from lss.dynamics.position_evaluation import _pref, physical
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.dynamics.training import encode_frame_latent
from thermal_metric import frame_time_ols_p_ratio


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
BASE = ROOT / "notebooks/results/mixed200_horizon_count"
OUT = BASE / "latent_diagnostic_v1"
CODE = Path(__file__).resolve().parent
SOURCES = ("node_mixed", "stiffness_mixed")
GROUPS = ("initial", "frame1", "observed_slope")
FRAMES = 201


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def source_spec(name: str, cache: str, ids: list[int]) -> dict:
    return {
        "name": name, "label": name, "path": cache, "dataset_name": name,
        "source_name": name, "coordinate_normalization": "position_normalization",
        "dataset_mixture": [{"name": name, "label": name, "path": cache,
                             "train_count": 0, "val_count": len(ids),
                             "split_indices": {"train": [], "val": ids, "test": []}}],
    }


@torch.no_grad()
def network_row(ae, params: dict, norm: dict, simulation: list, split: str, dim: int) -> dict:
    assert len(simulation) == 500
    reference = simulation[0]
    physical_reference, _ = _pref(reference)
    sides = directional_side_indices_from_box(physical_reference, quantile=0.10)
    positions = np.stack([
        physical(simulation[frame], reference).x[:, :2].numpy()
        for frame in range(FRAMES)
    ])
    positions[0] = physical_reference.x[:, :2].numpy()
    response = frame_time_ols_p_ratio(
        positions, sides, frame_index=np.arange(FRAMES),
        min_frames=8, min_axial_total_strain=1e-3,
    )
    latents = np.stack([
        encode_frame_latent(
            ae, simulation, frame, pos_dim=2,
            node_feature_mode=params["node_feature_mode"], normalizers=norm,
            device="cpu",
        ).detach().cpu().numpy().reshape(-1)
        for frame in range(FRAMES)
    ])
    assert latents.shape == (FRAMES, dim) and np.isfinite(latents).all()
    time = np.arange(FRAMES, dtype=float)
    design = np.column_stack((np.ones(FRAMES), time))
    slopes = np.linalg.lstsq(design, latents, rcond=1e-6)[0][1]
    row = {
        "source": str(reference.source_name),
        "trajectory_id": int(reference.source_sim_id), "split": split,
        "true_p_ratio": float(response["p_ratio"]),
        "label_valid": bool(response["valid"]),
        "label_valid_frames": int(response["valid_frames"]),
        "label_total_frames": int(response["total_frames"]),
        "true_fitted_axial_span": float(response["fitted_axial_total_strain"]),
        "true_fit_r2_x": float(response["fit_r2_x"]),
        "true_fit_r2_y": float(response["fit_r2_y"]),
    }
    for coordinate in range(dim):
        row[f"initial_z{coordinate}"] = float(latents[0, coordinate])
        row[f"frame1_z{coordinate}"] = float(latents[1, coordinate])
        row[f"observed_slope_z{coordinate}"] = float(slopes[coordinate])
    return row


def correlation_rows(rows: pd.DataFrame, dim: int) -> list[dict]:
    result = []
    for (source, split), part in rows.groupby(["source", "split"], sort=True):
        for group in GROUPS:
            for coordinate in range(dim):
                name = f"{group}_z{coordinate}"
                valid = part[["true_p_ratio", name]].replace([np.inf, -np.inf], np.nan).dropna()
                nonconstant = len(valid) >= 2 and valid[name].nunique() > 1 and valid.true_p_ratio.nunique() > 1
                result.append({
                    "source": source, "split": split, "feature_group": group,
                    "coordinate": coordinate, "feature": name,
                    "pearson": float(valid[name].corr(valid.true_p_ratio, method="pearson")) if nonconstant else float("nan"),
                    "spearman": float(valid[name].corr(valid.true_p_ratio, method="spearman")) if nonconstant else float("nan"),
                    "valid": len(valid), "total": len(part),
                    "status": "valid" if nonconstant else "insufficient_or_constant",
                })
    return result


def readout_rows(rows: pd.DataFrame, dim: int) -> tuple[list[dict], list[dict]]:
    summaries, predictions = [], []
    for source, part in rows.groupby("source", sort=True):
        train = part.loc[part.split.eq("train")]
        development = part.loc[part.split.eq("development")]
        for group in GROUPS:
            features = [f"{group}_z{coordinate}" for coordinate in range(dim)]
            fit = train[["trajectory_id", "true_p_ratio", *features]].replace([np.inf, -np.inf], np.nan).dropna()
            target = development[["trajectory_id", "true_p_ratio", *features]].replace([np.inf, -np.inf], np.nan)
            summary = {
                "source": source, "feature_group": group, "feature_dim": dim,
                "train_valid": len(fit), "train_total": len(train),
                "development_label_valid": int(target.true_p_ratio.notna().sum()),
                "development_total": len(development), "design_rank": None,
                "design_condition": None, "rcond": 1e-6,
                "status": "valid", "heldout_r2": None, "heldout_mae": None,
                "heldout_valid": 0,
            }
            if len(fit) < dim + 2:
                summary["status"] = "insufficient_valid_training_labels"
            else:
                x = fit[features].to_numpy(float)
                mean, scale = x.mean(0), x.std(0, ddof=0)
                if not np.isfinite(scale).all() or np.any(scale <= 1e-12):
                    summary["status"] = "constant_or_nonfinite_training_feature"
                else:
                    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
                    coef, _, rank, singular = np.linalg.lstsq(
                        design, fit.true_p_ratio.to_numpy(float), rcond=1e-6,
                    )
                    summary["design_rank"] = rank
                    summary["design_condition"] = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
                    if rank < dim + 1:
                        summary["status"] = "rank_deficient_design"
                    else:
                        valid_target = target.dropna(subset=["true_p_ratio", *features])
                        if len(valid_target):
                            matrix = np.column_stack((
                                np.ones(len(valid_target)),
                                (valid_target[features].to_numpy(float) - mean) / scale,
                            ))
                            predicted = matrix @ coef
                            score = scalar_prediction_metrics(valid_target.true_p_ratio, predicted)
                            summary.update(heldout_r2=score["p_ratio_r2"],
                                           heldout_mae=score["mae"], heldout_valid=score["valid"])
                            predictions.extend({
                                "source": source, "feature_group": group,
                                "trajectory_id": int(network_id),
                                "true_p_ratio": float(true), "pred_p_ratio": float(pred),
                            } for network_id, true, pred in zip(
                                valid_target.trajectory_id, valid_target.true_p_ratio, predicted
                            ))
                        else:
                            summary["status"] = "no_valid_heldout_labels"
            summaries.append(summary)
    return summaries, predictions


def main(tag: str) -> None:
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert tag in protocol["cells"]
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    folder = BASE / tag
    fit_done = json.loads((folder / "fit_completed.json").read_text())
    assert fit_done["status"] == "completed"
    checkpoint = folder / "ae.pt"
    assert sha(checkpoint) == fit_done["ae_sha256"]
    recipe = json.loads((folder / "propagator_recipe.json").read_text())
    result = load_experiment_bundle(folder / "propagator.pt", cfg=recipe["config"], device="cpu")
    ae, params, norm = result["ae"], result["params"], result["normalizers"]
    ae.eval()
    dim = int(params["latent_dim"])
    assert dim == 2 and tag.endswith("_d2_s123")
    split = json.loads((BASE / "split.json").read_text())
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    train_count = int(tag.split("_")[0][1:])
    train_ids = split["train_ids_by_count"][str(train_count)]
    development_ids = split["development_ids"]
    assert len(train_ids) == train_count and development_ids == list(range(80, 120))
    assert not (set(train_ids) & set(development_ids))
    assert split["sources"] == list(SOURCES)
    rows = []
    for source in SOURCES:
        entry = manifest["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        ids = [*train_ids, *development_ids]
        spec = source_spec(source, entry["cache_path"], ids)
        _, simulations, _, _ = resolve_train_val_test(spec, params, split_seed=123)
        by_id = {int(sim[0].source_sim_id): sim for sim in simulations}
        assert len(by_id) == len(ids) and set(by_id) == set(ids)
        for trajectory_id in ids:
            simulation = by_id[trajectory_id]
            assert all(int(simulation[t].time) == 200 * t for t in range(FRAMES))
            rows.append(network_row(ae, params, norm, simulation,
                                    "train" if trajectory_id in train_ids else "development", dim))
        del simulations, by_id
        gc.collect()
    table = pd.DataFrame(rows)
    correlations = pd.DataFrame(correlation_rows(table, dim))
    readouts, predictions = readout_rows(table, dim)
    output = OUT / tag
    output.mkdir(exist_ok=False)
    table.to_csv(output / "per_network.csv", index=False)
    correlations.to_csv(output / "coordinate_correlations.csv", index=False)
    pd.DataFrame(readouts).to_csv(output / "readout_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "readout_predictions.csv", index=False)
    dump(output / "completed.json", {
        "status": "completed", "tag": tag, "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_job_id": fit_done.get("job_id"),
        "ae_sha256": fit_done["ae_sha256"],
        "propagator_sha256": fit_done["propagator_sha256"],
        "probe_code_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "split_sha256": sha(BASE / "split.json"),
        "data_manifest_sha256": sha(BASE / "data_manifest.json"),
        "train_ids": train_ids, "development_ids": development_ids,
        "label_frames": [0, 200], "observed_feature_frames": [0, 200],
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", choices=("n10_h200_d2_s123", "n20_h100_d2_s123"), required=True)
    main(parser.parse_args().tag)
