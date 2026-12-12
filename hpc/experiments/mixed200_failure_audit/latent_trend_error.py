"""Read-only attention123 autonomous latent trend/error decomposition."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_failure_audit/latent_trend_error"
ATTENTION = OLD / "history_attention_s123"
META = json.loads((OLD / "raw_data_manifest.json").read_text())
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)
sys.path[:0] = [
    str(OLD / "code_v1"),
    str(ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"),
    str(ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"),
    str(ROOT / "notebooks/results/mixed200_ae_denoise/code_v1/src"),
    str(ROOT / "src"),
    "/rg/mendels_prj/alexander.z/MetaForge/src",
]
import run as frozen_run  # noqa: E402
from history_graph_propagator import RollingHistoryGraphPropagator  # noqa: E402

SELECTED_SHA = "476ba6ced4d4415cd256c679f561bee721181610ec4e84490418be58bdf0b604"
HORIZON = 200
FUTURE = torch.arange(3, HORIZON + 1, dtype=torch.float64)
CENTERED = FUTURE - FUTURE.mean()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inputs() -> dict:
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    for name in ("training", "validation"):
        if sha(OLD / "cache" / f"{name}.pt") != receipt["files_sha256"][name]:
            raise ValueError(f"prepared {name} cache changed")
    if sha(ATTENTION / "best_response.pt") != SELECTED_SHA:
        raise ValueError("frozen attention checkpoint changed")
    frozen = json.loads((ATTENTION / "selected_frozen.json").read_text())
    if frozen["selected_epoch"] != 6 or frozen["selected_checkpoint_sha256"] != SELECTED_SHA:
        raise ValueError("attention selection ledger changed")
    for directory in (OLD / "code_v1",):
        for name, expected in json.loads((directory / "manifest.json").read_text()).items():
            if sha(directory / name) != expected:
                raise ValueError(f"frozen scorer changed: {name}")
    old_protocol = json.loads((OLD / "code_v1/protocol.json").read_text())
    for key, directory in (("frozen_matched_code_manifest_sha256", "mixed200_reduced_matched_rollout"),
                           ("frozen_base_code_manifest_sha256", "mixed200_ae_denoise")):
        manifest = ROOT / "notebooks/results" / directory / "code_v1/manifest.json"
        if sha(manifest) != old_protocol[key]:
            raise ValueError(f"old helper manifest changed: {directory}")
    return receipt


def load_response_errors() -> pd.DataFrame:
    selected = ATTENTION / "validation/epoch_006/per_network.csv"
    history = json.loads((ATTENTION / "validation_history.json").read_text())
    selection = [row for row in history if int(row["epoch"]) == 6]
    if len(selection) != 1 or sha(selected) != selection[0]["per_network_sha256"]:
        raise ValueError("selected physical response rows changed")
    frame = pd.read_csv(selected)
    frame = frame[frame.horizon.eq(200)].set_index(["source", "trajectory_id"])
    if len(frame) != 80:
        raise ValueError("validation physical row count changed")
    return frame


@torch.no_grad()
def autonomous_paths(model, records, stats, *, train: bool):
    initial = torch.stack([record["z"][:3] for record in records])
    context = torch.stack([record["context"] for record in records])
    tokens, mask = frozen_run.tokens_for(records, list(range(len(records))), train=train)
    standardized_context, encoded = frozen_run.context_features(
        model, context, tokens, mask, stats)
    explicit = model((initial - stats["z_mean"]) / stats["z_std"],
                     standardized_context, encoded_tokens=encoded,
                     padding_mask=mask)
    explicit_next = initial[:, -1] + explicit * stats["dz_std"] + stats["dz_mean"]
    frozen_next = frozen_run.step(model, initial, standardized_context, stats, encoded, mask)
    next_step_difference = float((explicit_next - frozen_next).abs().max())
    window = initial
    generated = []
    for _ in range(3, 201):
        following = frozen_run.step(model, window, standardized_context, stats, encoded, mask)
        generated.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    future = torch.stack(generated, 1)
    predicted = torch.cat((initial, future), 1)
    truth = torch.stack([record["z"][:201] for record in records])
    prefix_difference = float((predicted[:, :3] - truth[:, :3]).abs().max())
    if predicted.shape != truth.shape or predicted.shape[1:] != (201, 2) or \
            not bool(torch.isfinite(predicted).all()) or prefix_difference != 0 or \
            next_step_difference > 1e-7:
        raise ValueError("autonomous frozen rollout failed prefix/map check")
    return predicted, truth, prefix_difference, next_step_difference


def decompose(record, split: str, predicted, truth, dz_std, physical):
    source, trajectory_id = record["source"], int(record["trajectory_id"])
    if trajectory_id not in (range(60) if split == "train" else range(60, 100)):
        raise ValueError("non-declared network ID")
    metadata = META["datasets"][source]["records"][trajectory_id]
    if int(metadata["source_index"]) != trajectory_id:
        raise ValueError("source manifest identity mismatch")
    pred = predicted[3:201].double()
    gt = truth[3:201].double()
    standardized = (pred - gt) / dz_std.double()
    level = standardized.mean(0)
    slope = (CENTERED[:, None] * standardized).sum(0) / CENTERED.square().sum()
    projected = level + CENTERED[:, None] * slope
    residual = standardized - projected
    raw_mse = float(standardized.square().mean())
    trend_mse = float(projected.square().mean())
    residual_mse = float(residual.square().mean())
    if abs(raw_mse - trend_mse - residual_mse) > 1e-8 * max(1, raw_mse):
        raise ValueError("trend/residual are not orthogonal")
    gt_slope = (CENTERED[:, None] * gt).sum(0) / CENTERED.square().sum()
    pred_slope = (CENTERED[:, None] * pred).sum(0) / CENTERED.square().sum()
    gt_level_at_2 = gt.mean(0) + (2 - FUTURE.mean()) * gt_slope
    pred_level_at_2 = pred.mean(0) + (2 - FUTURE.mean()) * pred_slope
    row = {"split": split, "source": source, "trajectory_id": trajectory_id,
           "temperature_K": float(metadata["temperature_K"]),
           "raw_standardized_mse": raw_mse,
           "projected_trend_standardized_mse": trend_mse,
           "residual_standardized_mse": residual_mse,
           "projected_fraction": trend_mse / raw_mse if raw_mse > 0 else np.nan,
           "future_frames": 198}
    for axis in range(2):
        row[f"gt_z{axis}_slope_per_frame"] = float(gt_slope[axis])
        row[f"pred_z{axis}_slope_per_frame"] = float(pred_slope[axis])
        row[f"gt_z{axis}_level_at_t2"] = float(gt_level_at_2[axis])
        row[f"pred_z{axis}_level_at_t2"] = float(pred_level_at_2[axis])
        row[f"standardized_z{axis}_error_slope_per_frame"] = float(slope[axis])
        row[f"standardized_z{axis}_error_level_at_mean_time"] = float(level[axis])
    if split == "validation":
        score = physical.loc[(source, trajectory_id)]
        row.update({"physical_true_p_h200": float(score.true_p_ratio),
                    "physical_pred_p_h200": float(score.pred_p_ratio),
                    "physical_abs_p_error_h200": abs(float(score.pred_p_ratio) -
                                                       float(score.true_p_ratio))})
    else:
        row.update({"physical_true_p_h200": np.nan,
                    "physical_pred_p_h200": np.nan,
                    "physical_abs_p_error_h200": np.nan})
    return row


def main():
    started = time.monotonic()
    torch.set_num_threads(6)
    cache = check_inputs()
    physical = load_response_errors()
    checkpoint = torch.load(ATTENTION / "best_response.pt", map_location="cpu", weights_only=False)
    if int(checkpoint["epoch"]) != 6:
        raise ValueError("attention checkpoint epoch changed")
    model = RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    stats = checkpoint["stats"]
    rows = []
    saved_paths = {}
    parity = {}
    for split in ("train", "validation"):
        cache_name = "training" if split == "train" else "validation"
        records = torch.load(OLD / "cache" / f"{cache_name}.pt",
                             map_location="cpu", weights_only=False)
        if len(records) != (120 if split == "train" else 80):
            raise ValueError("prepared network count changed")
        pred, truth, prefix_difference, next_step_difference = autonomous_paths(
            model, records, stats, train=split == "train")
        parity[split] = {"prefix_max_difference": prefix_difference,
                         "first_step_formula_max_difference": next_step_difference}
        saved_paths[split] = {"source": [r["source"] for r in records],
                              "trajectory_id": [int(r["trajectory_id"]) for r in records],
                              "predicted_z_0_200": pred.cpu(),
                              "truth_z_0_200": truth.cpu()}
        for i, record in enumerate(records):
            rows.append(decompose(record, split, pred[i], truth[i], stats["dz_std"], physical))
    frame = pd.DataFrame(rows).sort_values(["split", "source", "trajectory_id"])
    if len(frame) != 200 or frame.duplicated(["split", "source", "trajectory_id"]).any():
        raise ValueError("decomposition cohort changed")
    summaries = []
    for (split, source, temperature), group in frame.groupby(
            ["split", "source", "temperature_K"], sort=True):
        entry = {"split": split, "source": source, "temperature_K": temperature,
                 "networks": len(group),
                 "raw_mse_mean": float(group.raw_standardized_mse.mean()),
                 "trend_mse_mean": float(group.projected_trend_standardized_mse.mean()),
                 "residual_mse_mean": float(group.residual_standardized_mse.mean()),
                 "pooled_projected_fraction": float(group.projected_trend_standardized_mse.sum() /
                                                     group.raw_standardized_mse.sum()),
                 "median_per_network_projected_fraction": float(group.projected_fraction.median())}
        if split == "validation":
            entry["physical_abs_p_error_mean"] = float(group.physical_abs_p_error_h200.mean())
            entry["physical_abs_p_error_median"] = float(group.physical_abs_p_error_h200.median())
            entry["spearman_trend_fraction_vs_abs_p_error"] = float(
                group.projected_fraction.corr(group.physical_abs_p_error_h200,
                                              method="spearman")) if len(group) >= 3 else np.nan
        summaries.append(entry)
    source_summary = []
    for (split, source), group in frame.groupby(["split", "source"]):
        source_summary.append({"split": split, "source": source, "networks": len(group),
                               "raw_mse_mean": float(group.raw_standardized_mse.mean()),
                               "trend_mse_mean": float(group.projected_trend_standardized_mse.mean()),
                               "residual_mse_mean": float(group.residual_standardized_mse.mean()),
                               "pooled_projected_fraction": float(
                                   group.projected_trend_standardized_mse.sum() /
                                   group.raw_standardized_mse.sum()),
                               "median_per_network_projected_fraction": float(
                                   group.projected_fraction.median()),
                               "physical_abs_p_error_mean": float(
                                   group.physical_abs_p_error_h200.mean()) if split == "validation" else np.nan,
                               "spearman_trend_fraction_vs_abs_p_error": float(
                                   group.projected_fraction.corr(
                                       group.physical_abs_p_error_h200,
                                       method="spearman")) if split == "validation" else np.nan})
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "per_network.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "source_temperature_summary.csv", index=False)
    pd.DataFrame(source_summary).to_csv(OUT / "source_summary.csv", index=False)
    torch.save(saved_paths, OUT / "autonomous_latent_paths.pt")
    output_names = ("per_network.csv", "source_temperature_summary.csv",
                    "source_summary.csv", "autonomous_latent_paths.pt")
    receipt = {"status": "completed_read_only_train_validation_latent_trend_error",
               "question": "How much frozen attention123 autonomous latent error is a linear level/time trend versus orthogonal residual?",
               "checkpoint_sha256": SELECTED_SHA,
               "selected_epoch": 6, "first_observed_frames": [0, 1, 2],
               "autonomous_future_frames": [3, 200],
               "error_definition": "e=(predicted_z-GT_z)/frozen dz_std, each 198x2 trajectory",
               "projection": "per-coordinate orthogonal least squares onto span{1, t-mean(t)} over future t3..200",
               "physical_link": "saved selected h200 validation p errors; descriptive association only",
               "input_sha256": {"training_cache": cache["files_sha256"]["training"],
                                "validation_cache": cache["files_sha256"]["validation"],
                                "selected_physical_rows": sha(
                                    ATTENTION / "validation/epoch_006/per_network.csv"),
                                "raw_data_manifest": sha(OLD / "raw_data_manifest.json")},
               "script_sha256": sha(Path(__file__)),
               "output_sha256": {name: sha(OUT / name) for name in output_names},
               "parity": parity, "training_networks": 120, "validation_networks": 80,
               "test_data_read": False, "training_performed": False,
               "wall_seconds": time.monotonic() - started}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(source_summary).to_string(index=False))


if __name__ == "__main__":
    main()
