"""Training-only latent temporal-scale diagnostic; no response or validation reads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_multistep_training_v1/training_timescale_diagnostic"
LAGS = (1, 2, 4, 8, 16, 32, 64)
BLOCKS = (4, 8, 16, 32)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def diagnostics(series: np.ndarray, prefix: str) -> dict[str, float]:
    centered = series - series.mean(axis=0, keepdims=True)
    variance = float(np.mean(centered ** 2))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(f"Nonpositive temporal variance: {prefix}")
    result = {f"{prefix}_variance": variance}
    for lag in LAGS:
        # Pooled two-dimensional autocorrelation, centered over full trajectory.
        result[f"{prefix}_acf_lag{lag}"] = float(
            np.mean(centered[:-lag] * centered[lag:]) / variance
        )
    for block in BLOCKS:
        # All overlapping contiguous block means avoid arbitrary phase alignment.
        rolling = np.cumsum(np.concatenate((np.zeros((1, 2)), series), axis=0), axis=0)
        means = (rolling[block:] - rolling[:-block]) / block
        result[f"{prefix}_block{block}_variance_ratio"] = float(
            np.mean((means - means.mean(axis=0, keepdims=True)) ** 2) / variance
        )
    return result


def main() -> None:
    receipt_path = OLD / "cache/receipt.json"
    cache_receipt = json.loads(receipt_path.read_text())
    training_path = OLD / "cache/training.pt"
    manifest_path = OLD / "raw_data_manifest.json"
    if cache_receipt["status"] != "completed" or \
            sha(training_path) != cache_receipt["files_sha256"]["training"]:
        raise ValueError("Frozen training-cache identity mismatch")
    records = torch.load(training_path, map_location="cpu", weights_only=False)
    manifest = json.loads(manifest_path.read_text())
    if len(records) != 120:
        raise ValueError("Frozen training split is not 120")
    rows = []
    for record in records:
        source = record["source"]
        trajectory_id = int(record["trajectory_id"])
        if source not in ("node_mixed", "stiffness_mixed") or not 0 <= trajectory_id < 60:
            raise ValueError("Unexpected source or ID outside frozen training split")
        raw_meta = manifest["datasets"][source]["records"][trajectory_id]
        if raw_meta["source_index"] != trajectory_id:
            raise ValueError("Raw metadata and cache ID mismatch")
        z = record["z"].numpy().astype(np.float64)
        if z.shape != (500, 2) or not np.isfinite(z).all():
            raise ValueError("Bad frozen train latent shape or value")
        # Frames 2..499 match the train rollout target range. Delta length 497.
        t = np.arange(2, 500, dtype=np.float64)
        segment = z[2:500]
        delta = np.diff(segment, axis=0)
        design = np.stack((np.ones_like(t), t), axis=1)
        coefficients = np.linalg.lstsq(design, segment, rcond=None)[0]
        residual = segment - design @ coefficients
        row = {"source": source, "trajectory_id": trajectory_id,
               "temperature_K": float(raw_meta["temperature_K"]),
               "thermal_seed": int(raw_meta["thermal_seed"]),
               "delta_samples": len(delta), "ols_residual_samples": len(residual),
               "ols_slope_z0": float(coefficients[1, 0]),
               "ols_slope_z1": float(coefficients[1, 1])}
        row.update(diagnostics(delta, "delta"))
        row.update(diagnostics(residual, "ols_residual"))
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["source", "trajectory_id"])
    if table.groupby("source").size().to_dict() != {"node_mixed": 60, "stiffness_mixed": 60}:
        raise ValueError("Source-wise frozen training split mismatch")
    numeric = [column for column in table if column.startswith(("delta_", "ols_residual_"))]
    groups = []
    for grouping in (("source",), ("source", "temperature_K")):
        aggregate = table.groupby(list(grouping), dropna=False)[numeric].agg(["mean", "std"])
        aggregate.columns = [f"{name}_{stat}" for name, stat in aggregate.columns]
        aggregate["networks"] = table.groupby(list(grouping), dropna=False).size()
        summary = aggregate.reset_index()
        summary.insert(0, "grouping", "+".join(grouping))
        groups.append(summary)
    summary = pd.concat(groups, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = OUT / "per_training_trajectory.csv"
    summary_path = OUT / "source_temperature_summary.csv"
    table.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    receipt = {
        "scope": "train_IDs0_59_per_source_only; no_validation_or_test_latents_or_responses",
        "frame_range": [2, 499], "delta_samples_per_trajectory": 497,
        "ols_residual_samples_per_trajectory": 498,
        "lag_frames": list(LAGS), "block_frames": list(BLOCKS),
        "acf_definition": "pooled2D mean lag product of full-trajectory-centered series divided by pooled2D variance",
        "block_definition": "variance over all overlapping contiguous block means divided by unaveraged temporal variance",
        "delta_caveat": "Latent differences include physical motion; block ratios measure total temporal variation, not identified thermal-error variance.",
        "ols_caveat": "Residual from each trajectory's global linear z~frame fit can retain real physical curvature; it is not identified as pure thermal noise.",
        "training_cache_sha256": sha(training_path),
        "cache_receipt_sha256": sha(receipt_path),
        "raw_data_manifest_sha256": sha(manifest_path),
        "per_training_trajectory_csv_sha256": sha(rows_path),
        "summary_csv_sha256": sha(summary_path),
        "audit_code_sha256": sha(Path(__file__)),
        "training_trajectory_count": len(table),
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary[["grouping", "source", "temperature_K", "networks",
                   "delta_acf_lag1_mean", "delta_acf_lag8_mean", "delta_acf_lag32_mean",
                   "delta_block8_variance_ratio_mean", "delta_block16_variance_ratio_mean",
                   "ols_residual_acf_lag1_mean", "ols_residual_block16_variance_ratio_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
