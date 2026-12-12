"""Validation-only future-oracle straight-line latent drift diagnostic."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
import latent as L
import run as frozen_run
from scoring import score_physical_paths

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_oracle_drift_diagnostic"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
P = json.loads((CODE / "protocol.json").read_text())
HORIZONS = tuple(P["horizons"])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def verify_inputs() -> dict:
    for name, expected in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != expected:
            raise ValueError(f"frozen diagnostic code changed: {name}")
    for path, expected in (
        (ROOT / P["frozen_ae"], P["frozen_ae_sha256"]),
        (OLD / "code_v1/manifest.json", P["old_code_manifest_sha256"]),
        (OLD / "cache/receipt.json", P["old_cache_receipt_sha256"]),
        (OLD / "cache/validation.pt", P["validation_cache_sha256"]),
        (OLD / "validation_ae_source_horizon_summary.csv", P["old_ae_full_summary_sha256"]),
    ):
        if sha(path) != expected:
            raise ValueError(f"frozen input hash changed: {path}")
    for name, expected in json.loads((OLD / "code_v1/manifest.json").read_text()).items():
        if sha(OLD / "code_v1" / name) != expected:
            raise ValueError(f"historical scorer file changed: {name}")
    old_protocol = json.loads((OLD / "code_v1/protocol.json").read_text())
    cache_receipt = json.loads((OLD / "cache/receipt.json").read_text())
    if cache_receipt["protocol_sha256"] != sha(OLD / "code_v1/protocol.json") or \
            cache_receipt["code_manifest_sha256"] != P["old_code_manifest_sha256"] or \
            cache_receipt["files_sha256"]["validation"] != P["validation_cache_sha256"] or \
            cache_receipt["validation_ae_summary_sha256"] != P["old_ae_full_summary_sha256"]:
        raise ValueError("historical cache/AE provenance differs")
    for key, directory in (("frozen_matched_code_manifest_sha256", "mixed200_reduced_matched_rollout"),
                           ("frozen_base_code_manifest_sha256", "mixed200_ae_denoise")):
        if sha(ROOT / "notebooks/results" / directory / "code_v1/manifest.json") != old_protocol[key]:
            raise ValueError(f"historical helper manifest changed: {directory}")
    for key, path in old_protocol["frozen_helpers"].items():
        if key.endswith("_sha256"):
            continue
        if sha(ROOT / path) != old_protocol["frozen_helpers"][key + "_sha256"]:
            raise ValueError(f"historical helper file changed: {path}")
    return cache_receipt


def latent_paths(z: torch.Tensor) -> dict[str, torch.Tensor]:
    """The two oracle fits may inspect future z; velocity may not."""
    if z.shape != (500, 2) or not bool(torch.isfinite(z[:201]).all()):
        raise ValueError("invalid cached validation latent trajectory")
    z64 = z[:201].to(torch.float64)
    future_times = torch.arange(3, 201, dtype=torch.float64)
    anchor_times = future_times - 2
    anchored_slope = (anchor_times[:, None] * (z64[3:201] - z64[2])).sum(0) / \
        anchor_times.square().sum()
    anchored = z64[2] + anchor_times[:, None] * anchored_slope
    fit_times = torch.arange(2, 201, dtype=torch.float64)
    centered = fit_times - fit_times.mean()
    free_slope = (centered[:, None] * z64[2:201]).sum(0) / centered.square().sum()
    free = z64[2:201].mean(0) + \
        (future_times[:, None] - fit_times.mean()) * free_slope
    velocity = z64[2] + anchor_times[:, None] * (z64[2] - z64[1])
    paths = {
        "ae_prefix_control": z64[3:201],
        "oracle_anchored_linear": anchored,
        "oracle_free_linear": free,
        "observed_velocity": velocity,
    }
    if any(path.shape != (198, 2) or not bool(torch.isfinite(path).all())
           for path in paths.values()):
        raise ValueError("nonfinite or malformed latent diagnostic path")
    return {mode: value.to(z.dtype) for mode, value in paths.items()}


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    receipt = verify_inputs()
    val = torch.load(OLD / "cache/validation.pt", map_location="cpu", weights_only=False)
    if len(val) != 80:
        raise ValueError("validation network count changed")
    for source in P["sources"]:
        ids = [int(item["trajectory_id"]) for item in val if item["source"] == source]
        if ids != list(range(60, 100)):
            raise ValueError(f"validation identities changed: {source}")
    ae, norm = frozen_run.D.load_ae(ROOT / P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    paths_by_mode = {mode: [] for mode in P["modes"]}
    latent_rows = []
    prefix_difference = 0.0
    for item in val:
        record = item["record"]
        truth = M.physical_truth(record)
        predicted_z = latent_paths(item["z"])
        centered = item["z"][3:201].double() - item["z"][3:201].double().mean(0)
        temporal_std = float(centered.square().mean().sqrt())
        if not np.isfinite(temporal_std) or temporal_std <= 0:
            raise ValueError("zero/nonfinite latent temporal standard deviation")
        for mode in P["modes"]:
            decoded = L.decode_many(ae, norm, record, predicted_z[mode])
            positions = torch.cat((record["positions"][:3], decoded), dim=0)
            physical = M.physical_xy(record, positions)
            physical[:3] = truth[:3]
            prefix_difference = max(prefix_difference, float(np.abs(physical[:3] - truth[:3]).max()))
            paths_by_mode[mode].append((record, truth, physical))
            residual = predicted_z[mode].double() - item["z"][3:201].double()
            rmse = float(residual.square().mean().sqrt())
            latent_rows.append({"mode": mode, "source": item["source"],
                                "trajectory_id": int(item["trajectory_id"]),
                                "future_latent_rmse": rmse,
                                "future_latent_temporal_std": temporal_std,
                                "rmse_over_temporal_std": rmse / temporal_std,
                                "uses_future_oracle": mode.startswith("oracle_")})
    network_tables, source_tables = [], []
    for mode in P["modes"]:
        network, source = score_physical_paths(paths_by_mode[mode], HORIZONS)
        network.insert(0, "mode", mode)
        source.insert(0, "mode", mode)
        network_tables.append(network)
        source_tables.append(source)
    per_network = pd.concat(network_tables, ignore_index=True)
    summary = pd.concat(source_tables, ignore_index=True)
    latent_table = pd.DataFrame(latent_rows).sort_values(["mode", "source", "trajectory_id"])
    latent_summary = latent_table.groupby(["mode", "source"], as_index=False).agg(
        networks=("trajectory_id", "count"),
        rmse_mean=("future_latent_rmse", "mean"),
        rmse_median=("future_latent_rmse", "median"),
        temporal_std_mean=("future_latent_temporal_std", "mean"),
        rmse_over_temporal_std_mean=("rmse_over_temporal_std", "mean"),
        rmse_over_temporal_std_median=("rmse_over_temporal_std", "median"))
    h200 = summary[summary.horizon.eq(200)]
    if len(h200) != 8 or not (h200.total.eq(40) & h200.true_valid.eq(40)).all():
        raise ValueError("h200 source cohort/ground-truth validity changed")
    full_ae = pd.read_csv(OLD / "validation_ae_source_horizon_summary.csv")
    if len(full_ae[full_ae.horizon.eq(200)]) != 2:
        raise ValueError("historical full-AE reference summary changed")
    OUT.mkdir(parents=True, exist_ok=True)
    per_network.to_csv(OUT / "per_network.csv", index=False)
    summary.to_csv(OUT / "source_horizon_summary.csv", index=False)
    latent_table.to_csv(OUT / "latent_fit_per_network.csv", index=False)
    latent_summary.to_csv(OUT / "latent_fit_source_summary.csv", index=False)
    full_ae.to_csv(OUT / "full_ae_reference_summary.csv", index=False)
    M.dump(OUT / "completed.json", {
        "status": "completed_validation_only_future_oracle_diagnostic",
        "job_id": os.environ["PBS_JOBID"],
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "input_sha256": {"ae": P["frozen_ae_sha256"],
                         "validation_cache": P["validation_cache_sha256"],
                         "cache_receipt": P["old_cache_receipt_sha256"],
                         "full_ae_reference_original": P["old_ae_full_summary_sha256"]},
        "output_sha256": {name: sha(OUT / name) for name in (
            "per_network.csv", "source_horizon_summary.csv",
            "latent_fit_per_network.csv", "latent_fit_source_summary.csv",
            "full_ae_reference_summary.csv")},
        "network_rows": len(per_network), "latent_rows": len(latent_table),
        "prefix_max_difference": prefix_difference,
        "validation_networks_per_source": 40,
        "future_oracle_modes": ["oracle_anchored_linear", "oracle_free_linear"],
        "ae_full_reference_is_distinct_from_prefix_control": True,
        "test_response_used": False, "training_performed": False,
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss})
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
