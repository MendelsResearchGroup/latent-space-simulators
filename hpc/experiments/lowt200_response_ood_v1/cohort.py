"""Inventory the low-temperature ID 0..119 response cohorts before fitting models.

The split response is physical fixed-side strain-time OLS over frames 0..200.
Frame-499 endpoint p is recorded only as an estimator diagnostic.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
OUT = ROOT / "notebooks/results/lowt200_response_ood_v1"
SOURCES = ("node_low", "stiffness_low")
SPLIT_SEED = 20261026
THRESHOLD = 0.1

# Reuse the original physical frame-0 side grouping and the established OLS fit.
sys.path.insert(0, "/rg/mendels_prj/alexander.z/MetaForge/src")
sys.path.insert(0, str(ROOT))
from legacy_graph_utils import calc_p_ratio_rollout_sides, directional_side_indices_from_box  # noqa: E402
from hpc.experiments.ml_only_engineering.thermal_metric import frame_time_ols_p_ratio  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def response(record: dict, trajectory_id: int) -> dict:
    path = Path(record["trajectory_path"])
    actual_hash = sha256(path)
    if actual_hash != record["trajectory_sha256"]:
        raise ValueError(f"Trajectory SHA256 mismatch: {path}")
    trajectory = torch.load(path, map_location="cpu", weights_only=False)
    if len(trajectory) < 500 or int(trajectory[0].source_index) != trajectory_id:
        raise ValueError(f"Unexpected trajectory length or ID: {path}")
    if any(int(trajectory[t].time) != 200 * t for t in range(500)):
        raise ValueError(f"Unexpected MD cadence: {path}")
    sides = directional_side_indices_from_box(trajectory[0], quantile=0.10)
    positions = np.stack([graph.x[:, :2].detach().cpu().numpy() for graph in trajectory[:201]])
    fit = frame_time_ols_p_ratio(positions, sides, frame_index=np.arange(201),
                                 min_frames=8, min_axial_total_strain=1e-3)
    endpoint = float(calc_p_ratio_rollout_sides(
        [trajectory[0], trajectory[499]], -1, side_idx=sides))
    return {
        "trajectory_id": trajectory_id,
        "p_ratio_h200": float(fit["p_ratio"]),
        "valid_h200": bool(fit["valid"]),
        "valid_frames_h200": int(fit["valid_frames"]),
        "axial_span_h200": float(fit["fitted_axial_total_strain"]),
        "p_ratio_endpoint499": endpoint,
        "trajectory_sha256": actual_hash,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    rows = []
    for source in SOURCES:
        entry = manifest["datasets"][source]
        records = entry["records"]
        if len(records) != 120 or any(int(record["source_index"]) != i for i, record in enumerate(records)):
            raise ValueError(f"Expected exactly source IDs 0..119: {source}")
        if any(float(record["temperature_K"]) != 1e-7 for record in records):
            raise ValueError(f"Expected actual temperature 1e-7 K: {source}")
        for trajectory_id, record in enumerate(records):
            rows.append({"source": source, **response(record, trajectory_id)})
            if (trajectory_id + 1) % 20 == 0:
                print(f"{source}: {trajectory_id + 1}/120", flush=True)

    # The saved one-network seed456 screen used this same endpoint definition.
    saved = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/initial_latents.csv"
    with saved.open(newline="") as stream:
        screen = {(r["source"], int(r["trajectory_id"])): float(r["final_endpoint_p_ratio"])
                  for r in csv.DictReader(stream)}
    by_key = {(r["source"], r["trajectory_id"]): r for r in rows}
    if len(screen) != 160 or any(key not in by_key for key in screen):
        raise ValueError("Saved frame-499 endpoint screen is incomplete")
    endpoint_differences = [abs(value - by_key[key]["p_ratio_endpoint499"])
                            for key, value in screen.items()]
    if not all(math.isfinite(value) for value in endpoint_differences):
        raise ValueError("Nonfinite frame-499 endpoint parity difference")
    for key, value in screen.items():
        by_key[key]["saved_endpoint499"] = value
        by_key[key]["endpoint499_abs_difference"] = abs(
            value - by_key[key]["p_ratio_endpoint499"])
    if max(endpoint_differences) > 1e-3:
        raise ValueError("Gross frame-499 endpoint disagreement exceeds 1e-3")

    rng = np.random.default_rng(SPLIT_SEED)
    splits = {}
    for source in SOURCES:
        source_rows = [r for r in rows if r["source"] == source]
        positive = sorted(r["trajectory_id"] for r in source_rows
                          if r["valid_h200"] and r["p_ratio_h200"] > THRESHOLD)
        low = sorted(r["trajectory_id"] for r in source_rows
                     if r["valid_h200"] and r["p_ratio_h200"] < THRESHOLD)
        equal = sorted(r["trajectory_id"] for r in source_rows
                       if r["valid_h200"] and r["p_ratio_h200"] == THRESHOLD)
        invalid = sorted(r["trajectory_id"] for r in source_rows if not r["valid_h200"])
        if len(positive) < 30:
            raise ValueError(f"{source} has only {len(positive)} valid p>0.1 IDs; need 30")
        shuffled = np.array(positive, dtype=int)
        rng.shuffle(shuffled)
        splits[source] = {
            "train": sorted(map(int, shuffled[:20])),
            "validation": sorted(map(int, shuffled[20:30])),
            "iid": sorted(map(int, shuffled[30:])),
            "ood": low,
            "threshold_equal": equal,
            "invalid": invalid,
        }
        assignment = {identifier: role for role, ids in splits[source].items() for identifier in ids}
        if len(assignment) != 120:
            raise ValueError(f"Split omitted or duplicated IDs in {source}")
        for row in source_rows:
            row["cohort"] = assignment[row["trajectory_id"]]

    for source in SOURCES:
        print(source, {name: len(ids) for name, ids in splits[source].items()}, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "cohort_inventory.csv"
    fields = ("source", "trajectory_id", "p_ratio_h200", "valid_h200",
              "valid_frames_h200", "axial_span_h200", "p_ratio_endpoint499",
              "saved_endpoint499", "endpoint499_abs_difference",
              "trajectory_sha256", "cohort")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "study": "lowt200_response_ood_v1",
        "candidate_ids_per_source": list(range(120)),
        "actual_temperature_K": 1e-7,
        "split_seed": SPLIT_SEED,
        "shuffle_rule": "One NumPy default_rng(20261026); independently shuffle sorted eligible positive IDs for node_low, then stiffness_low; first20 train, next10 validation, remainder IID.",
        "threshold": THRESHOLD,
        "split_estimator": "Physical positions; frame-0 box-relative directional q=0.10 sides; separate time-intercept OLS of normalized side-width and side-height strains over frames0..200; p=-slope_y/slope_x; >=8 finite pairs and |fitted axial total strain|>=0.001.",
        "endpoint499_estimator": "Diagnostic only: physical frame0-to499 fixed q=0.10 directional side displacement, symmetric bounded p ratio as in graph_utils.calc_p_ratio_rollout_sides.",
        "data_manifest_sha256": sha256(MANIFEST_PATH),
        "saved_endpoint_screen_sha256": sha256(saved),
        "saved_endpoint_screen_max_abs_difference": max(endpoint_differences),
        "saved_endpoint_screen_mean_abs_difference": float(np.mean(endpoint_differences)),
        "saved_endpoint_screen_gross_mismatch_guard": 1e-3,
        "first_inventory_attempt": "All 240 raw trajectory hashes and cadence passed; endpoint499 parity failed because an overly strict 1e-8 tolerance compared raw physical float32 coordinates with the saved normalized-cache inversion. No output was written and no training ran. The frame-499 diagnostic now reports per-ID differences and guards gross mismatch at 1e-3.",
        "cohort_source_sha256": sha256(Path(__file__)),
        "cohort_inventory_sha256": sha256(csv_path),
        "splits": splits,
    }
    (OUT / "split_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
