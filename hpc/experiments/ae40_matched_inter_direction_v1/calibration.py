"""Freeze response-calibrated, progress-matched directions from original node paths."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry"
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"), str(PRIOR)]
import rank_nodes as old
from graph_utils import directional_side_indices_from_box

MEASURE_PATH = ROOT / "hpc/experiments/mini_temperature200_rc40_early/run_physical.py"
_spec = importlib.util.spec_from_file_location("matched_inter_original_measure", MEASURE_PATH)
_measure_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_measure_module)
measure = _measure_module.measure

OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
CAL = tuple(range(60, 80))
FRAMES = (1, 5, 10, 20, 50)


def interpolate(progress: np.ndarray, latents: np.ndarray, target: float) -> np.ndarray:
    """Linear latent interpolation along one original's physical box progress."""
    if progress.shape != (51,) or latents.shape[0] != 51 or not np.isfinite(progress).all():
        raise ValueError("Invalid calibration path")
    if np.any(np.diff(progress) < -1e-9):
        raise ValueError("Original axial progress is not monotone")
    if target < progress[0] - 1e-9 or target > progress[-1] + 1e-9:
        raise ValueError(f"Target progress {target} outside calibration [{progress[0]}, {progress[-1]}]")
    target = float(np.clip(target, progress[0], progress[-1]))
    unique, first = np.unique(progress, return_index=True)
    if len(unique) < 2:
        raise ValueError("Undefined calibration progress")
    return np.asarray([np.interp(target, unique, latents[first, j])
                       for j in range(latents.shape[1])], dtype=np.float64)


def main() -> None:
    if any((OUT / name).exists() for name in ("calibration.json", "calibration_paths.npz", "calibration_paths.csv")):
        raise FileExistsError("Calibration artifact already exists")
    torch.set_num_threads(4)
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = json.loads(protocol_path.read_text())
    if protocol["data"]["calibration_ids"] != list(CAL) or protocol["direction"]["frames"] != list(FRAMES):
        raise ValueError("Protocol calibration IDs/frames mismatch")
    if (protocol["model"]["checkpoint_sha256"] != old.sha(old.MODEL / "ae.pt") or
        protocol["model"]["recipe_sha256"] != old.sha(old.MODEL / "recipe.json") or
        protocol["data"]["manifest_sha256"] != old.sha(old.MANIFEST)):
        raise ValueError("Protocol source/model hash mismatch")
    recipe = json.loads((old.MODEL / "recipe.json").read_text())
    bundle = old._load_ae_cache(old.MODEL / "ae.pt", recipe["config"], device="cpu")
    if (bundle["params"]["edge_mode"], bundle["params"]["node_feature_mode"]) != ("compact_stored", "normalized_delta"):
        raise ValueError("Unexpected frozen AE route")
    bundle["ae"].eval()
    manifest = json.loads(old.MANIFEST.read_text())
    if not set(CAL).issubset(set(manifest["split"]["heldout_development"])):
        raise ValueError("Calibration IDs outside declared development split")
    ids, p_values, progress_paths, latent_paths, rows, trajectory_hashes = [], [], [], [], [], {}
    for index in CAL:
        record = manifest["datasets"]["node_low"]["records"][index]
        path = Path(record["trajectory_path"])
        if record["source_index"] != index or old.sha(path) != record["trajectory_sha256"]:
            raise ValueError(f"Calibration source identity/hash mismatch {index}")
        original = torch.load(path, map_location="cpu", weights_only=False)[:51]
        if len(original) != 51:
            raise ValueError(f"Expected 51 physical frames for {index}")
        sides = directional_side_indices_from_box(original[0], quantile=.1)
        frames = [{"step": int(graph.time), "positions": graph.x.numpy(),
                   "box": np.asarray([graph.box.x1, graph.box.x2, graph.box.y1, graph.box.y2])}
                  for graph in original]
        metrics, curve, _, _ = measure(frames, sides)
        p = float(metrics["p_boundary_fit_10_50"])
        lx = curve["box_lx"].to_numpy(np.float64)
        progress = 1.0 - lx / lx[0]
        if np.any(np.diff(progress) < -1e-9):
            raise ValueError(f"Nonmonotone original box progress {index}")
        sim = old.load_one(bundle, manifest, "node_low", index)[:51]
        if len(sim) != 51:
            raise ValueError(f"Expected 51 encoded frames for {index}")
        z = np.stack([old.standard(bundle, sim, frame).numpy() for frame in range(51)])
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite latent path {index}")
        ids.append(index); p_values.append(p); progress_paths.append(progress); latent_paths.append(z)
        trajectory_hashes[str(index)] = record["trajectory_sha256"]
        for frame in range(51):
            rows.append({"trajectory_id": index, "frame": frame, "md_step": frame * 200,
                         "p_boundary_fit_10_50": p, "progress": float(progress[frame]),
                         **{f"z{j}": float(value) for j, value in enumerate(z[frame])}})
    ids = np.asarray(ids, dtype=np.int64); p_values = np.asarray(p_values, dtype=np.float64)
    progress_paths = np.stack(progress_paths); latent_paths = np.stack(latent_paths)
    sorted_ids = sorted(CAL, key=lambda index: (float(p_values[index - CAL[0]]), index))
    low_ids, high_ids = sorted_ids[:5], sorted_ids[-5:]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "calibration_paths.npz", ids=ids, p=p_values,
                        progress=progress_paths, z=latent_paths)
    pd.DataFrame(rows).to_csv(OUT / "calibration_paths.csv", index=False)
    old.dump(OUT / "calibration.json", {
        "source": "node_low", "model_seed": 123, "calibration_ids": list(CAL),
        "low_ids": low_ids, "high_ids": high_ids, "frames": list(FRAMES),
        "p_by_id": {str(index): float(p_values[index - CAL[0]]) for index in CAL},
        "trajectory_sha256_by_id": trajectory_hashes,
        "estimator": "fixed-frame0 q=.1 boundary side strain-time OLS frames10..50; exactly run_physical.measure",
        "progress": "1 - original physical box Lx(t)/Lx(0); not a model feature",
        "direction": "unit(mean high absolute z(c) - mean low absolute z(c)); no tangent orthogonalization",
        "model_sha256": old.sha(old.MODEL / "ae.pt"),
        "model_recipe_sha256": old.sha(old.MODEL / "recipe.json"),
        "manifest_sha256": old.sha(old.MANIFEST),
        "protocol_sha256": old.sha(protocol_path),
        "measure_script_sha256": old.sha(MEASURE_PATH),
        "directional_side_script_sha256": old.sha(Path(directional_side_indices_from_box.__code__.co_filename)),
        "calibration_paths_npz_sha256": old.sha(OUT / "calibration_paths.npz"),
        "calibration_paths_csv_sha256": old.sha(OUT / "calibration_paths.csv"),
        "calibration_script_sha256": old.sha(Path(__file__)), "job_id": os.environ.get("PBS_JOBID")})
    print(json.dumps({"calibration_ids": list(CAL), "low_ids": low_ids, "high_ids": high_ids},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
