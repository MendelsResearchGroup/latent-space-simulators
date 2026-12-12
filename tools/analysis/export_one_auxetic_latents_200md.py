#!/usr/bin/env python3
"""Export selected 200-frame paths from the frozen low-T one-network AE."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("LSS_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
FROZEN = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6"
for source_root in (FROZEN / "src", ROOT / "src", ROOT.parent / "MetaForge/src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from lss.dynamics.experiment import _load_ae_cache, resolve_train_val_test
from lss.dynamics.simulation import batch_delta_graphs


RUN = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/narrative03_200md"
OUTPUT = OUT / "one_auxetic_latents.csv"
PROVENANCE = OUT / "one_auxetic_latents_provenance.json"
SEED = 456
FRAMES = tuple(range(21))
BATCH_SIZE = 32
SELECTED = {
    "node_low": (80, 97, 103, 111, 116),
    "stiffness_low": (86, 90, 98, 100, 119),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def heldout(result: dict, manifest: dict, source_name: str, ids: tuple[int, ...]) -> list:
    entry = manifest["datasets"][source_name]
    component = {
        "name": source_name,
        "label": source_name,
        "path": entry["cache_path"],
        "train_count": 0,
        "val_count": len(ids),
        "split_indices": {"train": [], "val": list(ids), "test": []},
    }
    source = {
        "name": source_name,
        "label": source_name,
        "path": entry["cache_path"],
        "dataset_name": source_name,
        "source_name": source_name,
        "coordinate_normalization": "position_normalization",
        "dataset_mixture": [component],
    }
    _, simulations, _, _ = resolve_train_val_test(source, result["params"], split_seed=123)
    observed = tuple(int(simulation[0].source_sim_id) for simulation in simulations)
    if observed != ids:
        raise ValueError(f"Graph-ID mismatch for {source_name}: expected {ids}, got {observed}.")
    return simulations


def encode_batch(result: dict, simulations: list, rows: list[tuple[int, int]]) -> np.ndarray:
    params, normalizers = result["params"], result["normalizers"]
    packed = batch_delta_graphs(
        simulations, rows, pos_dim=2, device="cpu",
        node_feature_mode=params["node_feature_mode"], edge_mode=params["edge_mode"],
    )
    node = (packed["node_feature"] - normalizers["node_feature_mean"]) / normalizers["node_feature_std"]
    edge = (packed["edge_attr"] - normalizers["edge_mean"]) / normalizers["edge_std"]
    ref_edge = (packed["ref_edge_attr"] - normalizers.get("ref_edge_mean", normalizers["edge_mean"])) / normalizers.get("ref_edge_std", normalizers["edge_std"])
    z, _ = result["ae"].encode(node, packed["ref_pos"], edge, ref_edge, packed["edge_index"], packed["batch"])
    if z.shape != (len(rows), 2) or not torch.isfinite(z).all():
        raise ValueError(f"Invalid batched latent shape {tuple(z.shape)}.")
    return z.detach().cpu().numpy()


def main() -> None:
    if OUTPUT.exists() or PROVENANCE.exists():
        raise FileExistsError("Refusing to overwrite an existing auxetic latent export.")
    for path in (RUN / "ae.pt", RUN / "recipe.json", RUN / "completed.json", RUN / "initial_latents.csv", BASE / "data_manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    recipe = json.loads((RUN / "recipe.json").read_text())
    completed = json.loads((RUN / "completed.json").read_text())
    if recipe["seed"] != SEED or completed["seed"] != SEED:
        raise ValueError("Exporter is restricted to frozen low-T-only seed456.")
    if tuple(recipe["heldout_development_ids"]) != tuple(range(40, 120)):
        raise ValueError("Frozen heldout-development split no longer matches the recorded recipe.")
    if completed["checkpoint_sha256"] != sha256(RUN / "ae.pt"):
        raise ValueError("Checkpoint hash does not match frozen completed record.")
    if recipe["mixed_temperature_exposure"] or recipe["response_used_for_training_or_selection"]:
        raise ValueError("Frozen-run provenance contract failed.")

    manifest = json.loads((BASE / "data_manifest.json").read_text())
    if sha256(BASE / "data_manifest.json") != recipe["data_manifest_sha256"]:
        raise ValueError("Data manifest hash does not match the frozen recipe.")
    result = _load_ae_cache(RUN / "ae.pt", dict(recipe["config"]), device="cpu")
    result["ae"].eval()

    rows: list[dict] = []
    with torch.no_grad():
        for source_name, ids in SELECTED.items():
            simulations = heldout(result, manifest, source_name, ids)
            for trajectory_id, simulation in zip(ids, simulations):
                if len(simulation) < len(FRAMES):
                    raise ValueError(f"Insufficient stored frames for {source_name}/{trajectory_id}.")
            requested = [(simulation_index, frame) for simulation_index in range(len(simulations)) for frame in FRAMES]
            latent = np.concatenate([
                encode_batch(result, simulations, requested[start:start + BATCH_SIZE])
                for start in range(0, len(requested), BATCH_SIZE)
            ])
            for row_index, (simulation_index, frame) in enumerate(requested):
                trajectory_id = ids[simulation_index]
                z = latent[row_index]
                rows.append({
                    "seed": SEED, "source": source_name, "trajectory_id": trajectory_id,
                    "frame": frame, "md_step": 200 * frame,
                    "z0": float(z[0]), "z1": float(z[1]),
                })
            print(f"encoded {source_name}: {len(requested)} graph-frames", flush=True)

    table = pd.DataFrame(rows)
    expected = len(FRAMES) * sum(len(ids) for ids in SELECTED.values())
    if len(table) != expected or table.duplicated(["source", "trajectory_id", "frame"]).any():
        raise ValueError(f"Coverage failure: expected {expected} unique rows, got {len(table)}.")
    per_source = table.groupby("source", sort=True).size().to_dict()
    if per_source != {name: len(ids) * len(FRAMES) for name, ids in SELECTED.items()}:
        raise ValueError(f"Unexpected source coverage: {per_source}.")

    initial = pd.read_csv(RUN / "initial_latents.csv")
    exported_zero = table.loc[table.frame == 0, ["source", "trajectory_id", "z0", "z1"]]
    reference_zero = initial.loc[
        initial.source.isin(SELECTED) & initial.trajectory_id.isin(sum((list(ids) for ids in SELECTED.values()), [])),
        ["source", "trajectory_id", "z0", "z1"],
    ]
    merged = exported_zero.merge(reference_zero, on=["source", "trajectory_id"], suffixes=("_export", "_initial"), validate="one_to_one")
    if len(merged) != 10:
        raise ValueError(f"Expected 10 frame-zero reference matches, got {len(merged)}.")
    frame0_max_abs_error = float(np.abs(merged[["z0_export", "z1_export"]].to_numpy() - merged[["z0_initial", "z1_initial"]].to_numpy()).max())
    if frame0_max_abs_error > 1e-6:
        raise ValueError(f"Frame-zero parity failure: max abs error {frame0_max_abs_error}.")

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    provenance = {
        "status": "complete",
        "exporter": str(Path(__file__).relative_to(ROOT)),
        "exporter_sha256": sha256(Path(__file__)),
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
        "rows": len(table),
        "frames": [0, 20],
        "frame_count": len(FRAMES),
        "selected_ids": {name: list(ids) for name, ids in SELECTED.items()},
        "per_source_rows": per_source,
        "checkpoint": str((RUN / "ae.pt").relative_to(ROOT)),
        "checkpoint_sha256": sha256(RUN / "ae.pt"),
        "recipe_sha256": sha256(RUN / "recipe.json"),
        "completed_sha256": sha256(RUN / "completed.json"),
        "data_manifest_sha256": sha256(BASE / "data_manifest.json"),
        "initial_latents_sha256": sha256(RUN / "initial_latents.csv"),
        "frame0_initial_latents_max_abs_error": frame0_max_abs_error,
        "graph_id_verification": "source_sim_id exactly matched each requested ID in the frozen cached heldout split",
        "coordinate_preprocessing": "frozen checkpoint normalizers and canonical encode_frame_latent; no physical inversion required for latents",
        "response_used_for_export": False,
        "response_based_example_selection": True,
        "response_selection_note": "The ten requested auxetic examples were selected externally for the narrative; response was not passed to the encoder and was not used in frozen training or checkpoint selection.",
        "mixed_temperature_exposure": False,
        "final_test_used": False,
    }
    PROVENANCE.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
