#!/usr/bin/env python3
"""Run the frozen tiny-edge AE on the 200-MD cache, frames 0..199 only.

This is deliberately an adapter, not a second implementation of the pilot:
it imports the immutable completed runner and changes only the data manifest,
result root, and explicit trajectory prefix.  The saved static tensors are
post-fit provenance only and never enter training or checkpoint selection.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(os.environ["LSS_CODE_ROOT"])
OUT = ROOT / "notebooks/results/tiny_edge_mlp_200"
PREFIX_FRAMES = 200


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_legacy():
    path = CODE / "legacy_run.py"
    spec = importlib.util.spec_from_file_location("tiny_edge_mlp_legacy", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def truncate_trajectory(trajectory):
    if len(trajectory) < PREFIX_FRAMES:
        raise ValueError(f"Expected at least {PREFIX_FRAMES} frames, got {len(trajectory)}.")
    return trajectory[:PREFIX_FRAMES]


def main() -> None:
    legacy = load_legacy()
    legacy.OUT = OUT
    legacy.FROZEN = CODE
    legacy_path = CODE / "legacy_run.py"
    tiny_path = CODE / "tiny_edge_ae.py"
    os.environ["LSS_TINY_MODEL_PATH"] = str(tiny_path)

    original_resolve = legacy.resolve_train_val_test
    heldout = None

    def resolve_prefix(*args, **kwargs):
        nonlocal heldout
        train, validation, test, info = original_resolve(*args, **kwargs)
        train = [truncate_trajectory(item) for item in train]
        validation = [truncate_trajectory(item) for item in validation]
        test = [truncate_trajectory(item) for item in test]
        # The legacy pilot asks for development IDs as its validation component
        # during final post-fit evaluation; retain exactly that already-resolved
        # list so no second cache load is needed for static provenance.
        if len(validation) == 160 and not train and not test:
            heldout = validation
        return train, validation, test, info

    legacy.resolve_train_val_test = resolve_prefix
    legacy.main()
    if heldout is None:
        raise RuntimeError("The held-out 40..119 trajectories were not resolved.")

    seed = int(os.environ["LSS_SEED"])
    folder = OUT / f"seed{seed}"
    static_rows = []
    zero_delta_max_abs = 0.0
    for source in legacy.SOURCES:
        source_sims = [item for item in heldout if str(item[0].source_name) == source]
        if len(source_sims) != len(legacy.HELDOUT_IDS):
            raise ValueError(f"Expected 80 {source} held-out trajectories, got {len(source_sims)}.")
        for trajectory_id, simulation in zip(legacy.HELDOUT_IDS, source_sims):
            batch = legacy.batch_delta_graphs(
                [simulation], [(0, 0)], pos_dim=2, device="cpu",
                node_feature_mode="normalized_delta", edge_mode="compact_stored",
            )
            zero_delta_max_abs = max(zero_delta_max_abs, float(batch["edge_attr"].abs().max()))
            static_rows.append({
                "source": source,
                "trajectory_id": trajectory_id,
                "ref_edge": batch["ref_edge_attr"].detach().cpu().clone(),
            })
    if zero_delta_max_abs != 0.0:
        raise ValueError(f"Frame-zero evolving edge features must be zero; max abs={zero_delta_max_abs}.")
    torch.save(static_rows, folder / "static_inputs.pt")
    metadata = {
        "schema": "list[{source: str, trajectory_id: int, ref_edge: Tensor[E,4]}]",
        "feature_order": ["ref_dx", "ref_dy", "ref_length", "ref_stiffness"],
        "edge_multiplicity": "original compact_stored edge rows; no orientation duplication",
        "frame": 0,
        "heldout_ids": legacy.HELDOUT_IDS,
        "sources": list(legacy.SOURCES),
        "zero_delta_edge_max_abs": zero_delta_max_abs,
        "count": len(static_rows),
        "sha256": sha(folder / "static_inputs.pt"),
    }
    (folder / "static_inputs_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    recipe_path = folder / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    recipe.update({
        "study": "tiny_edge_mlp_200",
        "data_family": "mini_temperature200_frames500 low-T cache",
        "frames": "frames 0..199 only; 200 MD steps/frame",
        "frame_prefix": [0, 199],
        "cached_source_frames": 500,
        "adapter_sha256": sha(Path(__file__)),
        "legacy_runner_sha256": sha(legacy_path),
        "tiny_model_sha256": sha(tiny_path),
        "data_manifest_sha256": sha(CODE / "data_manifest.json"),
        "static_inputs": metadata,
    })
    recipe_path.write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n")
    completed_path = folder / "completed.json"
    completed = json.loads(completed_path.read_text())
    completed["static_inputs_sha256"] = metadata["sha256"]
    completed["static_inputs_count"] = metadata["count"]
    completed_path.write_text(json.dumps(completed, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
