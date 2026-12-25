"""Frozen paper split loaders for the mixed-temperature invariant AE study."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("LSS_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))

from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V
from hpc.experiments.paper_spatial_jepa_evidence_v2 import evaluate_v3 as E


SOURCES = ("node_mixed", "stiffness_mixed")
ROOT = V.ROOT
TRAIN_HASHES = (ROOT / "notebooks/results/paper_spatial_jepa_2d_v3"
                / "spatial_jepa_s123/raw_trajectory_hashes.json")
EVALUATION_HASHES = (ROOT / "notebooks/results/paper_spatial_jepa_evidence_v2"
                     / "heldout_raw_hashes.json")
MEAN_STRAINS = ROOT / "notebooks/results/lens_thermal_mean_v1/mean_strains.npz"


def _check_order(sims, first, last, frames):
    expected = [(source, ident) for source in SOURCES for ident in range(first, last + 1)]
    actual = [(str(sim[0].source_name), int(sim[0].source_sim_id)) for sim in sims]
    if actual != expected or any(len(sim) != frames for sim in sims):
        raise ValueError("Mixed-temperature network order or frame count changed")


def load(split: str):
    """Return original, normalized PyG trajectories and their verified raw-file identities.

    Train/validation retain 500 frames; evaluation retains the first 200 frames
    from each original trajectory. No reserved final-test networks are accessed.
    """
    if split in ("train", "validation"):
        first, last = (0, 59) if split == "train" else (60, 99)
        sims, hashes = V.J.load_raw(first, last)
        archive = json.loads(TRAIN_HASHES.read_text())[split]
        if hashes != archive:
            raise ValueError(f"Archived {split} trajectory identities changed")
        _check_order(sims, first, last, 500)
        return sims, hashes
    if split == "evaluation":
        archive = json.loads(EVALUATION_HASHES.read_text())
        sims = []
        hashes = {source: {} for source in SOURCES}
        for source in SOURCES:
            for ident in range(100, 200):
                sim, identity = E.load_network(source, ident)
                if identity != archive[source][str(ident)]:
                    raise ValueError(f"Archived evaluation trajectory changed: {source}/{ident}")
                sims.append(sim[:200])
                hashes[source][str(ident)] = identity
        _check_order(sims, 100, 199, 200)
        return sims, hashes
    raise ValueError(f"Unknown split: {split}")


def targets() -> dict[tuple[str, int], np.ndarray]:
    """Return archived three-run mean physical strains for analysis IDs only."""
    expected = {f"{source}_{ident}" for source in SOURCES for ident in range(100, 200)}
    with np.load(MEAN_STRAINS) as archive:
        if set(archive.files) != expected:
            raise ValueError("Mean-strain target identities changed")
        result = {}
        for source in SOURCES:
            for ident in range(100, 200):
                value = archive[f"{source}_{ident}"].copy()
                if value.shape != (200, 2) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid mean strains: {source}/{ident}")
                result[source, ident] = value
    return result
