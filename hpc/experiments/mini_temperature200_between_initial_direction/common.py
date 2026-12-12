"""Paths and exact-hash utilities for the queued AE1 direction study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = (Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
        if "LSS_PROJECT_ROOT" in os.environ else Path(__file__).resolve().parents[3])
OUT = ROOT / "notebooks/results/mini_temperature200_between_initial_direction"
PRIOR = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort"
EARLY = ROOT / "notebooks/results/mini_temperature200_early_path"
ACQUISITION = OUT / "reference_acquisition"


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def declared_protocol() -> dict:
    protocol = json.loads((OUT / "protocol.json").read_text())
    if protocol["status"] != "declared_before_reference_acquisition_or_design_preparation" or \
       protocol["cohort"]["ordered_ids"] != [92, 96, 89, 80, 94, 118] or \
       protocol["model"]["seed"] != 456 or \
       protocol["selection"]["logical_interventions"] != 48 or \
       protocol["selection"]["baseline_conditions"] != 6:
        raise ValueError("Between-original direction declaration changed")
    analysis = protocol["analysis"]
    if sha(analysis["path"]) != analysis["sha256"]:
        raise ValueError("Frozen calibration/cohort analysis changed")
    return protocol
