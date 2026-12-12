"""Paths and strict source hashes for the AE20 between-original study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

_source = Path(__file__).resolve()
ROOT = (Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
        if "LSS_PROJECT_ROOT" in os.environ else
        _source.parents[4 if _source.parent.name == "code_snapshot" else 3])
OUT = ROOT / "notebooks/results/mini_temperature200_between_initial_ae20"
PRIOR = ROOT / "notebooks/results/mini_temperature200_between_initial_direction"
EARLY = ROOT / "notebooks/results/mini_temperature200_early_path"
MODEL_SRC = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort/code_snapshot/src"
FRAMES = ROOT / "notebooks/results/mini_temperature200_frames500"
ARCHIVED = FRAMES / "joint_low/test/per_network.csv"
DATA_MANIFEST = FRAMES / "data_manifest.json"
MODEL = FRAMES / "joint_low/ae.pt"
IDS = (92, 96, 89, 80, 94, 118)


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                allow_nan=False) + "\n")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def protocol() -> dict:
    result = read(OUT / "protocol.json")
    require(result["status"] == "declared_before_calibration_or_gradients" and
            result["cohort"]["ordered_ids"] == list(IDS) and
            result["model"]["checkpoint_sha256"] == sha(MODEL) and
            result["calibration"]["direction_ids"] == ["pc1_positive_p", "full_ols_positive_p",
                                                         "single_coordinate_positive_p"],
            "AE20 direction declaration changed")
    return result
