#!/usr/bin/env python3
"""Freeze the post-fit evaluator independently of the already running AE."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mini_temperature200_bend_scaling"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/code_eval_v3"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    names = ("evaluate.py", "evaluate.pbs", "freeze_evaluation.py")
    for name in names:
        shutil.copy2(HERE / name, OUT / name)
    (OUT / "manifest.json").write_text(json.dumps({
        "files": {name: sha(OUT / name) for name in names},
        "base_code_manifest_sha256": sha(BASE / "manifest.json"),
        "fit_snapshot_manifest_sha256": sha(OUT.parent / "code_v1/manifest.json"),
        "data_manifest_sha256": sha(ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"),
    }, indent=2, sort_keys=True) + "\n")
    print(sha(OUT / "manifest.json"))


if __name__ == "__main__":
    main()
