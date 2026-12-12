#!/usr/bin/env python3
"""Freeze the bounded count-40 AE run and submit it through the shared helper."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from hpc.submission import submit_qsub


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mini_temperature200_bend_scaling"
OUT = ROOT / "notebooks/results/mini_temperature200_bend_scaling"
CODE = OUT / "code_v1"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main() -> None:
    assert BASE.joinpath("manifest.json").is_file()
    assert not CODE.exists()
    CODE.mkdir(parents=True)
    for name in ("run.py", "fit.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    files = {name: digest(CODE / name) for name in ("run.py", "fit.pbs", "submit.py")}
    (CODE / "manifest.json").write_text(json.dumps({
        "files": files,
        "base_code_manifest_sha256": digest(BASE / "manifest.json"),
        "base_runner_sha256": digest(BASE / "train.py"),
        "baseline_checkpoint_sha256": digest(ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/ae.pt"),
        "baseline_recipe_sha256": digest(ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/recipe.json"),
        "data_manifest_sha256": digest(ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"),
    }, indent=2, sort_keys=True) + "\n")
    env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={BASE}"
    job = submit_qsub(["-v", env, str(CODE / "fit.pbs")], host="local")
    (OUT / "jobs.json").write_text(json.dumps({
        "status": "submitted", "job_id": job,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "snapshot": str(CODE.relative_to(ROOT)),
        "manifest_sha256": digest(CODE / "manifest.json"),
        "resource": {"queue": "mendels_q", "placement": "place=free:shared", "ncpus": 8, "mem": "16gb"},
        "evaluation": "post-fit only; calibration60-79 and evaluation80-119 unchanged by fitting",
    }, indent=2, sort_keys=True) + "\n")
    print(job)


if __name__ == "__main__":
    main()
