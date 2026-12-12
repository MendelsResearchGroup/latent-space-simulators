"""Freeze and submit the two authorized post-fit latent probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub


HERE = ROOT / "hpc/experiments/mixed200_horizon_count"
BASE = ROOT / "notebooks/results/mixed200_horizon_count"
OUT = BASE / "latent_diagnostic_v1"
CODE = OUT / "code_v1"
CELLS = ["n10_h200_d2_s123", "n20_h100_d2_s123"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def prepare() -> dict:
    assert not OUT.exists(), OUT
    for tag in CELLS:
        done = json.loads((BASE / tag / "fit_completed.json").read_text())
        assert done["status"] == "completed"
        assert sha(BASE / tag / "ae.pt") == done["ae_sha256"]
    OUT.mkdir()
    CODE.mkdir()
    for source, name in (
        (HERE / "latent_diagnostic.py", "latent_diagnostic.py"),
        (HERE / "latent_diagnostic_protocol.json", "protocol.json"),
        (HERE / "latent_diagnostic.pbs", "latent_diagnostic.pbs"),
        (ROOT / "hpc/experiments/mini_temperature1000_linear_fit/thermal_metric.py", "thermal_metric.py"),
    ):
        shutil.copy2(source, CODE / name)
    (CODE / "cells.json").write_text(json.dumps(CELLS, indent=2) + "\n")
    files = {path.name: sha(path) for path in sorted(CODE.iterdir()) if path.is_file()}
    dump(CODE / "manifest.json", files)
    frozen_main = BASE / "code_v1/manifest.json"
    ledger = {
        "status": "prepared", "created_at": datetime.now(timezone.utc).isoformat(),
        "cells": CELLS, "probe_code_manifest_sha256": sha(CODE / "manifest.json"),
        "main_study_code_manifest_sha256": sha(frozen_main),
        "split_sha256": sha(BASE / "split.json"),
        "data_manifest_sha256": sha(BASE / "data_manifest.json"),
        "checkpoints": {
            tag: json.loads((BASE / tag / "fit_completed.json").read_text())
            for tag in CELLS
        },
    }
    dump(OUT / "job_ledger.json", ledger)
    return ledger


def submit() -> dict:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["status"] == "prepared" and ledger["cells"] == CELLS
    assert sha(CODE / "manifest.json") == ledger["probe_code_manifest_sha256"]
    assert all(sha(CODE / name) == expected for name, expected in json.loads((CODE / "manifest.json").read_text()).items())
    assert sha(BASE / "code_v1/manifest.json") == ledger["main_study_code_manifest_sha256"]
    assert sha(BASE / "split.json") == ledger["split_sha256"]
    assert sha(BASE / "data_manifest.json") == ledger["data_manifest_sha256"]
    for tag in CELLS:
        done = json.loads((BASE / tag / "fit_completed.json").read_text())
        assert done["status"] == "completed" and sha(BASE / tag / "ae.pt") == done["ae_sha256"]
    job = submit_qsub(["-J", "0-1%2", "-v", f"LSS_CODE_ROOT={CODE}", str(CODE / "latent_diagnostic.pbs")], host="zeus")
    ledger.update(status="submitted", array_job_id=job, submitted_at=datetime.now(timezone.utc).isoformat())
    dump(ledger_path, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.prepare == args.submit:
        parser.error("choose exactly one of --prepare or --submit")
    print(json.dumps(prepare() if args.prepare else submit(), indent=2, sort_keys=True))
