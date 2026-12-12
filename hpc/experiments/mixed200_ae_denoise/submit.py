"""Freeze and submit the four-cell AE-only comparison via the shared PBS helper."""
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

HERE = ROOT / "hpc/experiments/mixed200_ae_denoise"
OUT = ROOT / "notebooks/results/mixed200_ae_denoise"
CODE = OUT / "code_v1"
SPLIT = ROOT / "notebooks/results/mixed200_horizon_count/split.json"
DATA = ROOT / "notebooks/results/mixed200_horizon_count/data_manifest.json"
THERMAL = ROOT / "hpc/experiments/mini_temperature1000_linear_fit/thermal_metric.py"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    split = json.loads(SPLIT.read_text())
    protocol = json.loads((HERE / "protocol.json").read_text())
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert all(max(split["train_ids_by_count"]["20"]) < 60 for _ in [0])
    assert len(protocol["cells"]) == 4 and all(cell["latent_dim"] == 2 for cell in protocol["cells"])
    CODE.mkdir()
    shutil.copytree(ROOT / "src/lss", CODE / "src/lss", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("protocol.json", "run.py", "run_cell.py", "collect.py", "run.pbs", "collect.pbs", "submit.py", "test_contract.py"):
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(THERMAL, CODE / "thermal_metric.py")
    manifest = {str(path.relative_to(CODE)): sha(path) for path in sorted(CODE.rglob("*")) if path.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    record = {"status": "prepared", "study": "mixed200_ae_denoise",
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "split_sha256": sha(SPLIT), "data_manifest_sha256": sha(DATA),
              "continuity_audit_sha256": sha(OUT / "continuity_audit.json"),
              "cells": protocol["cells"], "resources": protocol["resources"]}
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def submit() -> dict:
    ledger_path = OUT / "job_ledger.json"
    record = json.loads(ledger_path.read_text())
    assert record["status"] == "prepared"
    assert sha(CODE / "manifest.json") == record["code_manifest_sha256"]
    assert sha(SPLIT) == record["split_sha256"] and sha(DATA) == record["data_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    array = submit_qsub(["-J", "0-3%3", "-v", f"LSS_CODE_ROOT={CODE}", str(CODE / "run.pbs")], host="zeus")
    record["array_job_id"] = array
    record["status"] = "array_submitted"
    record["submitted_at"] = datetime.now(timezone.utc).isoformat()
    ledger_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
