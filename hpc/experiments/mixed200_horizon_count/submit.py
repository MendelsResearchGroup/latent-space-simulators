"""Freeze the 12-cell study; submit its shared PBS array only with --submit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from split import write_split


HERE = ROOT / "hpc/experiments/mixed200_horizon_count"
OUT = ROOT / "notebooks/results/mixed200_horizon_count"
CODE = OUT / "code_v1"
BASELINE = ROOT / "notebooks/results/all4_coverage_1000/all4_twenty_each_retry_v5_validation30"
DATA = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cells() -> list[dict]:
    matrix = [
        {"count": count, "horizon": horizon, "latent_dim": 2, "seed": 123}
        for count in (10, 20, 40) for horizon in (50, 100, 200)
    ]
    matrix += [{"count": 20, "horizon": 100, "latent_dim": 2, "seed": seed} for seed in (456, 786)]
    matrix.append({"count": 20, "horizon": 100, "latent_dim": 4, "seed": 123})
    assert len(matrix) == 12
    return matrix


def snapshot() -> dict:
    if OUT.exists():
        assert {path.name for path in OUT.iterdir()} <= {"old_checkpoint_rescore.json"}, OUT
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    shutil.copy2(DATA, OUT / "data_manifest.json")
    write_split(OUT / "data_manifest.json", OUT / "split.json")
    shutil.copytree(ROOT / "src/lss", CODE / "src/lss", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("protocol.json", "split.py", "train.py", "evaluate.py", "collect.py", "run_cell.py", "run.pbs", "collect.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(ROOT / "hpc/experiments/mini_temperature200_frames500/train.py", CODE / "base_train.py")
    shutil.copy2(ROOT / "hpc/experiments/mini_temperature1000_linear_fit/thermal_metric.py", CODE / "thermal_metric.py")
    recipe_dir = CODE / "baseline_recipe"
    recipe_dir.mkdir()
    for name in ("recipe.json", "propagator_recipe.json"):
        shutil.copy2(BASELINE / name, recipe_dir / name)
    (CODE / "cells.json").write_text(json.dumps(cells(), indent=2, sort_keys=True) + "\n")
    manifest = {str(path.relative_to(CODE)): sha(path) for path in sorted(CODE.rglob("*")) if path.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    record = {
        "status": "prepared", "created_at": datetime.now(timezone.utc).isoformat(),
        "study": "mixed200_horizon_count", "code_manifest_sha256": sha(CODE / "manifest.json"),
        "protocol_sha256": sha(CODE / "protocol.json"), "split_sha256": sha(OUT / "split.json"),
        "data_manifest_sha256": sha(OUT / "data_manifest.json"), "cells": cells(),
        "resources": {"queue": "mendels_q", "placement": "place=free:shared", "ncpus": 8,
                      "mem_gb": 16, "walltime": "08:00:00", "array_concurrency": 4},
    }
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def refresh_prepared() -> dict:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["status"] == "prepared" and not (OUT / "task_status.csv").exists()
    for name in ("protocol.json", "split.py", "train.py", "evaluate.py", "collect.py", "run_cell.py", "run.pbs", "collect.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    manifest = {str(path.relative_to(CODE)): sha(path) for path in sorted(CODE.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    ledger["code_manifest_sha256"] = sha(CODE / "manifest.json")
    ledger["protocol_sha256"] = sha(CODE / "protocol.json")
    ledger["refreshed_at"] = datetime.now(timezone.utc).isoformat()
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    return ledger


def submit() -> dict:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["status"] == "prepared" and ledger["cells"] == cells()
    assert sha(CODE / "manifest.json") == ledger["code_manifest_sha256"]
    files = json.loads((CODE / "manifest.json").read_text())
    assert all(sha(CODE / name) == expected for name, expected in files.items())
    assert sha(OUT / "split.json") == ledger["split_sha256"]
    assert sha(OUT / "data_manifest.json") == ledger["data_manifest_sha256"]
    env = f"LSS_CODE_ROOT={CODE}"
    array = submit_qsub(["-J", "0-11%4", "-v", env, str(CODE / "run.pbs")], host="zeus")
    ledger["array_job_id"] = array
    ledger["status"] = "array_submitted"
    ledger["submitted_at"] = datetime.now(timezone.utc).isoformat()
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    collector = submit_qsub(["-W", f"depend=afterany:{array}", "-v", env,
                             str(CODE / "collect.pbs")], host="zeus")
    ledger["collector_job_id"] = collector
    ledger["status"] = "submitted"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    return ledger


def submit_collector_only() -> dict:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["status"] == "array_submitted" and "array_job_id" in ledger
    assert "collector_job_id" not in ledger
    array = ledger["array_job_id"]
    collector = submit_qsub(["-W", f"depend=afterany:{array}", "-v", f"LSS_CODE_ROOT={CODE}",
                             str(CODE / "collect.pbs")], host="zeus")
    ledger["collector_job_id"] = collector
    ledger["collector_submission_source_sha256"] = sha(HERE / "submit.py")
    ledger["collector_submission_recovery"] = "Initial afteranyarray dependency was rejected by PBS (qsub exit 2); resumed with afterany on the full array ID without resubmitting the array."
    ledger["status"] = "submitted"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--refresh-prepared", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--collector-only", action="store_true")
    args = parser.parse_args()
    if sum((args.prepare, args.refresh_prepared, args.submit, args.collector_only)) != 1:
        parser.error("choose exactly one of --prepare, --refresh-prepared, --submit or --collector-only")
    result = snapshot() if args.prepare else refresh_prepared() if args.refresh_prepared else submit() if args.submit else submit_collector_only()
    print(json.dumps(result, indent=2, sort_keys=True))
