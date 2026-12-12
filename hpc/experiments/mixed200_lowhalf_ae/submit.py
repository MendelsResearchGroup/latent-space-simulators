"""Freeze and submit only the two lower-half-T raw AE cells."""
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

HERE = ROOT / "hpc/experiments/mixed200_lowhalf_ae"
OUT = ROOT / "notebooks/results/mixed200_lowhalf_ae"
CODE = OUT / "code_v1"
BASE = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
DATA = ROOT / "notebooks/results/mixed200_horizon_count/data_manifest.json"
SPLIT = OUT / "split.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze() -> dict:
    assert OUT.exists() and SPLIT.exists() and not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    split = json.loads(SPLIT.read_text())
    assert len(protocol["cells"]) == 2 and all(cell["latent_dim"] == 2 and cell["target"] == "raw"
                                              for cell in protocol["cells"])
    assert sha(BASE / "run.py") == protocol["base_run_sha256"]
    assert sha(BASE / "manifest.json") == protocol["base_manifest_sha256"]
    assert len(split["train_ids_by_count"]["20"]) == 20 and len(split["validation_ids"]) == 13
    assert split["development_ids"] == list(range(80, 120))
    CODE.mkdir()
    for name in ("protocol.json", "split.py", "run_low.py", "run.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    files = {str(path.relative_to(CODE)): sha(path) for path in sorted(CODE.rglob("*")) if path.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
    record = {"status": "prepared", "prepared_at": datetime.now(timezone.utc).isoformat(),
              "cells": protocol["cells"], "resources": protocol["resources"],
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "base_manifest_sha256": sha(BASE / "manifest.json"),
              "base_run_sha256": sha(BASE / "run.py"),
              "split_sha256": sha(SPLIT), "data_manifest_sha256": sha(DATA),
              "all_temperature_baseline_job_id": "4797733[].zeus-master",
              "comparison_note": "Existing all-T raw baselines use all-T validation; this is a full-recipe comparison, not an isolated training-temperature causal ablation."}
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def submit() -> dict:
    ledger_path = OUT / "job_ledger.json"
    record = json.loads(ledger_path.read_text())
    assert record["status"] == "prepared"
    assert sha(CODE / "manifest.json") == record["code_manifest_sha256"]
    assert sha(BASE / "manifest.json") == record["base_manifest_sha256"]
    assert sha(BASE / "run.py") == record["base_run_sha256"]
    assert sha(SPLIT) == record["split_sha256"] and sha(DATA) == record["data_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={BASE}"
    array = submit_qsub(["-J", "0-1%2", "-v", env, str(CODE / "run.pbs")], host="zeus")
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
