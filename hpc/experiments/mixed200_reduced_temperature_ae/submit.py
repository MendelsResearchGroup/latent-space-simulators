"""Freeze the one-cell reduced-temperature experiment and submit through zeus."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_temperature_ae"
OUT = ROOT / "notebooks/results/mixed200_reduced_temperature_ae"
CODE = OUT / "code_v1"
BASE = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
DATA_AUDIT = ROOT / "hpc/experiments/mini_temperature200_frames500/prepare.py"
SPLIT = ROOT / "notebooks/results/mixed200_horizon_count/split.json"
OLD_DATA = ROOT / "notebooks/results/mixed200_horizon_count/data_manifest.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    split = json.loads(SPLIT.read_text())
    assert sha(BASE / "run.py") == protocol["base_run_sha256"]
    assert sha(BASE / "manifest.json") == protocol["base_manifest_sha256"]
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    OUT.mkdir(parents=True)
    CODE.mkdir()
    for name in ("protocol.json", "run.py", "run.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(DATA_AUDIT, CODE / "prepare_base.py")
    files = {str(p.relative_to(CODE)): sha(p) for p in sorted(CODE.rglob("*")) if p.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
    record = {"status": "prepared", "study": protocol["study"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "base_manifest_sha256": sha(BASE / "manifest.json"),
              "base_run_sha256": sha(BASE / "run.py"),
              "split_sha256": sha(SPLIT), "old_data_manifest_sha256": sha(OLD_DATA),
              "baseline_job_id": "4797733[].zeus-master", "baseline_cell": "h499_d2_raw_s123",
              "cell": protocol["cell"], "resources": protocol["resources"]}
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def submit() -> dict:
    path = OUT / "job_ledger.json"
    record = json.loads(path.read_text())
    assert record["status"] == "prepared"
    assert sha(CODE / "manifest.json") == record["code_manifest_sha256"]
    assert sha(BASE / "manifest.json") == record["base_manifest_sha256"]
    assert sha(BASE / "run.py") == record["base_run_sha256"]
    assert sha(SPLIT) == record["split_sha256"] and sha(OLD_DATA) == record["old_data_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={BASE}"
    job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
    record["job_id"] = job
    record["status"] = "submitted"
    record["submitted_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
