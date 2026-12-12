"""Freeze the scoped one-trajectory AE runner and submit three seed jobs."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_one_ae"
OUT = ROOT / "notebooks/results/mixed200_reduced_one_ae"
CODE = OUT / "code_v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paths() -> dict[str, Path]:
    protocol = json.loads((HERE / "protocol.json").read_text())
    return {"data_manifest": ROOT / protocol["data_manifest"],
            "reference_split": ROOT / protocol["reference_split"],
            "frozen_base_run": ROOT / protocol["frozen_base"] / "run.py",
            "frozen_base_manifest": ROOT / protocol["frozen_base"] / "manifest.json"}


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    data = json.loads(paths()["data_manifest"].read_text())
    split = json.loads(paths()["reference_split"].read_text())
    assert protocol["train_ids_per_source"] == [59]
    assert 59 in split["train_ids_by_count"]["20"]
    for name in protocol["sources"]:
        first_middle = next(i for i in split["train_ids_by_count"]["20"]
                            if float(data["datasets"][name]["records"][i]["temperature_K"]) == 2.0)
        assert first_middle == 59
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["sources"] == protocol["sources"]
    assert protocol["seeds"] == [123, 456, 786]
    assert sha(paths()["frozen_base_run"]) == protocol["frozen_base_run_sha256"]
    for name in protocol["sources"]:
        assert float(data["datasets"][name]["records"][59]["temperature_K"]) == 2.0
        entry = data["datasets"][name]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    shutil.copytree(ROOT / "src/lss", CODE / "src/lss", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("protocol.json", "run.py", "run.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(ROOT / "hpc/experiments/mini_temperature1000_linear_fit/thermal_metric.py", CODE / "thermal_metric.py")
    contents = {str(path.relative_to(CODE)): sha(path) for path in sorted(CODE.rglob("*")) if path.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n")
    record = {"study": protocol["study"], "status": "prepared",
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "input_sha256": {key: sha(value) for key, value in paths().items()},
              "seeds": protocol["seeds"], "train_ids_per_source": [59],
              "validation_ids": split["validation_ids"], "development_ids": split["development_ids"],
              "resources": protocol["resources"]}
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def submit() -> dict:
    ledger = OUT / "job_ledger.json"
    record = json.loads(ledger.read_text())
    assert record["status"] == "prepared"
    assert sha(CODE / "manifest.json") == record["code_manifest_sha256"]
    assert {key: sha(value) for key, value in paths().items()} == record["input_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    job_id = submit_qsub(["-J", "0-2%3", "-v", f"LSS_CODE_ROOT={CODE}", str(CODE / "run.pbs")], host="zeus")
    record.update(status="array_submitted", array_job_id=job_id,
                  submitted_at=datetime.now(timezone.utc).isoformat())
    ledger.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
