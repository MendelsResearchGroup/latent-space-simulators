"""Freeze and submit the three reduced-temperature AE learning-rate arms."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_ae_tuning"
OUT = ROOT / "notebooks/results/mixed200_reduced_ae_tuning"
CODE = OUT / "code_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    base = ROOT / protocol["base_frozen_code"]
    assert sha(base / "run.py") == protocol["base_run_sha256"]
    assert sha(base / "manifest.json") == protocol["base_manifest_sha256"]
    split = ROOT / protocol["split"]
    data = ROOT / protocol["data_manifest"]
    split_data = json.loads(split.read_text())
    assert split_data["sources"] == protocol["sources"]
    assert len(split_data["train_ids_by_count"]["20"]) == 20
    assert split_data["validation_ids"] == list(range(60, 80))
    assert split_data["development_ids"] == list(range(80, 120))
    manifest = json.loads(data.read_text())
    assert manifest["status"] == "complete"
    assert set(manifest["datasets"]) == set(protocol["sources"])
    grouping = ROOT / protocol["grouping_frozen_code"] / "run.py"
    baseline = ROOT / protocol["baseline"]
    assert json.loads((baseline / "completed.json").read_text())["status"] == "completed"
    OUT.mkdir(parents=True)
    CODE.mkdir()
    for name in ("protocol.json", "run.py", "run.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    files = {p.name: sha(p) for p in sorted(CODE.iterdir()) if p.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
    record = {"status": "prepared", "study": protocol["study"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "base_manifest_sha256": sha(base / "manifest.json"),
              "base_run_sha256": sha(base / "run.py"),
              "grouping_run_sha256": sha(grouping),
              "split_sha256": sha(split), "data_manifest_sha256": sha(data),
              "baseline_checkpoint_sha256": sha(baseline / "ae.pt"),
              "baseline_job_id": protocol["baseline_job_id"],
              "arms": list(protocol["arms"]), "jobs": {},
              "resources": protocol["resources"]}
    (OUT / "job_ledger.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def submit() -> dict:
    path = OUT / "job_ledger.json"
    record = json.loads(path.read_text())
    assert record["status"] in ("prepared", "partially_submitted")
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert sha(CODE / "manifest.json") == record["code_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    base = ROOT / protocol["base_frozen_code"]
    assert sha(base / "run.py") == record["base_run_sha256"]
    assert sha(base / "manifest.json") == record["base_manifest_sha256"]
    assert sha(ROOT / protocol["grouping_frozen_code"] / "run.py") == record["grouping_run_sha256"]
    assert sha(ROOT / protocol["split"]) == record["split_sha256"]
    assert sha(ROOT / protocol["data_manifest"]) == record["data_manifest_sha256"]
    assert sha(ROOT / protocol["baseline"] / "ae.pt") == record["baseline_checkpoint_sha256"]
    for arm in record["arms"]:
        if arm in record["jobs"]:
            continue
        env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={base},LSS_ARM={arm}"
        job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
        record["jobs"][arm] = job
        record["status"] = "partially_submitted"
        record["last_submission_at"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    record["status"] = "submitted"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
