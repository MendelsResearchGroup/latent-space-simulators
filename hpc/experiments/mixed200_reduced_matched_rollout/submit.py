"""Freeze and submit the approved matched two-frame pilot."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_matched_rollout"
OUT = ROOT / "notebooks/results/mixed200_reduced_matched_rollout"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "common.py", "latent.py", "direct.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    base = ROOT / protocol["frozen_base_code"]
    baseline = ROOT / protocol["baseline_ae"]
    assert sha(base / "run.py") == protocol["frozen_base_run_sha256"]
    assert sha(baseline) == protocol["baseline_ae_sha256"]
    assert json.loads(baseline.parent.joinpath("completed.json").read_text())["status"] == "completed"
    split = ROOT / protocol["split"]
    data = ROOT / protocol["data_manifest"]
    split_data = json.loads(split.read_text())
    assert split_data["sources"] == protocol["sources"]
    assert len(split_data["train_ids_by_count"]["20"]) == 20
    assert split_data["validation_ids"] == list(range(60,80))
    assert split_data["development_ids"] == list(range(80,120))
    manifest = json.loads(data.read_text())
    assert manifest["status"] == "complete"
    for source in protocol["sources"]:
        entry = manifest["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE/name, CODE/name)
    hashes = {name: sha(CODE/name) for name in FILES}
    write(CODE/"manifest.json", hashes)
    record = {"status": "prepared", "study": protocol["study"], "arms": ["latent", "direct"],
        "jobs": {}, "prepared_at": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE/"manifest.json"),
        "base_run_sha256": sha(base/"run.py"), "baseline_checkpoint_sha256": sha(baseline),
        "split_sha256": sha(split), "data_manifest_sha256": sha(data),
        "data_cache_sha256": {source: manifest["datasets"][source]["cache_sha256"]
                              for source in protocol["sources"]},
        "resources": protocol["resources"]}
    write(OUT/"job_ledger.json", record)
    return record


def submit() -> dict:
    path = OUT/"job_ledger.json"
    record = json.loads(path.read_text())
    assert record["status"] in ("prepared", "partially_submitted")
    protocol = json.loads((CODE/"protocol.json").read_text())
    assert sha(CODE/"manifest.json") == record["code_manifest_sha256"]
    for name, digest in json.loads((CODE/"manifest.json").read_text()).items():
        assert sha(CODE/name) == digest, name
    base = ROOT/protocol["frozen_base_code"]
    assert sha(base/"run.py") == record["base_run_sha256"]
    assert sha(ROOT/protocol["baseline_ae"]) == record["baseline_checkpoint_sha256"]
    assert sha(ROOT/protocol["split"]) == record["split_sha256"]
    assert sha(ROOT/protocol["data_manifest"]) == record["data_manifest_sha256"]
    for arm in record["arms"]:
        if arm in record["jobs"]:
            continue
        env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={base},LSS_ARM={arm}"
        job = submit_qsub(["-v", env, str(CODE/"run.pbs")], host="zeus")
        record["jobs"][arm] = job
        record["status"] = "partially_submitted"
        record["last_submission_at"] = datetime.now(timezone.utc).isoformat()
        write(path, record)
    record["status"] = "submitted"
    write(path, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
