"""Freeze and submit the one-arm graph-smoothed residual diagnostic."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_spatial_loss"
OUT = ROOT / "notebooks/results/mixed200_reduced_spatial_loss"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "run.py", "run.pbs", "submit.py", "checks.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def verify_snapshot(folder: Path, expected: str) -> None:
    assert sha(folder / "manifest.json") == expected
    for name, digest in json.loads((folder / "manifest.json").read_text()).items():
        assert sha(folder / name) == digest


def inputs(protocol: dict) -> dict:
    for stem in ("baseline_ae", "baseline_prop"):
        assert sha(ROOT / protocol[stem]) == protocol[f"{stem}_sha256"]
    for stem in ("full200", "matched", "base"):
        verify_snapshot(ROOT / protocol[f"{stem}_frozen_code"],
                        protocol[f"{stem}_code_manifest_sha256"])
    split_path = ROOT / protocol["split"]
    manifest_path = ROOT / protocol["data_manifest"]
    split = json.loads(split_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    assert manifest["status"] == "complete"
    for source in protocol["sources"]:
        entry = manifest["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    audit = ROOT / protocol["loss_audit_receipt"]
    receipt = json.loads(audit.read_text())
    assert receipt["partitions"] == {"train": 40, "validation": 40}
    assert receipt["baseline_ae_sha256"] == protocol["baseline_ae_sha256"]
    assert receipt["baseline_prop_sha256"] == protocol["baseline_prop_sha256"]
    return {"split_sha256": sha(split_path), "data_manifest_sha256": sha(manifest_path),
            "baseline_ae_sha256": protocol["baseline_ae_sha256"],
            "baseline_prop_sha256": protocol["baseline_prop_sha256"],
            "loss_audit_receipt_sha256": sha(audit)}


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    write(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "prepared", "study": protocol["study"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "arms": protocol["arms"], "jobs": {}, "resources": protocol["resources"], **evidence}
    write(OUT / "job_ledger.json", ledger)
    return ledger


def submit() -> dict:
    path = OUT / "job_ledger.json"
    ledger = json.loads(path.read_text())
    assert ledger["status"] in ("prepared", "partially_submitted")
    verify_snapshot(CODE, ledger["code_manifest_sha256"])
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[key] == value for key, value in inputs(protocol).items())
    for arm in ledger["arms"]:
        if arm in ledger["jobs"]:
            continue
        env = (f"LSS_CODE_ROOT={CODE},"
               f"LSS_FULL200_CODE={ROOT / protocol['full200_frozen_code']},"
               f"LSS_MATCHED_CODE={ROOT / protocol['matched_frozen_code']},"
               f"LSS_BASE_CODE={ROOT / protocol['base_frozen_code']},LSS_ARM={arm}")
        job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
        ledger["jobs"][arm] = job
        ledger["status"] = "partially_submitted"
        ledger["last_submission_at"] = datetime.now(timezone.utc).isoformat()
        write(path, ledger)
    ledger["status"] = "submitted"
    write(path, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    arguments = parser.parse_args()
    print(json.dumps(freeze() if arguments.operation == "freeze" else submit(), indent=2, sort_keys=True))
