"""Freeze and submit the three approved information-input propagator arms."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_prop_information"
OUT = ROOT / "notebooks/results/mixed200_reduced_prop_information"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "run.py", "run.pbs", "submit.py")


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
        assert sha(folder / name) == digest, (folder, name)


def inputs(protocol: dict) -> dict:
    ae = ROOT / protocol["frozen_ae"]
    assert sha(ae) == protocol["frozen_ae_sha256"]
    assert json.loads((ae.parent / "completed.json").read_text())["status"] == "completed"
    snapshots = {
        "base": ("base_frozen_code", "base_code_manifest_sha256"),
        "matched": ("matched_frozen_code", "matched_code_manifest_sha256"),
        "prop": ("prop_frozen_code", "prop_code_manifest_sha256"),
    }
    hashes = {}
    for label, (path_key, hash_key) in snapshots.items():
        folder = ROOT / protocol[path_key]
        verify_snapshot(folder, protocol[hash_key])
        hashes[f"{label}_code_manifest_sha256"] = sha(folder / "manifest.json")
    split_path = ROOT / protocol["split"]
    split = json.loads(split_path.read_text())
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    manifest_path = ROOT / protocol["data_manifest"]
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "complete"
    for source in protocol["sources"]:
        records = manifest["datasets"][source]["records"]
        assert all(entry["source_index"] == i and
                   float(entry["temperature_K"]) in (0.01, 0.1, 1.0, 2.0, 4.0, 6.0)
                   for i, entry in enumerate(records[:120]))
    cache = ROOT / protocol["cached_data"]
    receipt_path = ROOT / protocol["cache_receipt"]
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "completed"
    assert receipt["frozen_ae_sha256"] == protocol["frozen_ae_sha256"]
    assert receipt["split_sha256"] == sha(split_path)
    assert receipt["data_manifest_sha256"] == sha(manifest_path)
    assert receipt["train_ids"] == split["train_ids_by_count"]["20"]
    assert receipt["validation_ids"] == split["validation_ids"]
    assert receipt["development_ids"] == split["development_ids"]
    assert receipt["frames"] == {"training": 500, "validation": 500, "development": 201}
    assert receipt["development_used_for_training_or_selection"] is False
    for name in ("training", "validation", "development"):
        assert sha(cache / f"{name}.pt") == receipt["files_sha256"][name]
    return {"frozen_ae_sha256": sha(ae), "split_sha256": sha(split_path),
            "data_manifest_sha256": sha(manifest_path),
            "cache_manifest_sha256": sha(receipt_path),
            "cache_files_sha256": receipt["files_sha256"], **hashes}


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
              "arms": list(protocol["arms"]), "jobs": {},
              "frozen_ae_job_id": protocol["frozen_ae_job_id"],
              "resources": protocol["resources"], **evidence}
    write(OUT / "job_ledger.json", ledger)
    return ledger


def submit() -> dict:
    path = OUT / "job_ledger.json"
    ledger = json.loads(path.read_text())
    assert ledger["status"] in ("prepared", "partially_submitted")
    verify_snapshot(CODE, ledger["code_manifest_sha256"])
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[key] == value for key, value in inputs(protocol).items())
    base = ROOT / protocol["base_frozen_code"]
    matched = ROOT / protocol["matched_frozen_code"]
    prop = ROOT / protocol["prop_frozen_code"]
    for arm in ledger["arms"]:
        if arm in ledger["jobs"]:
            continue
        env = (f"LSS_CODE_ROOT={CODE},LSS_PROP_CODE={prop},"
               f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base},LSS_ARM={arm}")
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
