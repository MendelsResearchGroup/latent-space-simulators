"""Freeze and submit one read-only train-cache diagnostic using shared PBS helper."""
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

HERE = ROOT / "hpc/experiments/mixed200_training_loss_audit_v1"
OUT = ROOT / "notebooks/results/mixed200_training_loss_audit_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
MULTI = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
FILES = ("protocol.json", "evaluate.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol: dict) -> None:
    paths = ((OLD / "code_v1/manifest.json", "old_code_manifest_sha256"),
             (MULTI / "manifest.json", "multistep_code_manifest_sha256"),
             (OLD / "cache/receipt.json", "prepared_cache_receipt_sha256"),
             (OLD / "cache/training.pt", "training_cache_sha256"),
             (OLD / "cache/statistics.pt", "statistics_cache_sha256"))
    for path, key in paths:
        if sha(path) != protocol[key]:
            raise ValueError(f"Frozen input changed: {path}")
    for metadata in protocol["warm_checkpoints"].values():
        path = ROOT / metadata["path"]
        selected = json.loads((path.parent / "selected_frozen.json").read_text())
        if sha(path) != metadata["sha256"] or \
                selected["selected_checkpoint_sha256"] != metadata["sha256"] or \
                selected["selected_epoch"] != metadata["selected_epoch"]:
            raise ValueError(f"Warm selected checkpoint changed: {path}")


def freeze() -> None:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Audit already frozen")
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify_inputs(protocol)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "prepared_cache_receipt_sha256": protocol["prepared_cache_receipt_sha256"],
                  "training_cache_sha256": protocol["training_cache_sha256"],
                  "statistics_cache_sha256": protocol["statistics_cache_sha256"],
                  "warm_checkpoints": protocol["warm_checkpoints"],
                  "resources": protocol["resources"], "jobs": [],
                  "training_only": True, "final_test_job": False})
    print("frozen_manifest_sha256", sha(CODE / "manifest.json"))


def submit() -> None:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"]:
        raise ValueError("Audit already submitted or bad ledger state")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen code changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify_inputs(protocol)
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = (f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD/'code_v1'},"
           f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}")
    job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
    ledger["jobs"].append({"job_id": job, "role": "read_only_training_loss_diagnostic"})
    ledger["status"] = "submitted"
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    print("submitted", job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
