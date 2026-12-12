"""Freeze a reviewed evaluation-only AE comparison, then submit once."""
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

HERE = ROOT / "hpc/experiments/mixed200_ae_checkpoint_validation_v1"
OUT = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("evaluate.py", "evaluate.pbs", "protocol.json", "submit.py")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("AE evaluation already frozen or submitted")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if not protocol["evaluation_only"] or protocol["new_training_or_optimizer_steps"] or \
            protocol["final_test_used"] or protocol["validation_ids"] != [60, 99]:
        raise ValueError("Unexpected evaluation scope")
    for label, item in protocol["frozen_inputs"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {label}")
    for label, item in protocol["candidates"].items():
        if sha(ROOT / item["checkpoint"]) != item["checkpoint_sha256"] or \
                sha(ROOT / item["recipe"]) != item["recipe_sha256"]:
            raise ValueError(f"Frozen candidate changed: {label}")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "resources": protocol["resources"], "jobs": [],
                  "evaluation_only": True, "final_test_used": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


def submit():
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or \
            sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Evaluation already attempted or frozen code changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    ledger["status"] = "submission_attempt_in_progress"
    ledger["attempted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    rich = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    variables = f"LSS_EVAL_CODE={CODE},LSS_RICH_CODE={rich},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    job = submit_qsub(["-v", variables, str(CODE / "evaluate.pbs")], host="zeus", timeout=120)
    ledger["status"] = "submitted"
    ledger["jobs"] = [{"job_id": job, "pbs_path": str(CODE / "evaluate.pbs"),
                       "variables": variables, "host": "zeus", "timeout_seconds": 120}]
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    print("SUBMITTED", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
