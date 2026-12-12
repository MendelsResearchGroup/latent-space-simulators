"""Freeze one scoped backward probe and submit through the shared helper."""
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

HERE = ROOT / "hpc/experiments/mixed200_graph_context_v1"
OUT = ROOT / "notebooks/results/mixed200_graph_context_v1/runtime_backward_audit_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"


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
        raise FileExistsError("Backward probe already frozen or submitted")
    protocol = json.loads((HERE / "runtime_backward_protocol.json").read_text())
    prior = ROOT / "notebooks/results/mixed200_graph_context_v1/runtime_audit_v1"
    if sha(prior / "code_v1/manifest.json") != protocol["prior_manifest_sha256"] or \
            sha(prior / "receipt.json") != protocol["prior_receipt_sha256"]:
        raise ValueError("Prior forward probe changed")
    CODE.mkdir(parents=True)
    for source, name in (("runtime_backward.py", "runtime_backward.py"),
                         ("runtime_backward.pbs", "runtime_backward.pbs"),
                         ("runtime_backward_protocol.json", "protocol.json")):
        shutil.copy2(HERE / source, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in
                                  ("runtime_backward.py", "runtime_backward.pbs", "protocol.json")})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "prior_manifest_sha256": protocol["prior_manifest_sha256"],
                  "prior_receipt_sha256": protocol["prior_receipt_sha256"],
                  "resources": protocol["resources"], "jobs": [],
                  "optimizer_or_parameter_update": False,
                  "validation_or_test_tensors_read": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


def submit():
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or \
            sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Submission already attempted or frozen code changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    ledger["status"] = "submission_attempt_in_progress"
    ledger["attempted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    graph = ROOT / "notebooks/results/mixed200_graph_context_v1/code_v1"
    old = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    variables = f"LSS_RUNTIME_CODE={CODE},LSS_GRAPH_CODE={graph},LSS_OLD_CODE={old},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    job = submit_qsub(["-v", variables, str(CODE / "runtime_backward.pbs")], host="zeus", timeout=120)
    ledger["status"] = "submitted"
    ledger["jobs"] = [{"job_id": job, "pbs_path": str(CODE / "runtime_backward.pbs"),
                       "variables": variables, "host": "zeus", "timeout_seconds": 120}]
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    print("SUBMITTED", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
