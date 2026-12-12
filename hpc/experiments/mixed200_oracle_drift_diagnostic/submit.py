"""Freeze and submit the bounded validation-only oracle-drift diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mixed200_oracle_drift_diagnostic"
OUT = ROOT / "notebooks/results/mixed200_oracle_drift_diagnostic"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
FILES = ("diagnose.py", "run.pbs", "protocol.json", "submit.py")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def dump(path: Path, content: dict):
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")


def preflight() -> dict:
    protocol = json.loads((HERE / "protocol.json").read_text())
    if protocol["validation_ids"] != "60..99/source, 40/source, cached 500 frames" or \
            protocol["test_ids"] != "100..199/source, excluded" or \
            protocol["modes"] != ["ae_prefix_control", "oracle_anchored_linear",
                                  "oracle_free_linear", "observed_velocity"]:
        raise ValueError("diagnostic scope changed")
    for path, expected in (
        (ROOT / protocol["frozen_ae"], protocol["frozen_ae_sha256"]),
        (OLD / "code_v1/manifest.json", protocol["old_code_manifest_sha256"]),
        (OLD / "cache/receipt.json", protocol["old_cache_receipt_sha256"]),
        (OLD / "cache/validation.pt", protocol["validation_cache_sha256"]),
        (OLD / "validation_ae_source_horizon_summary.csv", protocol["old_ae_full_summary_sha256"]),
    ):
        if sha(path) != expected:
            raise ValueError(f"frozen input changed: {path}")
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    if receipt["files_sha256"]["validation"] != protocol["validation_cache_sha256"] or \
            receipt["validation_ae_summary_sha256"] != protocol["old_ae_full_summary_sha256"]:
        raise ValueError("historical cache receipt differs")
    old_protocol = json.loads((OLD / "code_v1/protocol.json").read_text())
    for key, directory in (("frozen_matched_code_manifest_sha256", "mixed200_reduced_matched_rollout"),
                           ("frozen_base_code_manifest_sha256", "mixed200_ae_denoise")):
        if sha(ROOT / "notebooks/results" / directory / "code_v1/manifest.json") != old_protocol[key]:
            raise ValueError(f"historical helper manifest changed: {directory}")
    return {"status": "passed", "validation_cache_sha256": protocol["validation_cache_sha256"],
            "frozen_ae_sha256": protocol["frozen_ae_sha256"],
            "full_ae_reference_sha256": protocol["old_ae_full_summary_sha256"],
            "test_response_used": False}


def freeze() -> dict:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("diagnostic already frozen")
    checked = preflight()
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "frozen_before_submission",
              "frozen_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "preflight": checked, "job_id": None,
              "resources": json.loads((CODE / "protocol.json").read_text())["resources"],
              "final_test_job": False}
    dump(LEDGER, ledger)
    return ledger


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["job_id"] is not None:
        raise ValueError("diagnostic already submitted")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("frozen code manifest changed")
    for name, expected in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != expected:
            raise ValueError(f"frozen file changed: {name}")
    preflight()
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = (f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD / 'code_v1'},"
           f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}")
    job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
    ledger["job_id"] = job
    ledger["status"] = "submitted"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "freeze", "submit"))
    action = parser.parse_args().action
    print(json.dumps({"preflight": preflight, "freeze": freeze,
                      "submit": submit}[action](), indent=2))
