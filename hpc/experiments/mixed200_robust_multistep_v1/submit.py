"""Freeze reviewed robust-H192 code, then submit exactly two gated fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_robust_multistep_v1"
OUT = ROOT / "notebooks/results/mixed200_robust_multistep_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
MULTI = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
AUDIT = ROOT / "notebooks/results/mixed200_training_loss_audit_v1"
FILES = ("protocol.json", "train_robust.py", "train_robust.pbs", "checks.py", "collect.py", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol: dict) -> None:
    for path, key in ((OLD / "code_v1/manifest.json", "old_code_manifest_sha256"),
                      (MULTI / "manifest.json", "matched_multistep_code_manifest_sha256"),
                      (OLD / "cache/receipt.json", "prepared_cache_receipt_sha256"),
                      (AUDIT / "per_window.csv", "audit_per_window_sha256"),
                      (AUDIT / "completed.json", "audit_completed_sha256"),
                      (AUDIT / "code_v1/manifest.json", "audit_code_manifest_sha256")):
        if sha(path) != protocol[key]:
            raise ValueError(f"Frozen input changed: {path}")
    cache_receipt = json.loads((OLD / "cache/receipt.json").read_text())
    for name, digest in cache_receipt["files_sha256"].items():
        if sha(OLD / "cache" / f"{name}.pt") != digest:
            raise ValueError(f"Prepared cache changed: {name}")
    old_protocol = json.loads((OLD / "code_v1/protocol.json").read_text())
    if sha(ROOT / old_protocol["frozen_ae"]) != protocol["frozen_ae_sha256"]:
        raise ValueError("Frozen AE changed")
    for seed, metadata in protocol["warm_checkpoints"].items():
        path = ROOT / metadata["path"]
        selected = json.loads((path.parent / "selected_frozen.json").read_text())
        if sha(path) != metadata["sha256"] or \
                selected["selected_checkpoint_sha256"] != metadata["sha256"] or \
                selected["selected_epoch"] != metadata["selected_epoch"]:
            raise ValueError(f"Frozen warm attention checkpoint changed for seed{seed}")


def freeze() -> None:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Study already frozen")
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify_inputs(protocol)
    checks_path = OUT / "checks_receipt.json"
    checks = json.loads(checks_path.read_text())
    if checks["status"] != "passed_numeric_train_only_no_model_or_response_evaluation" or \
            checks["training_or_optimizer_step"] or checks["validation_or_test_read"]:
        raise ValueError("Focused objective checks not passed")
    for name, key in (("protocol.json", "protocol_sha256"),
                      ("checks.py", "checks_script_sha256"),
                      ("train_robust.py", "train_script_sha256")):
        if sha(HERE / name) != checks[key]:
            raise ValueError(f"Reviewed source changed after checks: {name}")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "checks_receipt_sha256": sha(checks_path),
                  "audit_per_window_sha256": protocol["audit_per_window_sha256"],
                  "audit_completed_sha256": protocol["audit_completed_sha256"],
                  "delta": protocol["delta"], "resources": protocol["resources"],
                  "planned_dependencies": protocol["planned_dependencies"],
                  "jobs": {}, "attempts": [], "final_test_job": False})
    print("frozen_manifest_sha256", sha(CODE / "manifest.json"))


def submit() -> None:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] not in ("frozen_before_submission", "partly_submitted"):
        raise ValueError("Submission blocked: state requires review/reconciliation")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"] or \
            sha(OUT / "checks_receipt.json") != ledger["checks_receipt_sha256"]:
        raise ValueError("Frozen code/checks changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify_inputs(protocol)
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for seed in protocol["seeds"]:
        key = f"robust_truncated_s{seed}"
        if key in ledger["jobs"]:
            continue
        dependency = protocol["planned_dependencies"][str(seed)]
        environment = (f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD/'code_v1'},"
                       f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base},LSS_SEED={seed}")
        arguments = ["-W", f"depend={dependency}", "-v", environment,
                     str(CODE / "train_robust.pbs")]
        attempt = {"seed": seed, "dependency": dependency,
                   "pbs_script": str(CODE / "train_robust.pbs"),
                   "shared_helper_timeout_seconds": 120,
                   "at_utc": datetime.now(timezone.utc).isoformat(),
                   "result": "pending"}
        ledger["attempts"].append(attempt)
        dump(LEDGER, ledger)
        try:
            job = submit_qsub(arguments, host="zeus", timeout=120)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            attempt["result"] = "unresolved_submission_attempt"
            attempt["error_type"] = type(error).__name__
            attempt["error"] = str(error)
            ledger["status"] = "submission_unresolved_do_not_retry"
            dump(LEDGER, ledger)
            raise
        attempt["result"] = "accepted"
        attempt["job_id"] = job
        ledger["jobs"][key] = {"job_id": job, "seed": seed,
                               "arm": "robust_truncated", "dependency": dependency}
        ledger["status"] = "partly_submitted"
        dump(LEDGER, ledger)
        print(key, job, flush=True)
    ledger["status"] = "both_submitted"
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
