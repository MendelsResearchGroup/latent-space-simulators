"""Freeze and submit the four reviewed predictive-AE fits; not run in prep."""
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

HERE = ROOT / "hpc/experiments/mixed200_predictive_ae_v1"
OUT = ROOT / "notebooks/results/mixed200_predictive_ae_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("protocol.json", "train_predictive.py", "checks.py", "train.pbs", "submit.py")
SOURCE_MODULE = ROOT / "src/lss/dynamics/predictive_autoencoder.py"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def verify(protocol: dict):
    for label, item in protocol["frozen_inputs"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen source/input changed: {label}")


def prepare():
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify(protocol)
    if sha(SOURCE_MODULE) != protocol["predictive_module_sha256"]:
        raise ValueError("Reviewed predictive module changed")
    preflight = json.loads((OUT / "preflight_checks.json").read_text())
    if preflight["status"] != "passed" or \
       preflight["checks_script_sha256"] != sha(HERE / "checks.py") or \
       preflight["protocol_sha256"] != sha(HERE / "protocol.json") or \
       preflight["predictive_module_sha256"] != sha(SOURCE_MODULE):
        raise ValueError("Focused preflight receipt does not bind reviewed code")
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Frozen study already exists")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(OUT / "preflight_checks.json", CODE / "preflight_checks.json")
    # Only the new module is snapshotted; its relative imports resolve to
    # the existing byte-pinned immutable BASE lss package at runtime.
    shutil.copy2(SOURCE_MODULE, CODE / "predictive_autoencoder.py")
    if sha(CODE / "predictive_autoencoder.py") != \
            protocol["predictive_module_sha256"]:
        raise ValueError("Snapshot predictive module changed")
    manifest = {str(path.relative_to(CODE)): sha(path)
                for path in sorted(CODE.rglob("*")) if path.is_file()}
    write_json(CODE / "manifest.json", manifest)
    ledger = {"status": "frozen_before_submission",
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "resources": protocol["resources"], "jobs": {},
              "submission_attempts": {}}
    write_json(LEDGER, ledger)
    return ledger


def submit(arm: str, seed: int):
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify(protocol)
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Frozen code manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen code file changed: {name}")
    label = f"{arm}_s{seed}"
    if label in ledger["jobs"] or label in ledger["submission_attempts"]:
        raise RuntimeError("Prior exact submission/attempt requires reconciliation")
    chain = protocol["planned_dependency_chains"][str(seed)]
    if arm == "reconstruction_gradient_control":
        dependency = chain[0]
    elif arm == "predictive_joint":
        parent = f"reconstruction_gradient_control_s{seed}"
        if parent not in ledger["jobs"]:
            raise ValueError("Matching control must be submitted first")
        dependency = ledger["jobs"][parent]["job_id"]
    else:
        raise ValueError("Unlisted arm")
    rich_protocol = json.loads((ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1/protocol.json").read_text())
    rich_code = (ROOT / rich_protocol["frozen_inputs"]["rich_prepare"]["path"]).parent
    matched_code = (ROOT / rich_protocol["frozen_inputs"]["matched_common"]["path"]).parent
    source_grad_code = ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1"
    eval_code = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1"
    base_code = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    environment = ",".join((f"LSS_CODE_ROOT={CODE}", f"LSS_SOURCE_GRAD_CODE={source_grad_code}",
                            f"LSS_EVAL_CODE={eval_code}", f"LSS_RICH_CODE={rich_code}",
                            f"LSS_MATCHED_CODE={matched_code}", f"LSS_BASE_CODE={base_code}",
                            f"LSS_ARM={arm}", f"LSS_ORDER_SEED={seed}"))
    arguments = ["-W", f"depend=afterany:{dependency}", "-v", environment,
                 str(CODE / "train.pbs")]
    ledger["submission_attempts"][label] = {
        "status": "attempted", "pbs_arguments": arguments,
        "dependency": dependency, "host": "zeus", "timeout_seconds": 120,
        "attempted_at": datetime.now(timezone.utc).isoformat()}
    write_json(LEDGER, ledger)
    try:
        job = submit_qsub(arguments, host="zeus", timeout=120)
    except Exception as error:
        ledger["submission_attempts"][label]["status"] = "error_requires_reconciliation"
        ledger["submission_attempts"][label]["error"] = repr(error)
        write_json(LEDGER, ledger)
        raise
    ledger["submission_attempts"][label]["status"] = "accepted"
    ledger["submission_attempts"][label]["job_id"] = job
    ledger["jobs"][label] = {"job_id": job, "afterany": dependency,
                             "submitted_at": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "submitted" if len(ledger["jobs"]) == 4 else "partially_submitted"
    write_json(LEDGER, ledger)
    return ledger["jobs"][label]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("prepare", "submit"))
    parser.add_argument("--arm", choices=("reconstruction_gradient_control", "predictive_joint"))
    parser.add_argument("--seed", type=int, choices=(123, 456))
    args = parser.parse_args()
    print(json.dumps(prepare() if args.operation == "prepare" else submit(args.arm, args.seed), indent=2))
