"""Freeze the reviewed numerical trace exporter, then submit one PBS job."""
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

HERE = ROOT / "hpc/experiments/mixed200_max2k_trace_export_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("export.py", "export.pbs", "protocol.json", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def freeze() -> None:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Trace exporter already frozen or submitted")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if protocol["validation_ids"] != [60, 99] or protocol["frames"] != [0, 200] or \
            protocol["model_seed"] != 123 or protocol["resources"] != {
                "queue": "mendels_q", "place": "free:shared", "cpus": 4,
                "memory_gb": 8, "walltime": "02:00:00"}:
        raise ValueError("Reviewed trace scope/resources changed")
    source = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
    artifacts = {"frozen_transfer_code_manifest": source / "code_v1/manifest.json",
                 "aggregation_recovery_receipt": source / "aggregation_recovery/recovery_receipt.json",
                 "ae_reconstruction_per_network": source / "ae_reconstruction/per_network.csv",
                 "attention_s123_per_network": source / "attention_s123/per_network.csv"}
    for name, path in artifacts.items():
        if sha(path) != protocol["source_artifact_sha256"][name]:
            raise ValueError(f"Frozen source artifact changed: {name}")
    recovery = json.loads(artifacts["aggregation_recovery_receipt"].read_text())
    if recovery["original_job_id"] != "4820704.zeus-master" or \
            recovery["original_job_exit_status"] != 1:
        raise ValueError("Source evaluation provenance changed")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "source_recovery_receipt_sha256": sha(source / "aggregation_recovery/recovery_receipt.json"),
                  "resources": protocol["resources"], "jobs": [],
                  "evaluation_only": True, "final_test_used": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


def submit() -> None:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or \
            sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Trace export already attempted or frozen code changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    ledger["status"] = "submission_attempt_in_progress"
    ledger["attempted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    rich = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    loader = ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1"
    evaluator = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1"
    transfer = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/code_v1"
    variables = (f"LSS_TRACE_CODE={CODE},LSS_TRANSFER_CODE={transfer},LSS_SOURCE_GRAD_CODE={loader},"
                 f"LSS_EVAL_CODE={evaluator},LSS_RICH_CODE={rich},LSS_MATCHED_CODE={matched},"
                 f"LSS_BASE_CODE={base}")
    args = ["-v", variables, str(CODE / "export.pbs")]
    job_id = submit_qsub(args, host="zeus", timeout=120)
    ledger["status"] = "submitted"
    ledger["jobs"] = [{"job_id": job_id, "pbs_path": str(CODE / "export.pbs"),
                       "args": args, "host": "zeus"}]
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    print("SUBMITTED", job_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
