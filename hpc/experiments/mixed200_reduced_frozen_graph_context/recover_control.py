"""Freeze version-two padded-control repair; submit only the failed control arm."""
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
from hpc.experiments.mixed200_reduced_frozen_graph_context.submit import inputs, verify_snapshot

HERE = ROOT / "hpc/experiments/mixed200_reduced_frozen_graph_context"
OUT = ROOT / "notebooks/results/mixed200_reduced_frozen_graph_context"
CODE = OUT / "code_v2"
LEDGER = OUT / "recovery_job_ledger.json"
FILES = ("protocol.json", "run.py", "run.pbs", "recover_control.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def failed_source(p: dict) -> None:
    verify_snapshot(OUT / "code_v1", p["frozen_code_v1_manifest_sha256"])
    original = json.loads((OUT / "job_ledger.json").read_text())
    assert original["jobs"][p["recovery_arm"]] == p["failed_control_job_id"]
    assert sha(OUT / "logs" / f"{p['failed_control_job_id']}.log") == p["failed_control_log_sha256"]
    assert not (OUT / p["recovery_arm"]).exists()  # failed before creating an arm directory
    assert p["recovery_arm"] == "mean_h0_padded96"
    assert p["output_subdir"] == "mean_h0_padded96_recovery_v2"


def freeze() -> dict:
    assert not CODE.exists() and not LEDGER.exists()
    p = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(p)
    failed_source(p)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    record = {"status": "prepared", "study": p["study"], "arm": p["recovery_arm"],
              "version": 2, "failed_control_job_id": p["failed_control_job_id"],
              "failed_control_log_sha256": p["failed_control_log_sha256"],
              "frozen_code_v1_manifest_sha256": p["frozen_code_v1_manifest_sha256"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "resources": p["recovery_resources"], **evidence}
    dump(LEDGER, record)
    return record


def submit() -> dict:
    record = json.loads(LEDGER.read_text())
    assert record["status"] == "prepared" and record["arm"] == "mean_h0_padded96"
    verify_snapshot(CODE, record["code_manifest_sha256"])
    p = json.loads((CODE / "protocol.json").read_text())
    assert all(record[key] == value for key, value in inputs(p).items())
    failed_source(p)
    environment = (f"LSS_CODE_ROOT={CODE},"
                   f"LSS_MATCHED_CODE={ROOT / p['matched_frozen_code']},"
                   f"LSS_BASE_CODE={ROOT / p['base_frozen_code']},LSS_ARM={p['recovery_arm']}")
    job = submit_qsub(["-v", environment, str(CODE / "run.pbs")], host="zeus")
    record["job_id"] = job
    record["status"] = "submitted"
    record["submitted_at"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
