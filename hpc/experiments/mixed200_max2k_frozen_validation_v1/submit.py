"""Freeze reviewed transfer evaluator and submit one dependency-gated PBS job."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_max2k_frozen_validation_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("evaluate_transfer.py", "evaluate_transfer.pbs", "protocol.json", "submit.py")
PARENT = "4820521.zeus-master"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Transfer evaluator already frozen or submitted")
    p = json.loads((HERE / "protocol.json").read_text())
    if p["validation_ids_per_source"] != [60, 99] or p["frames_scored"] != [0, 200] or \
            p["resources"] != {"queue": "mendels_q", "place": "free:shared",
                               "cpus": 6, "memory_gb": 16, "walltime": "06:00:00"}:
        raise ValueError("Transfer scope/resources changed")
    for label, item in p["frozen_inputs"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen dependency changed: {label}")
    for label, item in p["new_manifests"].items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"New manifest changed: {label}")
    receipt = OUT / "preflight_checks.json"
    if not receipt.exists():
        raise FileNotFoundError("Focused train-only compatibility check missing")
    check = json.loads(receipt.read_text())
    if check["status"] != "passed" or check["runner_sha256"] != sha(HERE / "evaluate_transfer.py") or \
            check["protocol_sha256"] != sha(HERE / "protocol.json"):
        raise ValueError("Focused train-only check is stale")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    dump(LEDGER, {"status": "frozen_before_submission", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"), "preflight_sha256": sha(receipt),
                  "resources": p["resources"], "dependency": {"type": "afterany", "job_id": PARENT},
                  "jobs": [], "evaluation_only": True, "final_test_used": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


def verify_parent() -> dict:
    predecessor = ROOT / "notebooks/results/mixed200_moderate_horizon_v1/job_ledger.json"
    upstream = json.loads(predecessor.read_text())
    if upstream["attempts"]["H1_s123"]["job_id"] != PARENT or any(
            item.get("parent") == PARENT for name, item in upstream["attempts"].items()
            if name != "H1_s123"):
        raise ValueError("Expected unused H1 seed123 parent not present in pinned ledger")
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "zeus", f"/opt/pbs/bin/qstat -f {PARENT}"]
    output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=120).stdout
    if not re.search(r"(?m)^\s*Job_Name\s*=\s*mixed200_moderate_horizon\s*$", output) or \
            not re.search(r"(?m)^\s*Job_Owner\s*=\s*alexander\.z@", output) or \
            "LSS_HORIZON=1" not in output or "LSS_SEED=123" not in output or \
            f"LSS_CODE_ROOT={ROOT / 'notebooks/results/mixed200_moderate_horizon_v1/code_v1'}" not in output:
        raise ValueError("Parent identity/variables differ from declared H1 seed123 tail")
    status = re.search(r"(?m)^\s*job_state\s*=\s*([A-Z])\s*$", output)
    if status is None or status.group(1) not in ("H", "Q", "R"):
        raise ValueError("Parent is not in the expected held/queued/running state")
    dependency = re.search(r"(?m)^\s*depend\s*=\s*([^\n]+)", output)
    if dependency and "beforeany:" in dependency.group(1):
        raise ValueError("Parent already has an active dependency notification child")
    return {"job_id": PARENT, "state": status.group(1), "identity_verified": True,
            "unused_forward_chain_verified": True, "ledger_sha256": sha(predecessor)}


def submit():
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or \
            sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Evaluation already attempted or frozen code changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    parent_evidence = verify_parent()
    ledger["status"] = "submission_attempt_in_progress"
    ledger["attempted_at_utc"] = datetime.now(timezone.utc).isoformat()
    ledger["parent_evidence"] = parent_evidence
    dump(LEDGER, ledger)
    rich = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    loader = ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1"
    evaluator = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1"
    variables = (f"LSS_TRANSFER_CODE={CODE},LSS_SOURCE_GRAD_CODE={loader},LSS_EVAL_CODE={evaluator},"
                 f"LSS_RICH_CODE={rich},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}")
    args = ["-W", f"depend=afterany:{PARENT}", "-v", variables, str(CODE / "evaluate_transfer.pbs")]
    job = submit_qsub(args, host="zeus", timeout=120)
    ledger["status"] = "submitted"
    ledger["jobs"] = [{"job_id": job, "pbs_path": str(CODE / "evaluate_transfer.pbs"),
                       "args": args, "variables": variables, "host": "zeus", "timeout_seconds": 120}]
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    print("SUBMITTED", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    {"freeze": freeze, "submit": submit}[parser.parse_args().action]()
