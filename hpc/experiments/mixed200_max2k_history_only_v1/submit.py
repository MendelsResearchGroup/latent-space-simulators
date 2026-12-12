"""Freeze reviewed study and submit one capacity-gated PBS chain link at a time."""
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

HERE = ROOT / "hpc/experiments/mixed200_max2k_history_only_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_history_only_v1/retry_v2"
CODE = OUT / "code_v2"
LEDGER = OUT / "job_ledger.json"
FILES = ("protocol.json", "fit_history.py", "prep.pbs", "fit.pbs", "submit.py",
         "checks.py", "check_receipt.json", "collect.py")
MODEL_FILE = "history_only_propagator.py"
ORDER = ("prep", "history_only_s123", "context_on_s123",
         "history_only_s456", "context_on_s456")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def frozen():
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Frozen study code manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen study file changed: {name}")
    return ledger, json.loads((CODE / "protocol.json").read_text())


def verify_sources(protocol: dict, history_source: Path) -> None:
    frozen_source = ROOT / protocol["frozen_transfer"]["code_root"]
    if sha(frozen_source / "manifest.json") != protocol["frozen_transfer"]["code_manifest_sha256"] or \
            sha(frozen_source / "protocol.json") != protocol["frozen_transfer"]["protocol_sha256"] or \
            sha(ROOT / protocol["frozen_ae"]["path"]) != protocol["frozen_ae"]["sha256"] or \
            sha(history_source) != \
            protocol["history_only_source"]["sha256"]:
        raise ValueError("Frozen model/source input changed")
    for source, info in protocol["new_manifests"].items():
        if sha(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"New-data manifest changed: {source}")


def freeze() -> None:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("History-only study already frozen or submitted")
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify_sources(protocol, ROOT / protocol["history_only_source"]["path"])
    checks = json.loads((HERE / "check_receipt.json").read_text())
    if checks["status"] != "passed" or \
            checks["protocol_sha256"] != sha(HERE / "protocol.json") or \
            checks["run_sha256"] != sha(HERE / "fit_history.py") or \
            checks["checks_sha256"] != sha(HERE / "checks.py"):
        raise ValueError("Focused compatibility checks missing or stale")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(ROOT / protocol["history_only_source"]["path"], CODE / MODEL_FILE)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in (*FILES, MODEL_FILE)})
    dump(LEDGER, {"status": "frozen_before_submission",
                  "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                  "code_manifest_sha256": sha(CODE / "manifest.json"),
                  "protocol_sha256": sha(CODE / "protocol.json"),
                  "resources": protocol["resources"],
                  "jobs": {}, "attempts": {}, "final_test_used": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


def scheduler(query: str, *, historical: bool) -> str:
    mode = "-x -f" if historical else "-f"
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o",
               "ConnectTimeout=8", "zeus", f"/opt/pbs/bin/qstat {mode} {query}"]
    return subprocess.run(command, text=True, capture_output=True, check=True,
                          timeout=120).stdout


def records(output: str) -> dict[str, dict[str, str]]:
    parsed = {}
    for block in re.split(r"(?=^Job Id: )", output, flags=re.MULTILINE):
        if not block.startswith("Job Id: "):
            continue
        lines = block.splitlines()
        name = lines[0].split(": ", 1)[1].strip()
        fields, current = {}, None
        for line in lines[1:]:
            match = re.match(r"^\s+([A-Za-z_][\w.]*)\s+=\s(.*)$", line)
            if match:
                current = match.group(1)
                fields[current] = match.group(2).strip()
            elif current and line.strip():
                fields[current] += line.strip()
        parsed[name] = fields
    return parsed


def verify_parent(job_id: str, *, label: str) -> dict:
    found = records(scheduler(job_id, historical=True))
    if job_id not in found:
        raise ValueError(f"PBS parent not found: {job_id}")
    entry = found[job_id]
    expected_name = "mixed200_history_cache" if label == "prep" else "mixed200_history_fit"
    variables = entry.get("Variable_List", "").split(",")
    if entry.get("Job_Name") != expected_name or \
            not entry.get("Job_Owner", "").startswith("alexander.z@") or \
            f"LSS_CODE_ROOT={CODE}" not in variables or \
            entry.get("job_state") not in ("H", "Q", "R", "F"):
        raise ValueError(f"PBS parent identity/state changed: {job_id}")
    if label != "prep":
        arm, seed_text = label.rsplit("_s", 1)
        if f"LSS_ARM={arm}" not in variables or f"LSS_SEED={seed_text}" not in variables:
            raise ValueError(f"PBS parent arm/seed changed: {job_id}")
    if entry["job_state"] == "F" and label == "prep" and entry.get("Exit_status") != "0":
        raise ValueError("Cache prep did not exit 0")
    return entry


def submit(label: str) -> None:
    ledger, protocol = frozen()
    verify_sources(protocol, CODE / MODEL_FILE)
    if label not in ORDER or label in ledger["attempts"] or label in ledger["jobs"]:
        raise ValueError("Unknown, duplicate, or ambiguous PBS submission")
    rank = ORDER.index(label)
    if rank > 0 and ORDER[rank - 1] not in ledger["jobs"]:
        raise ValueError("Submit the previous capacity-serial chain link first")
    active = records(scheduler("-u alexander.z", historical=False))
    running = sum(item.get("job_state") == "R" for item in active.values())
    if running > 16 or (label == "prep" and running >= 16):
        raise ValueError(f"All-user running cap would be exceeded: {running}/16")
    transfer = ROOT / protocol["frozen_transfer"]["code_root"]
    rich = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    loader = ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1"
    evaluator = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1"
    variables = [f"LSS_CODE_ROOT={CODE}", f"LSS_TRANSFER_CODE={transfer}",
                 f"LSS_SOURCE_GRAD_CODE={loader}", f"LSS_EVAL_CODE={evaluator}",
                 f"LSS_RICH_CODE={rich}", f"LSS_MATCHED_CODE={matched}",
                 f"LSS_BASE_CODE={base}"]
    if label == "prep":
        dependency = None
        pbs = CODE / "prep.pbs"
    else:
        arm, seed_text = label.rsplit("_s", 1)
        variables.extend((f"LSS_ARM={arm}", f"LSS_SEED={seed_text}"))
        prep = ledger["jobs"]["prep"]["job_id"]
        verify_parent(prep, label="prep")
        dependency = f"afterok:{prep}"
        if rank > 1:
            previous_label = ORDER[rank - 1]
            previous = ledger["jobs"][previous_label]["job_id"]
            verify_parent(previous, label=previous_label)
            dependency += f",afterany:{previous}"
        pbs = CODE / "fit.pbs"
    arguments = (["-W", f"depend={dependency}"] if dependency else []) + \
        ["-v", ",".join(variables), str(pbs)]
    ledger["attempts"][label] = {"status": "attempted_requires_reconciliation_if_uncertain",
                                  "attempted_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "running_user_jobs_before_submission": running,
                                  "dependency": dependency, "arguments": arguments,
                                  "host": "zeus"}
    dump(LEDGER, ledger)
    try:
        job = submit_qsub(arguments, host="zeus", timeout=120)
    except Exception as error:
        ledger["attempts"][label]["error"] = repr(error)
        dump(LEDGER, ledger)
        raise
    ledger["attempts"][label]["status"] = "accepted"
    ledger["attempts"][label]["job_id"] = job
    ledger["jobs"][label] = {"job_id": job, "dependency": dependency,
                              "pbs_path": str(pbs),
                              "submitted_at_utc": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "fully_submitted" if len(ledger["jobs"]) == len(ORDER) else \
        "partially_submitted"
    dump(LEDGER, ledger)
    print("SUBMITTED", label, job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    parser.add_argument("label", nargs="?", choices=ORDER)
    args = parser.parse_args()
    if args.action == "freeze":
        if args.label is not None:
            parser.error("freeze has no job label")
        freeze()
    else:
        if args.label is None:
            parser.error("submit needs a job label")
        submit(args.label)
