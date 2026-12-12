"""Capacity-gated, reconcile-before-retry PBS submission of the frozen study."""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

OUT = ROOT / "notebooks/results/mixed200_max2k_history_ablation_v1/retry_v2"
CODE = OUT / "code_v2"
LEDGER = OUT / "job_ledger.json"
RELATED_NAMES = ("mixed200_",)
ORDER = ("prepare", "fit", "collect")


def dump(value) -> None:
    pending = LEDGER.with_suffix(".json.pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(LEDGER)


def read() -> dict:
    ledger = json.loads(LEDGER.read_text())
    from freeze import sha
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    return ledger


def scheduler(*args: str) -> dict:
    remote = shlex.join(["/opt/pbs/bin/qstat", *args])
    result = subprocess.run(["ssh", "-F", "/dev/null", "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8", "zeus", remote], text=True, capture_output=True,
        check=True, timeout=120)
    payload = json.loads(result.stdout)
    if not isinstance(payload.get("Jobs"), dict):
        raise ValueError("PBS JSON lacks Jobs")
    return payload["Jobs"]


def related_running(jobs: dict) -> tuple[int, list[str]]:
    active = []
    for job_id, row in jobs.items():
        if not str(row.get("Job_Owner", "")).startswith("alexander.z@"):
            continue
        if not str(row.get("Job_Name", "")).startswith(RELATED_NAMES):
            continue
        if row.get("job_state") == "R" and re.search(r"\[\d+\]", job_id):
            active.append(job_id)
        elif row.get("job_state") == "R" and "[" not in job_id:
            active.append(job_id)
    return len(active), sorted(active)


def verify_parent(job_id: str, name: str, expected_dependency: str | None = None) -> dict:
    jobs = scheduler("-x", "-f", "-F", "json", job_id)
    row = jobs.get(job_id)
    if row is None or row.get("Job_Name") != name or \
            not str(row.get("Job_Owner", "")).startswith("alexander.z@") or \
            row.get("job_state") not in ("H", "Q", "R", "B", "F"):
        raise ValueError(f"PBS parent changed: {job_id}")
    variables = row.get("Variable_List")
    resources = row.get("Resource_List")
    expected = {"mixed200_ablation_prepare": ("6", "8gb", "02:00:00"),
                "mixed200_ablation_fit": ("6", "16gb", "96:00:00"),
                "mixed200_ablation_collect": ("2", "4gb", "01:00:00")}[name]
    if not isinstance(variables, dict) or variables.get("LSS_CODE_ROOT") != str(CODE) or \
            not isinstance(resources, dict) or str(resources.get("ncpus")) != expected[0] or \
            str(resources.get("mem", "")).lower() != expected[1] or \
            resources.get("place") != "free:shared" or resources.get("walltime") != expected[2]:
        raise ValueError(f"PBS parent code/resources changed: {job_id}")
    if expected_dependency and row.get("job_state") == "H" and \
            expected_dependency not in str(row.get("depend", "")):
        raise ValueError(f"PBS parent dependency changed: {job_id}")
    if name == "mixed200_ablation_prepare" and row.get("job_state") == "F" and \
            int(row.get("Exit_status", -1)) != 0:
        raise ValueError("Preparation failed; fit array must not run")
    return row


def common_variables() -> list[str]:
    bases = {
        "LSS_CODE_ROOT": CODE,
        "LSS_TRANSFER_CODE": ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/code_v1",
        "LSS_SOURCE_GRAD_CODE": ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1",
        "LSS_EVAL_CODE": ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1",
        "LSS_RICH_CODE": ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1",
        "LSS_MATCHED_CODE": ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1",
        "LSS_BASE_CODE": ROOT / "notebooks/results/mixed200_ae_denoise/code_v1",
    }
    for path in bases.values():
        if not path.is_dir():
            raise FileNotFoundError(path)
    return [f"{key}={value}" for key, value in bases.items()]


def submit(label: str) -> None:
    ledger = read()
    if label not in ORDER or label in ledger["attempts"] or label in ledger["jobs"]:
        raise ValueError("Unknown or previously attempted submission; reconcile first")
    index = ORDER.index(label)
    if index and ORDER[index - 1] not in ledger["jobs"]:
        raise ValueError("Previous chain link missing")
    jobs = scheduler("-t", "-f", "-F", "json")
    running, related_ids = related_running(jobs)
    slots = 16 - running
    if slots <= 0:
        raise ValueError(f"Related running cap reached: {running}/16")
    variables = common_variables()
    args = ["-v", ",".join(variables)]
    dependency = None
    if label == "prepare":
        pbs = CODE / "prepare.pbs"
    elif label == "fit":
        prep = ledger["jobs"]["prepare"]["job_id"]
        verify_parent(prep, "mixed200_ablation_prepare")
        dependency = f"afterok:{prep}"
        args = ["-W", f"depend={dependency}", "-J", f"0-5%{min(6, slots)}", *args]
        pbs = CODE / "fit.pbs"
    else:
        fit = ledger["jobs"]["fit"]["job_id"]
        verify_parent(fit, "mixed200_ablation_fit",
                      f"afterok:{ledger['jobs']['prepare']['job_id']}")
        dependency = f"afterany:{fit}"
        args = ["-W", f"depend={dependency}", *args]
        pbs = CODE / "collect.pbs"
    args.append(str(pbs))
    attempt = {"status": "attempted_requires_reconciliation_if_uncertain",
        "attempted_at_utc": datetime.now(timezone.utc).isoformat(),
        "related_running_count": running, "related_running_ids": related_ids,
        "fit_array_throttle": min(6, slots) if label == "fit" else None,
        "dependency": dependency, "qsub_arguments": args, "host": "zeus"}
    ledger["attempts"][label] = attempt
    dump(ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["attempts"][label]["error"] = repr(error)
        dump(ledger)
        raise
    attempt["status"] = "accepted"
    attempt["job_id"] = job_id
    ledger["jobs"][label] = {"job_id": job_id, "dependency": dependency,
        "pbs_path": str(pbs), "submitted_at_utc": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "fully_submitted" if label == "collect" else "partially_submitted"
    dump(ledger)
    print("SUBMITTED", label, job_id, flush=True)


def reconcile(label: str) -> None:
    ledger = read()
    attempt = ledger["attempts"].get(label)
    if not attempt or attempt["status"] == "accepted":
        raise ValueError("No uncertain attempt to reconcile")
    name = {"prepare": "mixed200_ablation_prepare", "fit": "mixed200_ablation_fit",
            "collect": "mixed200_ablation_collect"}[label]
    jobs = scheduler("-x", "-t", "-f", "-F", "json")
    candidates = []
    for job_id, row in jobs.items():
        if row.get("Job_Name") != name or not str(row.get("Job_Owner", "")).startswith("alexander.z@"):
            continue
        variables = row.get("Variable_List", {})
        if isinstance(variables, dict) and variables.get("LSS_CODE_ROOT") == str(CODE) and \
                not re.search(r"\[\d+\]", job_id):
            candidates.append(job_id)
    if len(candidates) != 1:
        raise ValueError(f"Expected one exact matching PBS parent, found {candidates}; do not retry")
    job_id = candidates[0]
    attempt["status"] = "reconciled_accepted"
    attempt["job_id"] = job_id
    ledger["jobs"][label] = {"job_id": job_id, "dependency": attempt["dependency"],
        "pbs_path": attempt["qsub_arguments"][-1], "reconciled_at_utc": datetime.now(timezone.utc).isoformat()}
    dump(ledger)
    print("RECONCILED", label, job_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("submit", "reconcile"))
    parser.add_argument("label", choices=ORDER)
    args = parser.parse_args()
    (submit if args.action == "submit" else reconcile)(args.label)
