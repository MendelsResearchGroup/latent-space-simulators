"""Submit frozen thermal generation: one measured production worker, then seven."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

OUT = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
RELATED_LEDGERS = (
    "mixed200_max2k_training_v1/job_ledger.json",
    "mixed200_max2k_training_v1/retry_seed123/job_ledger.json",
    "mixed200_max2k_history_only_v1/job_ledger.json",
    "mixed200_max2k_history_only_v1/retry_v2/job_ledger.json",
    "mixed200_graph_context_v1/job_ledger.json",
    "mixed200_robust_multistep_v1/job_ledger.json",
    "mixed200_moderate_horizon_v1/retry_v2/job_ledger.json",
    "mixed200_ae_source_gradients_v1/job_ledger.json",
    "mixed200_predictive_ae_v1/job_ledger.json",
)
_PBS_ROW = re.compile(r"^(\d+)(?:\[(\d*)\])?\.")
_JOB_ID = re.compile(r"\b(\d+)(?:\[\d*\])?\.zeus-master\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(value: dict) -> None:
    pending = LEDGER.with_suffix(".json.pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(LEDGER)


def frozen_state() -> tuple[dict, dict]:
    ledger = json.loads(LEDGER.read_text())
    protocol = json.loads((CODE / "protocol.json").read_text())
    if sha256(CODE / "manifest.json") != ledger["code_manifest_sha256"] or \
            sha256(OUT / "inputs_manifest.json") != ledger["inputs_manifest_sha256"]:
        raise ValueError("Frozen code or input manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha256(CODE / name) != digest:
            raise ValueError(f"Frozen code changed: {name}")
    if protocol["status"] != "Scientific recipe approved by primary; generator freezing authorized, no physics jobs submitted":
        raise ValueError("Unexpected frozen protocol status")
    return ledger, protocol


def related_job_roots(thermal_ledger: dict) -> tuple[set[int], dict[str, str]]:
    roots = set(range(4819493, 4819501))  # Original H192 multistep-eight array roots.
    hashes = {}
    for relative in RELATED_LEDGERS:
        path = ROOT / "notebooks/results" / relative
        hashes[relative] = sha256(path)
        ledger = json.loads(path.read_text())
        roots.update(int(match) for match in _JOB_ID.findall(json.dumps(ledger["jobs"])))
    roots.update(int(match) for match in _JOB_ID.findall(json.dumps(thermal_ledger["jobs"])))
    return roots, hashes


def live_running_observation(thermal_ledger: dict) -> dict:
    result = subprocess.run(
        ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
         "zeus", "/opt/pbs/bin/qstat -t -u alexander.z"],
        text=True, capture_output=True, check=True, timeout=120,
    )
    if "Job ID" not in result.stdout or " S Time" not in result.stdout:
        raise ValueError("Scheduler array-child table headings changed")
    related_roots, ledger_hashes = related_job_roots(thermal_ledger)
    lines = result.stdout.splitlines()
    rows = [line.split() for line in lines if _PBS_ROW.match(line.strip())]
    if not rows:
        raise ValueError("Scheduler returned no parsable user job rows")
    if any(len(row) < 3 or row[-2] not in {"B", "E", "F", "H", "Q", "R", "S", "T", "W", "X"}
           for row in rows):
        raise ValueError("Scheduler user job table has an unexpected state column")
    matched = []
    for row in rows:
        match = _PBS_ROW.match(row[0])
        if match is None or match.group(2) == "" or int(match.group(1)) not in related_roots:
            continue  # Array parent rows are B; count only subjobs and standalone jobs.
        if row[-2] == "R":
            matched.append({"display_id": row[0], "job_root": int(match.group(1)),
                            "state": "R"})
    return {"command": "/opt/pbs/bin/qstat -t -u alexander.z", "observed_utc":
            datetime.now(timezone.utc).isoformat(), "related_running_count": len(matched),
            "related_running_rows": matched, "related_job_roots": sorted(related_roots),
            "related_ledger_sha256": ledger_hashes}


def submit_first() -> dict:
    ledger, protocol = frozen_state()
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or ledger["attempts"]:
        raise ValueError("First worker already attempted")
    observation = live_running_observation(ledger)
    active = observation["related_running_count"]
    if active >= protocol["resources_provisional"]["related_running_job_cap"]:
        raise ValueError(f"No slot available under cap16; actual running jobs={active}")
    args = ["-v", f"LSS_THERMAL_CODE={CODE},LSS_THERMAL_WORKER=0", str(CODE / "generate.pbs")]
    attempt = {"worker": 0, "pbs_arguments": args, "active_running_before": active,
               "scheduler_observation": observation,
               "attempted_utc": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "first_submission_attempt_in_progress"
    ledger["attempts"].append(attempt)
    save(ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["status"] = "error_requires_exact_attempt_reconciliation"
        attempt["error"] = repr(error)
        save(ledger)
        raise
    attempt["job_id"] = job_id
    ledger["jobs"].append({"worker": 0, "job_id": job_id, "resources": protocol["resources_provisional"]})
    ledger["status"] = "first_worker_submitted"
    save(ledger)
    return ledger


def submit_remaining() -> dict:
    ledger, protocol = frozen_state()
    if ledger["status"] != "first_worker_submitted" or len(ledger["jobs"]) != 1 or \
            ledger["jobs"][0]["worker"] != 0:
        raise ValueError("First worker submission must be reconciled before remaining jobs")
    first_job = ledger["jobs"][0]["job_id"]
    observation = live_running_observation(ledger)
    active = observation["related_running_count"]
    slots = min(7, protocol["resources_provisional"]["related_running_job_cap"] - active)
    if slots < 1:
        raise ValueError(f"No running slot available under cap16; actual running jobs={active}")
    args = ["-J", f"1-7%{slots}", "-W", f"depend=afterany:{first_job}",
            "-v", f"LSS_THERMAL_CODE={CODE}", str(CODE / "generate.pbs")]
    attempt = {"workers": [1, 2, 3, 4, 5, 6, 7], "pbs_arguments": args,
               "active_running_before": active, "array_concurrency": slots,
               "scheduler_observation": observation,
               "afterany": first_job, "attempted_utc": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "remaining_submission_attempt_in_progress"
    ledger["attempts"].append(attempt)
    save(ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["status"] = "error_requires_exact_attempt_reconciliation"
        attempt["error"] = repr(error)
        save(ledger)
        raise
    attempt["job_id"] = job_id
    ledger["jobs"].append({"workers": [1, 2, 3, 4, 5, 6, 7], "job_id": job_id,
                           "afterany": first_job, "array_concurrency": slots,
                           "resources": protocol["resources_provisional"]})
    ledger["status"] = "generation_submitted"
    save(ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("first", "remaining"))
    print(json.dumps({"first": submit_first, "remaining": submit_remaining}
                     [parser.parse_args().action](), indent=2, sort_keys=True))
