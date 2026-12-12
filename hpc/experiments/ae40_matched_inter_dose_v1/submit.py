"""Submit the reviewed dose matrix from normal Zeus with exact PBS receipts."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.ae40_matched_inter_dose_v1.common import CODE, OUT, IDS, sha, dump, check_inputs, verify_snapshot

JOB_RE = re.compile(r"\d+(?:\[\d*\])?\.[\w.-]+")


def source_paths():
    files = list(CODE.glob("*.py")) + list(CODE.glob("*.pbs")) + [CODE / "protocol.json", ROOT / "hpc/submission.py"]
    for name in ("ae40_matched_inter_direction_v1", "ae40_matched_inter_direction_expand30_v1",
                 "mini_temperature200_ae40_node_joint10", "mini_temperature200_ae40_node_fixedk40",
                 "mini_temperature200_ae40_node_geometry", "mini_temperature200_ae40_node_geometry_larger",
                 "mini_temperature200_ae40_node_geometry_fixed_boundary_v2", "mini_temperature200_frames500",
                 "mini_temperature200_rc40_early"):
        files.extend((ROOT / "hpc/experiments" / name).glob("*.py"))
    files.extend((ROOT / "src/lss").rglob("*.py"))
    files.extend((ROOT / "tools/analysis").glob("*.py"))
    return sorted(set(files))


def snapshot():
    target = OUT / "source_snapshot"
    if target.exists():
        verify_snapshot()
        return
    target.mkdir(parents=True)
    hashes = {}
    for source in source_paths():
        relative = source.relative_to(ROOT)
        preserved = target / relative
        preserved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, preserved)
        hashes[str(relative)] = sha(source)
    dump(target / "hashes.json", hashes)
    verify_snapshot()


def job_ids(raw):
    return sorted({match.group(0).split(".")[0] for match in JOB_RE.finditer(raw)})


def expected(key, name, arguments):
    if key.startswith("stage_"):
        cpu, mem = 4, 16
    elif key.startswith("physical_"):
        cpu, mem = 6, 8
    else:
        cpu, mem = 2, 8
    dependency = ""
    variables = {}
    for position, argument in enumerate(arguments):
        if argument == "-W":
            dependency = arguments[position + 1].removeprefix("depend=")
        elif argument == "-v":
            variables = dict(part.split("=", 1) for part in arguments[position + 1].split(","))
    return {"name": name, "queue": "mendels_q", "place": "free:shared",
            "ncpus": cpu, "mem_gb": mem, "dependency_ids": job_ids(dependency),
            "dependency_kind": dependency.split(":")[0] if dependency else None,
            "variables": variables}


def verify_accepted(job, declared):
    if not JOB_RE.fullmatch(job):
        raise ValueError(f"Malformed accepted job ID: {job}")
    raw = subprocess.run(["/opt/pbs/bin/qstat", "-x", "-t", "-f", "-F", "json", job],
                         check=True, capture_output=True, text=True, timeout=60).stdout
    jobs = json.loads(raw)["Jobs"]
    if set(jobs) != {job}:
        raise ValueError(f"Exact qstat ID mismatch: {job}")
    fields = jobs[job]
    resources = fields["Resource_List"]
    select = str(resources.get("select", ""))
    cpu = str(resources.get("ncpus", ""))
    mem = str(resources.get("mem", "")).lower()
    if fields["Job_Name"] != declared["name"] or \
       fields["queue"].split("@")[0] != declared["queue"] or \
       resources.get("place") != declared["place"] or \
       not (cpu == str(declared["ncpus"]) or f'ncpus={declared["ncpus"]}' in select) or \
       not (mem == f'{declared["mem_gb"]}gb' or f'mem={declared["mem_gb"]}gb' in select):
        raise ValueError(f"Accepted PBS resources/name changed: {job}")
    dependence = str(fields.get("depend", fields.get("Dependency", "")))
    inbound = ",".join(clause for clause in dependence.split(",") if clause.startswith(("afterany:", "afterok:")))
    if job_ids(inbound) != declared["dependency_ids"] or \
       (declared["dependency_kind"] and declared["dependency_kind"] not in dependence):
        raise ValueError(f"Accepted PBS dependency changed: {job}: {dependence}")
    raw_variables = fields.get("Variable_List", "")
    for key, value in declared["variables"].items():
        if isinstance(raw_variables, dict):
            observed = str(raw_variables.get(key))
        else:
            observed = next((part.split("=", 1)[1] for part in str(raw_variables).split(",")
                             if part.startswith(f"{key}=")), None)
        if observed != value:
            raise ValueError(f"Accepted PBS variable {key} changed: {job}")
    return {"job_id": job, "name": fields["Job_Name"], "queue": fields["queue"],
            "place": resources["place"], "ncpus": cpu, "mem": mem,
            "dependency": dependence, "variables": declared["variables"],
            "job_state": fields.get("job_state")}


def submit_one(state, key, name, arguments):
    declared = expected(key, name, arguments)
    if key in state["jobs"]:
        if state["jobs"][key] != next(a["job_id"] for a in state["attempts"] if a["key"] == key):
            raise ValueError(f"Accepted ledger job/attempt mismatch: {key}")
        verify_accepted(state["jobs"][key], declared)
        return state["jobs"][key]
    if any(attempt["key"] == key for attempt in state["attempts"]):
        raise RuntimeError(f"Unresolved previous submit attempt: {key}; reconcile exact PBS ID manually")
    attempt = {"key": key, "name": name, "arguments": arguments,
               "expected": declared, "status": "attempting", "started_at_unix": time.time()}
    state["attempts"].append(attempt)
    dump(OUT / "job_ledger.json", state)
    try:
        job = submit_qsub(["-N", name, *arguments], host="local", timeout=60)
    except Exception as error:
        attempt.update(status="ambiguous_after_submit_attempt",
                       error=f"{type(error).__name__}: {error}")
        dump(OUT / "job_ledger.json", state)
        raise
    attempt.update(status="accepted_unverified", job_id=job)
    dump(OUT / "job_ledger.json", state)
    verification = verify_accepted(job, declared)
    attempt.update(status="accepted_verified", verification=verification)
    state["jobs"][key] = job
    dump(OUT / "job_ledger.json", state)
    print(key, job, flush=True)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true", required=True)
    parser.parse_args()
    if not Path("/opt/pbs/bin/qstat").exists() or not Path("/usr/local/bin/qsub").exists():
        raise RuntimeError("Launch only on normal Zeus with PBS installed")
    check_inputs()
    review = json.loads((OUT / "primary_review.json").read_text())
    if review["status"] != "approved" or review["protocol_sha256"] != sha(CODE / "protocol.json"):
        raise ValueError("No matching primary scientific approval")
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot()
    ledger = OUT / "job_ledger.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else {
        "study": "ae40_matched_inter_dose_v1", "protocol_sha256": sha(CODE / "protocol.json"),
        "source_snapshot_hashes_sha256": sha(OUT / "source_snapshot/hashes.json"),
        "primary_review_sha256": sha(OUT / "primary_review.json"),
        "attempts": [], "jobs": {}}
    if state["study"] != "ae40_matched_inter_dose_v1" or \
       state["protocol_sha256"] != sha(CODE / "protocol.json") or \
       state["source_snapshot_hashes_sha256"] != sha(OUT / "source_snapshot/hashes.json") or \
       state["primary_review_sha256"] != sha(OUT / "primary_review.json"):
        raise ValueError("Submission ledger/review/source snapshot changed")
    dump(ledger, state)
    stage_jobs = []
    for slot, first in enumerate(range(80, 120, 5)):
        batch = tuple(range(first, first + 5))
        key = "stage_" + "_".join(map(str, batch))
        stage_jobs.append(submit_one(state, key, f"adose_s{slot}_1027",
                                     ["-v", "BATCH=" + ":".join(map(str, batch)),
                                      str(CODE / "prepare.pbs")]))
    merge = submit_one(state, "merge", "adose_free_1027",
                       ["-W", "depend=afterany:" + ":".join(stage_jobs), str(CODE / "merge.pbs")])
    physical_jobs = []
    for index in IDS:
        physical_jobs.append(submit_one(state, f"physical_{index}", f"adose_p{index}_1027",
                                        ["-W", f"depend=afterany:{merge}", "-v", f"INDEX={index}",
                                         str(CODE / "physical.pbs")]))
    submit_one(state, "collector", "adose_aud_1027",
               ["-W", "depend=afterany:" + ":".join(physical_jobs), str(CODE / "collect.pbs")])


if __name__ == "__main__":
    main()
