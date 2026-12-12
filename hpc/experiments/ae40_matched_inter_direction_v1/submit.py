"""Submit the frozen matched-direction study with an append-only attempt ledger."""
from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.ae40_matched_inter_direction_v1.common import (
    CODE, OUT, IDS, sha, dump, verify_source_snapshot,
)

JOB_RE = re.compile(r"\d+(?:\[\d*\])?\.[\w.-]+")


def source_paths():
    files = list(CODE.glob("*.py")) + list(CODE.glob("*.pbs")) + [CODE / "protocol.json", ROOT / "hpc/submission.py"]
    for directory in ("mini_temperature200_ae40_node_joint10",
                      "mini_temperature200_ae40_node_fixedk40",
                      "mini_temperature200_ae40_node_geometry",
                      "mini_temperature200_ae40_node_geometry_larger",
                      "mini_temperature200_ae40_node_geometry_fixed_boundary_v2",
                      "mini_temperature200_frames500", "mini_temperature200_rc40_early"):
        files.extend((ROOT / "hpc/experiments" / directory).glob("*.py"))
    files.extend((ROOT / "src/lss").rglob("*.py"))
    files.extend((ROOT / "tools/analysis").glob("*.py"))
    return sorted(set(files))


def snapshot():
    target = OUT / "source_snapshot"
    if target.exists():
        verify_source_snapshot()
        return
    target.mkdir(parents=True)
    hashes = {}
    for source in source_paths():
        relative = source.relative_to(ROOT)
        copy = target / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, copy)
        hashes[str(relative)] = sha(source)
    dump(target / "hashes.json", hashes)
    verify_source_snapshot()


def remote_output(argv):
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "zeus", shlex.join(argv)]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    return result.stdout


def job_set(raw):
    return {match.group(0).split(".")[0] for match in JOB_RE.finditer(raw)}


def inbound_job_set(raw):
    """Ignore PBS beforeany links added to a parent after descendants submit."""
    return {job for clause in raw.split(",") if clause.startswith(("afterany:", "afterok:"))
            for job in job_set(clause)}


def expected_fields(key, name, arguments):
    resources = {"calibration": (4, 8), "prepare": (4, 16), "collector": (2, 8)}
    if key.startswith("rank_"):
        cpu, memory = 4, 8
    elif key.startswith("physical_"):
        cpu, memory = 6, 8
    else:
        cpu, memory = resources[key]
    dependency = ""
    variables = {}
    for position, argument in enumerate(arguments):
        if argument == "-W":
            dependency = arguments[position + 1].removeprefix("depend=")
        if argument == "-v":
            variables = dict(part.split("=", 1) for part in arguments[position + 1].split(","))
    return {"name": name, "queue": "mendels_q", "place": "free:shared",
            "ncpus": cpu, "mem_gb": memory, "dependency_ids": sorted(job_set(dependency)),
            "dependency_kind": dependency.split(":")[0] if dependency else None,
            "variables": variables}


def verify_accepted(job, expected):
    if not JOB_RE.fullmatch(job):
        raise ValueError(f"Malformed accepted job ID {job}")
    raw = remote_output(["/opt/pbs/bin/qstat", "-x", "-t", "-f", "-F", "json", job])
    payload = json.loads(raw)
    jobs = payload["Jobs"]
    if set(jobs) != {job}:
        raise ValueError(f"qstat returned unexpected exact IDs for {job}: {list(jobs)}")
    fields = jobs[job]
    resources = fields["Resource_List"]
    select = str(resources.get("select", ""))
    cpu = str(resources.get("ncpus", ""))
    mem = str(resources.get("mem", "")).lower()
    if fields["Job_Name"] != expected["name"] or \
       fields["queue"].split("@")[0] != expected["queue"] or \
       resources.get("place") != expected["place"] or \
       not (cpu == str(expected["ncpus"]) or f'ncpus={expected["ncpus"]}' in select) or \
       not (mem == f'{expected["mem_gb"]}gb' or f'mem={expected["mem_gb"]}gb' in select):
        raise ValueError(f"Accepted job resource/name mismatch for {job}")
    depend = str(fields.get("depend", fields.get("Dependency", "")))
    if sorted(inbound_job_set(depend)) != expected["dependency_ids"] or \
       (expected["dependency_kind"] is not None and expected["dependency_kind"] not in depend):
        raise ValueError(f"Accepted job dependency mismatch for {job}: {depend}")
    variables = fields.get("Variable_List", "")
    for key, value in expected["variables"].items():
        if isinstance(variables, dict):
            observed = str(variables.get(key))
        else:
            observed = next((part.split("=", 1)[1] for part in str(variables).split(",")
                             if part.startswith(f"{key}=")), None)
        if observed != value:
            raise ValueError(f"Accepted job {key} mismatch for {job}")
    return {"exact_job_id": job, "job_name": fields["Job_Name"], "queue": fields["queue"],
            "place": resources["place"], "select": select, "ncpus": cpu, "mem": mem,
            "dependency": depend, "dependency_ids": sorted(inbound_job_set(depend)),
            "variables": expected["variables"], "job_state": fields.get("job_state")}


def reconcile_unique(job_name, expected):
    output = remote_output(["/opt/pbs/bin/qselect", "-N", job_name])
    candidates = [line.strip() for line in output.splitlines() if JOB_RE.fullmatch(line.strip())]
    if len(candidates) != 1:
        raise RuntimeError(f"Ambiguous qsub outcome for {job_name}: {candidates}")
    job = candidates[0]
    return job, verify_accepted(job, expected)


def submit(state, key, name, arguments):
    expected = expected_fields(key, name, arguments)
    if key in state["jobs"]:
        verification = verify_accepted(state["jobs"][key], expected)
        state.setdefault("reverified", {})[key] = verification
        dump(OUT / "job_ledger.json", state)
        return state["jobs"][key]
    prior = [a for a in state["attempts"] if a["key"] == key]
    if prior:
        attempt = prior[-1]
        if attempt["status"] in ("accepted_unverified", "accepted_verification_failed"):
            job = attempt["job_id"]
            verification = verify_accepted(job, expected)
            attempt.update(status="reconciled_exact_id", verification=verification)
            state["jobs"][key] = job
            dump(OUT / "job_ledger.json", state)
            return job
        if attempt["status"] != "ambiguous":
            raise RuntimeError(f"Unresolved prior attempt for {key}")
        job, verification = reconcile_unique(name, expected)
        attempt.update(status="reconciled_by_name_then_exact_id", job_id=job, verification=verification)
        state["jobs"][key] = job
        dump(OUT / "job_ledger.json", state)
        return job
    attempt = {"key": key, "job_name": name, "arguments": arguments, "expected": expected, "status": "attempting",
               "started_at_unix": time.time()}
    state["attempts"].append(attempt)
    dump(OUT / "job_ledger.json", state)
    try:
        job = submit_qsub(["-N", name, *arguments], host="zeus", timeout=60)
    except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError) as error:
        attempt.update(status="ambiguous", error=f"{type(error).__name__}: {error}")
        dump(OUT / "job_ledger.json", state)
        job, verification = reconcile_unique(name, expected)
        attempt.update(status="reconciled_by_name_then_exact_id", job_id=job, verification=verification)
    else:
        attempt.update(status="accepted_unverified", job_id=job)
        dump(OUT / "job_ledger.json", state)
        try:
            verification = verify_accepted(job, expected)
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError) as error:
            attempt.update(status="accepted_verification_failed",
                           verification_error=f"{type(error).__name__}: {error}")
            dump(OUT / "job_ledger.json", state)
            raise
        attempt.update(status="submitted", verification=verification)
    state["jobs"][key] = job
    dump(OUT / "job_ledger.json", state)
    print(key, job, flush=True)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true", required=True)
    parser.parse_args()
    if not (CODE / "protocol.json").exists():
        raise FileNotFoundError("Frozen protocol missing")
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot()
    ledger = OUT / "job_ledger.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else {
        "study": "ae40_matched_inter_direction_v1", "protocol_sha256": sha(CODE / "protocol.json"),
        "snapshot_hashes_sha256": sha(OUT / "source_snapshot/hashes.json"),
        "attempts": [], "jobs": {}}
    if state["protocol_sha256"] != sha(CODE / "protocol.json") or \
       state["snapshot_hashes_sha256"] != sha(OUT / "source_snapshot/hashes.json"):
        raise ValueError("Submission ledger source/protocol changed")
    dump(ledger, state)
    calibration = submit(state, "calibration", "ami_cal_261026", [str(CODE / "calibration.pbs")])
    ranking = {}
    for key, batch in (("rank_80_84", "80:81:82:83:84"), ("rank_85_89", "85:86:87:88:89")):
        ranking[key] = submit(state, key, "ami_r0_261026" if key == "rank_80_84" else "ami_r1_261026",
                              ["-W", f"depend=afterany:{calibration}", "-v", f"BATCH={batch}",
                               str(CODE / "rank.pbs")])
    rank_dependency = "afterany:" + ":".join(ranking[key] for key in ("rank_80_84", "rank_85_89"))
    freeze = submit(state, "prepare", "ami_free_261026",
                    ["-W", f"depend={rank_dependency}", str(CODE / "prepare.pbs")])
    physical = {}
    for index in IDS:
        physical[index] = submit(state, f"physical_{index}", f"ami_p{index}_261026",
                                 ["-W", f"depend=afterany:{freeze}", "-v", f"INDEX={index}",
                                  str(CODE / "physical.pbs")])
    dependency = "afterany:" + ":".join(physical[index] for index in IDS)
    submit(state, "collector", "am_aud_261026",
           ["-W", f"depend={dependency}", str(CODE / "collect.pbs")])


if __name__ == "__main__":
    main()
