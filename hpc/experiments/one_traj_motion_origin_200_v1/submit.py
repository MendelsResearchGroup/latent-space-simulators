"""Freeze and submit the reviewed one-trajectory motion-origin study once."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/one_traj_motion_origin_200_v1"
OUT = ROOT / "notebooks/results/one_traj_motion_origin_200_v1"
SNAPSHOT = OUT / "source_snapshot/code_v1"
LEDGER = OUT / "job_ledger.json"
REVIEW = OUT / "primary_review.json"
PYTHON = Path("/rg/mendels_prj/alexander.z/DL-course-project/.venv/bin/python")
GRAPH_UTILS = PYTHON.parent.parent / "lib/python3.10/site-packages/graph_utils"
LEGACY_V6 = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6"
LEGACY_V5_EVALUATOR = ROOT / "notebooks/results/all4_coverage_1000/code_v5/evaluate.py"
STUDY_FILES = ("protocol.json", "run.py", "submit.py", "prepare.pbs", "fit.pbs", "evaluate.pbs", "collect.pbs")
ARMS = ("frame0_only", "short", "full")
SEEDS = (123, 456, 786)
CELLS = tuple((arm, seed) for arm in ARMS for seed in SEEDS)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def snapshot_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(SNAPSHOT)): sha(path)
        for path in sorted(SNAPSHOT.rglob("*"))
        if path.is_file() and path != SNAPSHOT / "manifest.json" and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }


def verify_snapshot(ledger: dict) -> None:
    manifest = SNAPSHOT / "manifest.json"
    if not manifest.is_file() or sha(manifest) != ledger["snapshot_manifest_sha256"]:
        raise ValueError("Frozen source manifest is missing or changed")
    expected = json.loads(manifest.read_text())
    if expected["files"] != snapshot_hashes():
        raise ValueError("Frozen source snapshot changed")
    if expected["reviewed_run_sha256"] != ledger["reviewed_run_sha256"] or \
            expected["reviewed_protocol_sha256"] != ledger["reviewed_protocol_sha256"]:
        raise ValueError("Reviewed source identities changed")
    if expected["data_manifest_sha256"] != sha(ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"):
        raise ValueError("Original data manifest changed")
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)


def frozen_submit_qsub(arguments: list[str]) -> str:
    helper = SNAPSHOT / "hpc/submission.py"
    spec = importlib.util.spec_from_file_location("one_traj_frozen_submission", helper)
    if spec is None or spec.loader is None:
        raise ImportError(helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.submit_qsub(arguments, host="zeus", timeout=120)


def freeze(reviewed_run_sha256: str, reviewed_protocol_sha256: str) -> None:
    if SNAPSHOT.exists() or LEDGER.exists() or REVIEW.exists():
        raise FileExistsError("Study is already frozen or submitted; preserve existing artifacts")
    if sha(HERE / "run.py") != reviewed_run_sha256 or sha(HERE / "protocol.json") != reviewed_protocol_sha256:
        raise ValueError("Reviewed run/protocol hashes do not match current sources")
    for name in STUDY_FILES:
        if not (HERE / name).is_file():
            raise FileNotFoundError(HERE / name)
    if not GRAPH_UTILS.is_dir() or not LEGACY_V6.is_dir() or not LEGACY_V5_EVALUATOR.is_file():
        raise FileNotFoundError("Frozen evaluator or installed graph_utils source missing")
    SNAPSHOT.mkdir(parents=True)
    for name in STUDY_FILES:
        shutil.copy2(HERE / name, SNAPSHOT / name)
    copied_submit_helper = SNAPSHOT / "hpc/submission.py"
    copied_submit_helper.parent.mkdir()
    shutil.copy2(ROOT / "hpc/submission.py", copied_submit_helper)
    copied_src = SNAPSHOT / "src"
    copied_src.mkdir()
    shutil.copytree(ROOT / "src/lss", copied_src / "lss",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    shutil.copytree(GRAPH_UTILS, copied_src / "graph_utils",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    copied_v6 = SNAPSHOT / "notebooks/results/mini_temperature200_frames500/code_v6"
    copied_v6.parent.mkdir(parents=True)
    shutil.copytree(LEGACY_V6, copied_v6,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    copied_v5 = SNAPSHOT / "notebooks/results/all4_coverage_1000/code_v5/evaluate.py"
    copied_v5.parent.mkdir(parents=True)
    shutil.copy2(LEGACY_V5_EVALUATOR, copied_v5)
    manifest = {
        "files": snapshot_hashes(),
        "reviewed_run_sha256": reviewed_run_sha256,
        "reviewed_protocol_sha256": reviewed_protocol_sha256,
        "data_manifest_sha256": sha(ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"),
        "python_executable": str(PYTHON),
        "legacy_evaluator": str(copied_v6 / "evaluate.py"),
        "legacy_transitive_evaluator": str(copied_v5),
    }
    dump(SNAPSHOT / "manifest.json", manifest)
    review = {"reviewed_at_utc": now(), "run_sha256": reviewed_run_sha256,
              "protocol_sha256": reviewed_protocol_sha256,
              "scope": "Root-reviewed three-arm, three-seed, joint-source motion-origin matrix; no submission yet"}
    dump(REVIEW, review)
    ledger = {
        "status": "frozen_before_submission", "frozen_at_utc": now(),
        "snapshot": str(SNAPSHOT), "snapshot_manifest_sha256": sha(SNAPSHOT / "manifest.json"),
        "reviewed_run_sha256": reviewed_run_sha256,
        "reviewed_protocol_sha256": reviewed_protocol_sha256,
        "cells": [{"arm": arm, "seed": seed} for arm, seed in CELLS],
        "resources": {"queue": "mendels_q", "place": "free:shared",
                      "prepare": {"ncpus": 4, "mem": "8gb", "walltime": "02:00:00"},
                      "fit": {"ncpus": 8, "mem": "16gb", "walltime": "12:00:00"},
                      "evaluate": {"ncpus": 8, "mem": "16gb", "walltime": "06:00:00"},
                      "collect": {"ncpus": 2, "mem": "4gb", "walltime": "01:00:00"}},
        "jobs": {}, "attempts": {}, "final_test_used": False,
    }
    dump(LEDGER, ledger)
    print(json.dumps({"status": ledger["status"], "manifest_sha256": ledger["snapshot_manifest_sha256"]}))


def variables(arm: str | None = None, seed: int | None = None) -> str:
    values = {
        "LSS_CODE_ROOT": str(SNAPSHOT),
        "LSS_LEGACY_CODE_ROOT": str(SNAPSHOT / "notebooks/results/mini_temperature200_frames500/code_v6"),
    }
    if arm is not None:
        values["LSS_ARM"] = arm
    if seed is not None:
        values["LSS_SEED"] = str(seed)
    return ",".join(f"{key}={value}" for key, value in values.items())


def stage_arguments(key: str, jobs: dict) -> tuple[list[str], str | None, str]:
    if key == "prepare":
        name = "otm200_prepare"
        return ["-N", name, "-v", variables(), str(SNAPSHOT / "prepare.pbs")], None, name
    if key.startswith("fit:"):
        _, arm, seed_text = key.split(":")
        seed = int(seed_text)
        if (arm, seed) not in CELLS or "prepare" not in jobs:
            raise ValueError("Unknown fit cell or missing prepare job")
        dependency = f"afterany:{jobs['prepare']['job_id']}"
        name = f"otm_{arm[:4]}_s{seed}"
        return ["-N", name, "-W", f"depend={dependency}", "-v", variables(arm, seed),
                str(SNAPSHOT / "fit.pbs")], dependency, name
    if key == "evaluate":
        fit_ids = [jobs[f"fit:{arm}:{seed}"]["job_id"] for arm, seed in CELLS]
        dependency = "afterany:" + ":".join(fit_ids)
        name = "otm200_eval"
        return ["-N", name, "-W", f"depend={dependency}", "-v", variables(),
                str(SNAPSHOT / "evaluate.pbs")], dependency, name
    if key == "collect":
        dependency = f"afterany:{jobs['evaluate']['job_id']}"
        name = "otm200_collect"
        return ["-N", name, "-W", f"depend={dependency}", "-v", variables(),
                str(SNAPSHOT / "collect.pbs")], dependency, name
    raise ValueError(f"Unknown stage {key}")


def submit() -> None:
    ledger = json.loads(LEDGER.read_text())
    verify_snapshot(ledger)
    order = ["prepare", *(f"fit:{arm}:{seed}" for arm, seed in CELLS), "evaluate", "collect"]
    for key in order:
        if key in ledger["jobs"]:
            continue
        if key in ledger["attempts"]:
            raise RuntimeError(f"Previous {key} submission is uncertain; reconcile with PBS before continuing")
        arguments, dependency, name = stage_arguments(key, ledger["jobs"])
        attempt = {"status": "attempted_requires_reconciliation_if_uncertain", "at_utc": now(),
                   "arguments": arguments, "dependency": dependency, "job_name": name,
                   "snapshot_manifest_sha256": ledger["snapshot_manifest_sha256"]}
        ledger["attempts"][key] = attempt
        dump(LEDGER, ledger)
        try:
            job_id = frozen_submit_qsub(arguments)
        except Exception as error:
            ledger["attempts"][key]["error"] = repr(error)
            dump(LEDGER, ledger)
            raise
        attempt["status"] = "accepted"
        attempt["job_id"] = job_id
        ledger["jobs"][key] = {"job_id": job_id, "job_name": name,
                               "dependency": dependency, "accepted_at_utc": now()}
        ledger["status"] = "fully_submitted" if key == "collect" else "partially_submitted"
        dump(LEDGER, ledger)
        print(json.dumps({"stage": key, "job_id": job_id, "dependency": dependency}), flush=True)


def receipt() -> None:
    ledger = json.loads(LEDGER.read_text())
    verify_snapshot(ledger)
    if not ledger["jobs"]:
        raise ValueError("No accepted jobs to inspect")
    job_ids = [row["job_id"] for row in ledger["jobs"].values()]
    remote = ["/opt/pbs/bin/qstat", "-x", "-f", "-F", "json", *job_ids]
    import shlex
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "zeus", shlex.join(remote)]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    jobs = json.loads(result.stdout)["Jobs"]
    by_stage = {}
    for key, accepted in ledger["jobs"].items():
        job_id = accepted["job_id"]
        entry = jobs[job_id]
        if entry.get("Job_Name") != accepted["job_name"] or \
                not str(entry.get("Job_Owner", "")).startswith("alexander.z@"):
            raise ValueError(f"PBS accepted job identity mismatch: {key}/{job_id}")
        resources = entry.get("Resource_List", {})
        expected = ledger["resources"]["fit" if key.startswith("fit:") else key]
        if str(resources.get("ncpus")) != str(expected["ncpus"]) or \
                str(resources.get("mem", "")).lower() != expected["mem"] or \
                resources.get("place") != "free:shared" or \
                str(resources.get("walltime")) != expected["walltime"]:
            raise ValueError(f"PBS accepted resource mismatch: {key}/{job_id}")
        submit_arguments = str(entry.get("Submit_arguments", ""))
        if accepted["dependency"] and f"depend={accepted['dependency']}" not in submit_arguments:
            raise ValueError(f"PBS accepted dependency mismatch: {key}/{job_id}")
        variables_list = entry.get("Variable_List", {})
        if variables_list.get("LSS_CODE_ROOT") != str(SNAPSHOT) or \
                variables_list.get("LSS_LEGACY_CODE_ROOT") != str(SNAPSHOT / "notebooks/results/mini_temperature200_frames500/code_v6"):
            raise ValueError(f"PBS accepted frozen source path mismatch: {key}/{job_id}")
        by_stage[key] = {"job_id": job_id, "state": entry.get("job_state"),
                         "name": entry.get("Job_Name"), "dependency": accepted["dependency"],
                         "resources": resources}
    report = {"checked_at_utc": now(), "stages": by_stage}
    dump(OUT / "pbs_acceptance_receipt.json", report)
    print(json.dumps({"receipt": str(OUT / "pbs_acceptance_receipt.json"),
                      "accepted": len(by_stage)}, flush=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit", "receipt"))
    parser.add_argument("--run-sha")
    parser.add_argument("--protocol-sha")
    arguments = parser.parse_args()
    if arguments.operation == "freeze":
        if not arguments.run_sha or not arguments.protocol_sha:
            parser.error("freeze requires reviewed --run-sha and --protocol-sha")
        freeze(arguments.run_sha, arguments.protocol_sha)
    elif arguments.operation == "submit":
        submit()
    else:
        receipt()
