"""Freeze and submit the result collector after both figure evaluations."""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from hpc.submission import submit_qsub


ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_jepa_lowt_v1"
SNAPSHOT = OUT / "pbs_collect_code_v1"
MANIFEST = OUT / "pbs_submission.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hashes(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha(path) for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "hashes.json" and "__pycache__" not in path.parts}


def write(value: dict) -> None:
    pending = MANIFEST.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(MANIFEST)


def freeze() -> str:
    if SNAPSHOT.exists():
        if hashes(SNAPSHOT) != json.loads((SNAPSHOT / "hashes.json").read_text()):
            raise ValueError("Collector source snapshot changed")
    else:
        SNAPSHOT.mkdir(parents=True)
        shutil.copytree(ROOT / "src", SNAPSHOT / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
        shutil.copytree(CODE, SNAPSHOT / "hpc/experiments/paper_jepa_lowt_v1",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (SNAPSHOT / "hashes.json").write_text(json.dumps(hashes(SNAPSHOT), indent=2, sort_keys=True) + "\n")
    return sha(SNAPSHOT / "hashes.json")


def main() -> None:
    with (OUT / "pbs_submit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value = json.loads(MANIFEST.read_text())
        snapshot_sha = freeze()
        value["execution_host_override"] = {
            "host": "Zeus PBS", "authorization": "explicit user request",
            "project_default": "user PC", "recorded_utc": datetime.now(timezone.utc).isoformat(),
        }
        if "collect" in value["jobs"]:
            if value["jobs"]["collect"].get("status") != "submitted":
                raise RuntimeError("Ambiguous collector submission; inspect PBS before retry")
            write(value)
            print("collect", value["jobs"]["collect"]["job_id"], flush=True)
            return
        figure_one = value["jobs"]["figure_one"]["job_id"]
        figure_two = value["jobs"]["figure_two"]["job_id"]
        args = [
            "-N", "jepa_collect", "-W", f"depend=afterok:{figure_one}:{figure_two}",
            "-v", f"LSS_PROJECT_ROOT={ROOT},LSS_CODE_ROOT={SNAPSHOT}",
            str(SNAPSHOT / "hpc/experiments/paper_jepa_lowt_v1/collect.pbs"),
        ]
        row = {
            "stage": "collect", "script": "collect.pbs", "queue": "mendels_q",
            "resources": {"ncpus": 2, "mem": "8gb", "walltime": "02:00:00"},
            "dependency": ["figure_one", "figure_two"], "qsub_arguments": args,
            "code_root": str(SNAPSHOT), "snapshot_manifest_sha256": snapshot_sha,
            "collector_sha256": sha(SNAPSHOT / "hpc/experiments/paper_jepa_lowt_v1/collect.py"),
            "submitted_utc": datetime.now(timezone.utc).isoformat(), "status": "submitting",
        }
        value["jobs"]["collect"] = row
        write(value)
        job_id = submit_qsub(args, host="zeus", timeout=20.)
        row.update(status="submitted", job_id=job_id)
        write(value)
        print("collect", job_id, flush=True)


if __name__ == "__main__":
    main()
