"""Submit the frozen low-T spatial JEPA PBS dependency chain once."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from hpc.submission import submit_qsub

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_jepa_lowt_v1"
SNAPSHOT = OUT / "pbs_code_v2"
MANIFEST = OUT / "pbs_submission.json"
PYTHON = Path("/rg/mendels_prj/alexander.z/DL-course-project/.venv/bin/python")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hashes(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha(path) for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "hashes.json" and "__pycache__" not in path.parts}


def write(value) -> None:
    pending = MANIFEST.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(MANIFEST)


def freeze() -> str:
    if SNAPSHOT.exists():
        expected = json.loads((SNAPSHOT / "hashes.json").read_text())
        if hashes(SNAPSHOT) != expected:
            raise ValueError("Existing PBS snapshot changed")
        return sha(SNAPSHOT / "hashes.json")
    SNAPSHOT.mkdir(parents=True)
    shutil.copytree(ROOT / "src", SNAPSHOT / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    target = SNAPSHOT / "hpc/experiments/paper_jepa_lowt_v1"
    shutil.copytree(CODE, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (SNAPSHOT / "hashes.json").write_text(json.dumps(hashes(SNAPSHOT), indent=2, sort_keys=True) + "\n")
    return sha(SNAPSHOT / "hashes.json")


def stage_specs():
    return [
        ("one_123", "fit.pbs", "gpu_v100_q", {"ncpus": 8, "ngpus": 1, "mem": "24gb", "walltime": "24:00:00"}, None, {"LSS_STUDY": "one", "LSS_SEED": "123"}),
        ("one_456", "fit.pbs", "gpu_v100_q", {"ncpus": 8, "ngpus": 1, "mem": "24gb", "walltime": "24:00:00"}, "one_123", {"LSS_STUDY": "one", "LSS_SEED": "456"}),
        ("one_786", "fit.pbs", "gpu_v100_q", {"ncpus": 8, "ngpus": 1, "mem": "24gb", "walltime": "24:00:00"}, "one_456", {"LSS_STUDY": "one", "LSS_SEED": "786"}),
        ("forty_123", "fit.pbs", "gpu_v100_q", {"ncpus": 8, "ngpus": 1, "mem": "32gb", "walltime": "72:00:00"}, "one_786", {"LSS_STUDY": "forty", "LSS_SEED": "123"}),
        ("figure_one", "evaluate.pbs", "mendels_q", {"ncpus": 8, "mem": "32gb", "walltime": "24:00:00"}, "one_786", {"LSS_ACTION": "one"}),
        ("figure_two", "evaluate.pbs", "mendels_q", {"ncpus": 8, "mem": "32gb", "walltime": "24:00:00"}, "forty_123", {"LSS_ACTION": "two"}),
        ("shape_plot", "shape.pbs", "mendels_q", {"ncpus": 2, "mem": "8gb", "walltime": "02:00:00"}, "figure_two", {}),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pbs_logs").mkdir(exist_ok=True)
    with (OUT / "pbs_submit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot_hash = freeze()
        original = ROOT / "hpc/experiments/paper_jepa_lowt_v1/protocol.json"
        if not PYTHON.is_file() or not original.is_file():
            raise FileNotFoundError("PBS environment or frozen protocol absent")
        value = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {
            "study": "paper_jepa_lowt_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "submit_host": "zeus", "project_root": str(ROOT), "code_root": str(SNAPSHOT),
            "snapshot_manifest_sha256": snapshot_hash, "protocol_sha256": sha(original),
            "python": str(PYTHON), "python_sha256": sha(PYTHON),
            "python_version": sys.version, "pbs_logs": str(OUT / "pbs_logs"),
            "jobs": {}}
        if value["snapshot_manifest_sha256"] != snapshot_hash or value["protocol_sha256"] != sha(original):
            raise ValueError("PBS submission recipe changed")
        write(value)
        for key, script, queue, resources, dependency, extra in stage_specs():
            if key in value["jobs"]:
                if value["jobs"][key]["status"] != "submitted":
                    raise RuntimeError(f"Ambiguous prior submission for {key}; inspect PBS before retry")
                continue
            env = {"LSS_PROJECT_ROOT": str(ROOT), "LSS_CODE_ROOT": str(SNAPSHOT), **extra}
            args = ["-N", f"jepa_{key[:9]}"]
            if dependency:
                args += ["-W", f"depend=afterok:{value['jobs'][dependency]['job_id']}"]
            if key == "forty_123":
                args += ["-l", "select=1:ncpus=8:ngpus=1:mem=32gb", "-l", "walltime=72:00:00"]
            args += ["-v", ",".join(f"{name}={setting}" for name, setting in env.items()),
                     str(SNAPSHOT / "hpc/experiments/paper_jepa_lowt_v1" / script)]
            row = {"stage": key, "script": script, "queue": queue, "resources": resources,
                   "dependency": dependency, "qsub_arguments": args,
                   "submitted_utc": datetime.now(timezone.utc).isoformat(),
                   "status": "submitting"}
            value["jobs"][key] = row
            write(value)
            job_id = submit_qsub(args, host="zeus", timeout=20.)
            row.update(status="submitted", job_id=job_id)
            write(value)
            print(key, job_id, flush=True)


if __name__ == "__main__":
    main()
