"""Run all matched JEPA/control fits serially under one PC GPU reservation."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/paper_jepa_2d_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_status(value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "worker_status.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def main():
    order = [(seed, arm) for seed in P["seeds"] for arm in P["arms"]]
    manifest = {"status": "running", "host": os.uname().nodename,
                "protocol_sha256": sha(CODE / "protocol.json"),
                "runner_sha256": sha(CODE / "run_v3.py"),
                "worker_sha256": sha(Path(__file__)), "order": order,
                "started_at": datetime.now(timezone.utc).isoformat(), "fits": []}
    write_status(manifest)
    for seed, arm in order:
        label = f"{arm}_s{seed}"
        manifest["current"] = label
        write_status(manifest)
        command = [sys.executable, "-m", "hpc.experiments.paper_jepa_2d_v1.run_v3",
                   "--arm", arm, "--seed", str(seed)]
        with (OUT / f"worker_{label}.log").open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        receipt = OUT / label / "fit_completed.json"
        row = {"seed": seed, "arm": arm, "returncode": result.returncode,
               "fit_receipt_sha256": sha(receipt) if receipt.exists() else None,
               "finished_at": datetime.now(timezone.utc).isoformat()}
        manifest["fits"].append(row)
        if result.returncode != 0 or row["fit_receipt_sha256"] is None:
            manifest["status"] = "failed"
            write_status(manifest)
            raise RuntimeError(f"Fit failed: {label}")
        if json.loads(receipt.read_text())["status"] != "completed":
            manifest["status"] = "selection_failure"
            write_status(manifest)
            raise RuntimeError(f"No eligible selected checkpoint: {label}")
    manifest["status"] = "completed"
    manifest["current"] = None
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_status(manifest)


if __name__ == "__main__":
    main()
