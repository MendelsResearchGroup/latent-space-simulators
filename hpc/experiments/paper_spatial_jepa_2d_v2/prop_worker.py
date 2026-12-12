"""Fit each CPU H8 propagator when its selected spatial AE cache is frozen."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from hpc.experiments.paper_spatial_jepa_2d_v2 import run as S


def write(value):
    S.J.dump(S.OUT / "prop_worker_status.json", value)


def main():
    S.verify_manifest()
    S.OUT.mkdir(parents=True, exist_ok=True)
    order = [(seed, arm) for seed in S.P["seeds"] for arm in S.P["arms"]]
    status = {"status": "waiting", "host": os.uname().nodename,
              "pid": os.getpid(), "protocol_sha256": S.J.sha(S.CODE / "protocol.json"),
              "runner_sha256": S.J.sha(S.CODE / "run.py"),
              "worker_sha256": S.J.sha(Path(__file__)),
              "started_at": datetime.now(timezone.utc).isoformat(),
              "order": order, "fits": []}
    write(status)
    for seed, arm in order:
        label = f"{arm}_s{seed}"
        ae_receipt = S.OUT / label / "ae_completed.json"
        while not ae_receipt.exists():
            ae_worker = S.OUT / "ae_worker_status.json"
            controller = S.OUT / "queue_controller_status.json"
            if controller.exists() and json.loads(controller.read_text())["status"] == "upstream_failure":
                status.update(status="upstream_failure", current=label)
                write(status)
                raise RuntimeError("Temporal GPU worker failed before spatial AE launch")
            if ae_worker.exists() and json.loads(ae_worker.read_text())["status"] == "failed":
                status.update(status="upstream_failure", current=label)
                write(status)
                raise RuntimeError("AE worker failed before selected cache existed")
            status.update(status="waiting", current=label,
                          checked_at=datetime.now(timezone.utc).isoformat())
            write(status)
            time.sleep(300)
        if json.loads(ae_receipt.read_text())["status"] != "completed":
            raise RuntimeError(f"AE receipt invalid: {label}")
        status.update(status="running", current=label)
        write(status)
        command = [sys.executable, "-m", "hpc.experiments.paper_spatial_jepa_2d_v2.run",
                   "--stage", "prop", "--arm", arm, "--seed", str(seed)]
        with (S.OUT / f"prop_worker_{label}.log").open("w") as stream:
            result = subprocess.run(command, cwd=S.ROOT, stdout=stream, stderr=subprocess.STDOUT)
        receipt = S.OUT / label / "prop_completed.json"
        row = {"seed": seed, "arm": arm, "returncode": result.returncode,
               "receipt_sha256": S.J.sha(receipt) if receipt.exists() else None,
               "finished_at": datetime.now(timezone.utc).isoformat()}
        status["fits"].append(row)
        if result.returncode or row["receipt_sha256"] is None or json.loads(receipt.read_text())["status"] != "completed":
            status["status"] = "failed"
            write(status)
            raise RuntimeError(f"Propagator fit failed: {label}")
        write(status)
    status.update(status="completed", current=None,
                  finished_at=datetime.now(timezone.utc).isoformat())
    write(status)


if __name__ == "__main__":
    main()
