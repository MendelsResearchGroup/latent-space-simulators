"""Run the ten paired spatial AE fits sequentially under one GPU reservation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from hpc.experiments.paper_spatial_jepa_2d_v3 import run as S


def write(value):
    S.J.dump(S.OUT / "ae_worker_status.json", value)


def main():
    S.verify_manifest()
    S.OUT.mkdir(parents=True, exist_ok=True)
    status = {"status": "benchmarking", "host": os.uname().nodename,
              "pid": os.getpid(), "protocol_sha256": S.J.sha(S.CODE / "protocol.json"),
              "runner_sha256": S.J.sha(S.CODE / "run.py"),
              "worker_sha256": S.J.sha(Path(__file__)),
              "helper_sha256": S.J.sha(Path(S.S.__file__)),
              "started_at": datetime.now(timezone.utc).isoformat(), "fits": []}
    write(status)
    benchmark_file = S.OUT / "batch_benchmark.json"
    if benchmark_file.exists():
        status["status"] = "failed"
        write(status)
        raise FileExistsError("GPU benchmark already exists; inspect it before relaunch")
    with (S.OUT / "batch_benchmark.log").open("w") as stream:
        result = subprocess.run([sys.executable, "-m",
            "hpc.experiments.paper_spatial_jepa_2d_v3.benchmark"],
            cwd=S.ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not benchmark_file.exists() or json.loads(benchmark_file.read_text())["status"] != "passed":
        status["status"] = "failed"
        status["benchmark_returncode"] = result.returncode
        write(status)
        raise RuntimeError("Spatial GPU batch benchmark failed; training was not started")
    order = [(seed, arm) for seed in S.P["seeds"] for arm in S.P["arms"]]
    status.update(status="running", order=order,
                  benchmark_sha256=S.J.sha(benchmark_file),
                  selected_microbatch=json.loads(benchmark_file.read_text())["selected_microbatch"])
    write(status)
    for seed, arm in order:
        label = f"{arm}_s{seed}"
        status["current"] = label
        write(status)
        command = [sys.executable, "-m", "hpc.experiments.paper_spatial_jepa_2d_v3.run",
                   "--stage", "ae", "--arm", arm, "--seed", str(seed)]
        with (S.OUT / f"ae_worker_{label}.log").open("w") as stream:
            result = subprocess.run(command, cwd=S.ROOT, stdout=stream, stderr=subprocess.STDOUT)
        receipt = S.OUT / label / "ae_completed.json"
        row = {"seed": seed, "arm": arm, "returncode": result.returncode,
               "receipt_sha256": S.J.sha(receipt) if receipt.exists() else None,
               "finished_at": datetime.now(timezone.utc).isoformat()}
        status["fits"].append(row)
        if result.returncode or row["receipt_sha256"] is None or json.loads(receipt.read_text())["status"] != "completed":
            status["status"] = "failed"
            write(status)
            raise RuntimeError(f"AE fit failed: {label}")
        write(status)
    status.update(status="completed", current=None,
                  finished_at=datetime.now(timezone.utc).isoformat())
    write(status)


if __name__ == "__main__":
    main()
