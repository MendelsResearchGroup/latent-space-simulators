"""Run ten CPU fits sequentially, resuming completed epoch boundaries."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from hpc.experiments.paper_prop_source_balance_v2 import run as G


def main():
    check = json.loads((G.OUT / "prelaunch_check.json").read_text())
    if (check["status"] != "passed" or
            check["protocol_sha256"] != G.G.sha(G.CODE / "protocol.json") or
            check["runner_sha256"] != G.G.sha(G.CODE / "run.py")):
        raise ValueError("Prelaunch check does not match frozen code")
    order = [(seed, arm) for seed in G.P["seeds"] for arm in G.P["arms"]]
    for seed, arm in order:
        folder = G.OUT / f"{arm}_s{seed}"
        frozen = folder / "selected_frozen.json"
        completed = folder / "fit_completed.json"
        if frozen.exists() and completed.exists():
            receipt = json.loads(frozen.read_text())
            fit_receipt = json.loads(completed.read_text())
            if (receipt["status"] != "frozen_before_heldout" or
                    fit_receipt["status"] != "completed" or
                    receipt["protocol_sha256"] != check["protocol_sha256"] or
                    receipt["runner_sha256"] != check["runner_sha256"]):
                raise ValueError(f"Existing fit changed: {folder}")
            print("already completed", arm, seed, flush=True)
            continue
        if frozen.exists() != completed.exists():
            raise RuntimeError(f"Incomplete terminal receipts: {folder}")
        print("starting", arm, seed, flush=True)
        subprocess.run([sys.executable, "-m", "hpc.experiments.paper_prop_source_balance_v2.run",
                        "--arm", arm, "--seed", str(seed)], check=True, env=os.environ.copy())
    G.G.dump(G.OUT / "worker_completed.json", {"status": "completed", "fits": len(order),
        "protocol_sha256": check["protocol_sha256"], "runner_sha256": check["runner_sha256"]})


if __name__ == "__main__":
    main()
