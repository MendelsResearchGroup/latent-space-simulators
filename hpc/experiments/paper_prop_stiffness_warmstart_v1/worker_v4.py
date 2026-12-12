"""Run five declared warm-start fits sequentially on the PC."""
from __future__ import annotations

import os
import subprocess
import sys

from hpc.experiments.paper_prop_stiffness_warmstart_v1 import run_v4 as W


def main():
    for seed in W.P["seeds"]:
        folder = W.OUT / f"warmstart_balanced_mean_s{seed}"
        frozen_path = folder / "selected_frozen.json"
        completed_path = folder / "fit_completed.json"
        if frozen_path.exists() and completed_path.exists():
            import json
            frozen = json.loads(frozen_path.read_text())
            completed = json.loads(completed_path.read_text())
            if (frozen["status"] != "frozen_before_heldout" or completed["status"] != "completed"
                    or frozen["protocol_sha256"] != W.G.sha(W.CODE / "protocol.json")
                    or frozen["runner_sha256"] != W.G.sha(W.CODE / "run_v4.py")):
                raise ValueError(f"Completed warmstart fit changed: {folder}")
            print("already completed", seed, flush=True)
            continue
        if frozen_path.exists() != completed_path.exists():
            raise RuntimeError(f"Incomplete terminal receipts: {folder}")
        print("starting warmstart", seed, flush=True)
        subprocess.run([sys.executable, "-m", "hpc.experiments.paper_prop_stiffness_warmstart_v1.run_v4",
                        "--seed", str(seed)], check=True, env=os.environ.copy())
    W.G.dump(W.OUT / "worker_completed.json", {"status": "completed", "fits": len(W.P["seeds"]),
        "protocol_sha256": W.G.sha(W.CODE / "protocol.json"),
        "runner_sha256": W.G.sha(W.CODE / "run_v4.py")})


if __name__ == "__main__":
    main()
