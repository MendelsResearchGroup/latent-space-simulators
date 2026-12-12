"""Wait for the temporal JEPA GPU worker, then use the shared PC submit template."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from hpc.experiments.paper_spatial_jepa_2d_v1 import run as S


def shared_submit():
    source = S.ROOT / "tools/remote.py"
    spec = importlib.util.spec_from_file_location("shared_pc_remote", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Shared PC submit helper unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = {"name": "paper_spatial_jepa_2d_v1_ae_worker", "gpu": True,
               "cpu_threads": 6,
               "python_args": ["hpc/experiments/paper_spatial_jepa_2d_v1/ae_worker.py"]}
    script = module.SUBMIT
    for key, value in (("__ROOT__", str(S.ROOT)),
                       ("__PYTHON__", module.REMOTE_PYTHON),
                       ("__PAYLOAD__", json.dumps(payload))):
        script = script.replace(key, repr(value))
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run([module.REMOTE_PYTHON, "-c", script], cwd=S.ROOT,
                            env=env, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main():
    S.verify_manifest()
    S.OUT.mkdir(parents=True, exist_ok=True)
    temporal = S.ROOT / "notebooks/results/paper_jepa_2d_v1/worker_status.json"
    lock = S.ROOT / "notebooks/results/remote_jobs/.gpu.lock"
    status = {"status": "waiting", "pid": os.getpid(), "host": os.uname().nodename,
              "temporal_status_path": str(temporal.relative_to(S.ROOT)),
              "protocol_sha256": S.J.sha(S.CODE / "protocol.json"),
              "controller_sha256": S.J.sha(Path(__file__)),
              "started_at": datetime.now(timezone.utc).isoformat()}
    S.J.dump(S.OUT / "queue_controller_status.json", status)
    while True:
        prior = json.loads(temporal.read_text()) if temporal.exists() else None
        if prior is not None and prior["status"] in ("failed", "selection_failure"):
            status.update(status="upstream_failure", temporal_status=prior["status"])
            S.J.dump(S.OUT / "queue_controller_status.json", status)
            raise RuntimeError("Temporal JEPA worker did not finish successfully")
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name",
                              "--format=csv,noheader"], capture_output=True, text=True, check=True)
        busy = any("python" in line.lower() for line in gpu.stdout.splitlines())
        if prior is not None and prior["status"] == "completed" and not busy and not lock.exists():
            break
        status.update(checked_at=datetime.now(timezone.utc).isoformat(),
                      temporal_status=prior["status"] if prior is not None else "missing",
                      gpu_python_busy=busy, gpu_lock_present=lock.exists())
        S.J.dump(S.OUT / "queue_controller_status.json", status)
        time.sleep(300)
    launched = shared_submit()
    status.update(status="submitted", submitted_at=datetime.now(timezone.utc).isoformat(),
                  gpu_worker_receipt=launched)
    S.J.dump(S.OUT / "queue_controller_status.json", status)


if __name__ == "__main__":
    main()
