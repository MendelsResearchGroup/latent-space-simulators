"""Submit the frozen unchanged-original ID81/82 acquisition once."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_early_direction_cohort.freeze_reference import sha, dump

OUT = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort/reference_acquisition"


def main() -> None:
    protocol_path = OUT / "protocol.json"
    manifest_path = OUT / "source_manifest.json"
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if protocol["status"] != "frozen_before_reference_acquisition" or \
       protocol["network_ids"] != [81, 82] or \
       manifest["protocol_sha256"] != sha(protocol_path) or \
       manifest["snapshot_root"] != "code_snapshot":
        raise ValueError("Original-only acquisition freeze changed")
    if protocol["resources"] != {"queue": "mendels_q", "cpus": 2, "memory_gb": 4,
                                  "place": "free:shared", "walltime": "00:15:00",
                                  "workers": 2, "threads_per_lammps": 1}:
        raise ValueError("Original-only resource request changed")
    snapshot = OUT / manifest["snapshot_root"]
    for row in manifest["files"]:
        if sha(snapshot / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen acquisition source changed: {row['path']}")
    for index in (81, 82):
        network = protocol["networks"][str(index)]
        if network["trajectory_id"] != index or network["thermal_seed"] != 904298 + index:
            raise ValueError(f"Original identity changed: {index}")
        for name in ("original_network", "original_script", "cached_trajectory",
                     "frozen_network", "frozen_script"):
            entry = network[name]
            if sha(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"Original acquisition input changed: {index}/{name}")
    ledger_path = OUT / "job_ledger.json"
    if ledger_path.exists() or (OUT / "networks").exists() or (OUT / "run_batch.json").exists():
        raise FileExistsError("Original reference acquisition already submitted or run")
    pbs = snapshot / "reference.pbs"
    ledger = {"status": "prepared", "job_id": None, "host": "zeus",
              "submission_attempts": [], "protocol_sha256": sha(protocol_path),
              "source_manifest_sha256": sha(manifest_path),
              "runner_sha256": sha(snapshot / "run_reference.py"),
              "pbs_sha256": sha(pbs), "resources": protocol["resources"]}
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"host": "zeus", "status": "failed",
                                              "exit_code": error.returncode,
                                              "stderr": error.stderr})
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append({"host": "zeus", "status": "accepted",
                                          "job_id": job})
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
