"""Submit the independently audited frozen AE20 matrix via shared PBS helper."""
from __future__ import annotations

import json
import subprocess
import sys
import time

from common import OUT, ROOT, protocol, read, require, sha, write

sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub


def main() -> None:
    declaration = protocol()
    require(declaration["resources"] == {
        "queue": "mendels_q", "place": "free:shared", "cpus": 4,
        "memory_gb": 4, "walltime": "00:30:00", "max_workers": 4,
        "threads_per_lammps": 1}, "Declared PBS resources changed")
    frozen = read(OUT / "frozen_designs.json")
    manifest = read(OUT / "source_manifest.json")
    require(frozen["status"] == "frozen_before_intervention_physics" and
            frozen["logical_intervention_count"] == 144 and
            frozen["reused_baseline_count"] == 6 and
            frozen["protocol_sha256"] == sha(OUT / "protocol.json") and
            frozen["calibration_sha256"] == sha(OUT / "calibration.json") and
            frozen["selection_sha256"] == sha(OUT / "selection.json") and
            frozen["source_manifest_sha256"] == sha(OUT / "source_manifest.json") and
            manifest["protocol_sha256"] == sha(OUT / "protocol.json") and
            manifest["calibration_sha256"] == sha(OUT / "calibration.json") and
            manifest["selection_sha256"] == sha(OUT / "selection.json"),
            "AE20 frozen inputs changed")
    for item in manifest["files"]:
        require(sha(OUT / manifest["snapshot_root"] / item["path"]) == item["sha256"],
                f"AE20 frozen source changed: {item['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            require(sha(OUT / design[f"{kind}_path"]) == design[f"{kind}_sha256"],
                    f"AE20 final input changed: {design['design_id']}/{kind}")
    require(not (OUT / "runs").exists() and
            not (OUT / "run_batch.json").exists(),
            "AE20 physical verification already started")
    pbs = OUT / "code_snapshot/verify.pbs"
    ledger_path = OUT / "job_ledger.json"
    fresh = {"status": "prepared", "job_id": None, "host": "zeus",
              "submission_attempts": [], "protocol_sha256": sha(OUT / "protocol.json"),
              "calibration_sha256": sha(OUT / "calibration.json"),
              "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
              "source_manifest_sha256": sha(OUT / "source_manifest.json"),
              "pbs_sha256": sha(pbs),
              "runner_sha256": sha(OUT / "code_snapshot/run.py"),
              "collector_sha256": sha(OUT / "code_snapshot/collect.py"),
              "resources": declaration["resources"]}
    if ledger_path.exists():
        ledger = read(ledger_path)
        require(ledger["status"] == "failed_before_physics" and
                ledger["host"] == "zeus" and
                ledger["protocol_sha256"] == fresh["protocol_sha256"] and
                ledger["calibration_sha256"] == fresh["calibration_sha256"] and
                ledger["failed_job_exit_status"] == 1 and
                ledger["failed_job_id"] == "4737362.zeus-master" and
                len(ledger["submission_attempts"]) == 1 and
                ledger["submission_attempts"][0]["job_id"] == ledger["failed_job_id"],
                "Existing AE20 submission is not the documented prephysics failure")
        ledger.update({key: value for key, value in fresh.items()
                       if key not in ("status", "job_id", "submission_attempts")})
        ledger["status"] = "prepared_retry_after_prephysics_failure"
        ledger["job_id"] = None
    else:
        ledger = fresh
    write(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"status": "failed", "host": "zeus",
                                              "exit_code": error.returncode,
                                              "stderr": error.stderr,
                                              "attempted_at_unix": time.time()})
        write(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append({"status": "accepted", "host": "zeus",
                                          "job_id": job, "submitted_at_unix": time.time()})
    ledger.update(status="submitted", job_id=job)
    write(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
