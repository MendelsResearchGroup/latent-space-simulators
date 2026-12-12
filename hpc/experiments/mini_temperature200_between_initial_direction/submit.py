"""Submit the audited frozen between-original verification once through normal zeus."""
from __future__ import annotations

import json
import subprocess
import sys
import time

from common import OUT, ROOT, declared_protocol, dump, sha

sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub


def main() -> None:
    protocol = declared_protocol()
    frozen_path = OUT / "frozen_designs.json"
    manifest_path = OUT / "source_manifest.json"
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    expected = {"cpus": 4, "memory_gb": 4, "place": "free:shared",
                "queue": "mendels_q", "threads_per_lammps": 1,
                "walltime": "00:30:00", "workers": 4}
    if protocol["resources"]["verification"] != expected or \
       frozen["status"] != "frozen_before_intervention_physics" or \
       frozen["logical_condition_count"] != 54 or len(frozen["designs"]) != 54 or \
       frozen["protocol_sha256"] != sha(OUT / "protocol.json") or \
       frozen["selection_sha256"] != sha(OUT / "selection.json") or \
       frozen["source_manifest_sha256"] != sha(manifest_path) or \
       manifest["protocol_sha256"] != sha(OUT / "protocol.json") or \
       manifest["selection_sha256"] != sha(OUT / "selection.json"):
        raise ValueError("Frozen verification declaration changed")
    for row in manifest["files"]:
        if sha(OUT / manifest["snapshot_root"] / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen source changed: {row['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen design changed: {design['design_id']}/{kind}")
    pbs = OUT / manifest["snapshot_root"] / "verify.pbs"
    ledger_path = OUT / "job_ledger.json"
    if ledger_path.exists() or (OUT / "runs").exists() or (OUT / "run_batch.json").exists():
        raise FileExistsError("Between-original verification already submitted or started")
    ledger = {"status": "prepared", "job_id": None, "host": "zeus",
              "submission_attempts": [], "protocol_sha256": sha(OUT / "protocol.json"),
              "frozen_designs_sha256": sha(frozen_path),
              "source_manifest_sha256": sha(manifest_path),
              "pbs_sha256": sha(pbs),
              "runner_sha256": sha(OUT / manifest["snapshot_root"] / "run.py"),
              "collector_sha256": sha(OUT / manifest["snapshot_root"] / "collect.py"),
              "resources": expected}
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"status": "failed", "host": "zeus",
                                              "exit_code": error.returncode,
                                              "stderr": error.stderr,
                                              "attempted_at_unix": time.time()})
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append({"status": "accepted", "host": "zeus",
                                          "job_id": job, "submitted_at_unix": time.time()})
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
