"""Submit the frozen autonomous-position gradient targets once."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_weak_restoration.submit import dump, sha

PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
OUT = PARENT / "autonomous_followup"


def main() -> None:
    protocol_path, frozen_path = OUT/"protocol.json", OUT/"frozen_designs.json"
    protocol, frozen = json.loads(protocol_path.read_text()), json.loads(frozen_path.read_text())
    manifest_path = OUT/"source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Autonomous inputs/protocol not frozen together")
    if frozen["source_manifest_sha256"] != sha(manifest_path) or \
       frozen["parent_frozen_designs_sha256"] != sha(PARENT/"frozen_designs.json") or \
       sha(PARENT/"summary.json") != protocol["parent_results_sha256_at_declaration"] or \
       len(frozen["conditions"]) != len(protocol["arms"])*len(protocol["cohort_ids"]):
        raise ValueError("Autonomous source/parent/matrix changed")
    pbs = OUT/manifest["snapshot_root"]/"autonomous.pbs"
    if not any(entry["path"] == "autonomous.pbs" for entry in manifest["files"]):
        raise ValueError("Frozen autonomous PBS script missing")
    for entry in manifest["files"]:
        if sha(OUT/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen autonomous code changed: {entry['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen autonomous {kind} changed: {design['design_id']}")
    ledger_path = OUT/"job_ledger.json"
    if ledger_path.exists() or (OUT/"runs").exists():
        raise FileExistsError("Autonomous job already submitted or run")
    host = "local" if socket.gethostname().split(".")[0] == "zeus" else "zeus"
    ledger = dict(status="prepared", job_id=None, host=host, submission_attempts=[],
                  protocol_sha256=sha(protocol_path), frozen_designs_sha256=sha(frozen_path),
                  source_manifest_sha256=sha(manifest_path), pbs_sha256=sha(pbs),
                  runner_sha256=sha(OUT/"code_snapshot/run_autonomous.py"),
                  resources=dict(queue="mendels_q", place="free:shared", cpus=4,
                                 memory_gb=8, walltime="00:30:00"))
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host=host)
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append(dict(host=host, status="failed",
                                                   exit_code=error.returncode,
                                                   stderr=error.stderr))
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append(dict(host=host, status="accepted", job_id=job))
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
