"""Submit the frozen full-two-coordinate AE20 physical follow-up once."""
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
OUT = PARENT / "ae20_full_latent_followup"


def main() -> None:
    protocol_path, frozen_path = OUT/"protocol.json", OUT/"frozen_designs.json"
    protocol = json.loads(protocol_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    manifest_path = OUT/"source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Follow-up inputs/protocol not frozen together")
    if frozen["source_manifest_sha256"] != sha(manifest_path) or \
       frozen["parent_frozen_designs_sha256"] != sha(PARENT/"frozen_designs.json") or \
       len(frozen["conditions"]) != len(protocol["arms"])*len(protocol["cohort_ids"]):
        raise ValueError("Follow-up source/parent/matrix changed")
    pbs = OUT/manifest["snapshot_root"]/"full_latent.pbs"
    if not any(entry["path"] == "full_latent.pbs" for entry in manifest["files"]):
        raise ValueError("Frozen follow-up PBS script missing")
    for entry in manifest["files"]:
        if sha(OUT/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen follow-up code changed: {entry['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen follow-up {kind} changed: {design['design_id']}")
    ledger_path = OUT/"job_ledger.json"
    if ledger_path.exists() or (OUT/"runs").exists():
        raise FileExistsError("Follow-up job already submitted or run")
    host = "local" if socket.gethostname().split(".")[0] == "zeus" else "zeus"
    ledger = dict(status="prepared", job_id=None, host=host, submission_attempts=[],
                  protocol_sha256=sha(protocol_path), frozen_designs_sha256=sha(frozen_path),
                  source_manifest_sha256=sha(manifest_path), pbs_sha256=sha(pbs),
                  runner_sha256=sha(OUT/"code_snapshot/run_full_latent.py"),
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
