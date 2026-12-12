"""Submit the frozen response-blind latent-norm physical follow-up once."""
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
OUT = PARENT / "latent_norm_followup"


def main() -> None:
    protocol_path, frozen_path = OUT/"protocol.json", OUT/"frozen_designs.json"
    protocol, frozen = json.loads(protocol_path.read_text()), json.loads(frozen_path.read_text())
    manifest_path = OUT/"source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Latent-norm inputs/protocol not frozen together")
    if frozen["source_manifest_sha256"] != sha(manifest_path) or \
       len(frozen["conditions"]) != len(protocol["arms"])*len(protocol["cohort_ids"]):
        raise ValueError("Latent-norm source/matrix changed")
    for entry in protocol["prior_studies"]:
        root = PARENT/entry["directory"]
        if sha(root/"frozen_designs.json") != entry["frozen_designs_sha256"] or \
           sha(root/"physical_results.csv") != entry["physical_results_sha256"]:
            raise ValueError(f"Prior physical study changed: {entry['directory']}")
    pbs = OUT/manifest["snapshot_root"]/"latent_norm.pbs"
    if not any(entry["path"] == "latent_norm.pbs" for entry in manifest["files"]):
        raise ValueError("Frozen latent-norm PBS script missing")
    for entry in manifest["files"]:
        if sha(OUT/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen latent-norm source changed: {entry['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen latent-norm {kind} changed: {design['design_id']}")
    ledger_path = OUT/"job_ledger.json"
    if ledger_path.exists() or (OUT/"runs").exists():
        raise FileExistsError("Latent-norm job already submitted or run")
    host = "local" if socket.gethostname().split(".")[0] == "zeus" else "zeus"
    ledger = dict(status="prepared", job_id=None, host=host, submission_attempts=[],
                  protocol_sha256=sha(protocol_path), frozen_designs_sha256=sha(frozen_path),
                  source_manifest_sha256=sha(manifest_path), pbs_sha256=sha(pbs),
                  runner_sha256=sha(OUT/"code_snapshot/run_latent_norm.py"),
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
