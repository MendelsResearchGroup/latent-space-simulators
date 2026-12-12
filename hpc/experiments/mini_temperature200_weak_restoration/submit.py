"""Submit the already-frozen physical matrix once through normal zeus."""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    protocol_path, frozen_path = OUT/"protocol.json", OUT/"frozen_designs.json"
    protocol, frozen = json.loads(protocol_path.read_text()), json.loads(frozen_path.read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Physical designs are not frozen")
    expected = len(protocol["cohort"]["ids"]) * (
        1 + len(protocol["intervention"]["rankings"]) + protocol["controls"]["count_per_network"])
    if len(frozen["conditions"]) != expected:
        raise ValueError("Frozen condition count changed")
    if frozen["source_manifest_sha256"] != sha(OUT/"source_manifest.json"):
        raise ValueError("Frozen source manifest changed")
    manifest = json.loads((OUT/"source_manifest.json").read_text())
    for entry in manifest["files"]:
        if sha(OUT/manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen source file changed: {entry['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError("Frozen physical input changed")
    pbs = OUT/manifest["snapshot_root"]/"physical.pbs"
    if not any(entry["path"] == "physical.pbs" for entry in manifest["files"]):
        raise ValueError("Frozen PBS script missing from source manifest")
    ledger_path = OUT/"job_ledger.json"
    if ledger_path.exists() or (OUT/"runs").exists():
        raise FileExistsError("Physical job already submitted or run")
    host = "local" if socket.gethostname().split(".")[0] == "zeus" else "zeus"
    ledger = dict(status="prepared", job_id=None, host=host, submission_attempts=[],
                  frozen_designs_sha256=sha(frozen_path),
                           protocol_sha256=sha(protocol_path), source_manifest_sha256=sha(OUT/"source_manifest.json"),
                           pbs_sha256=sha(pbs),
                           runner_sha256=sha(OUT/"code_snapshot/run_physical.py"),
                           collector_sha256=sha(OUT/"code_snapshot/collect.py"),
                           resources=dict(queue="mendels_q", place="free:shared", cpus=8,
                                          memory_gb=16, walltime="01:00:00"))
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
