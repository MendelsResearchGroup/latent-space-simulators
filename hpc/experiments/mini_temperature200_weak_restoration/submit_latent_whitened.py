"""Submit only newly frozen whitened-latent targets through normal zeus."""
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
BROAD = PARENT / "latent_broad_followup"
OUT = PARENT / "latent_whitened_followup"


def main() -> None:
    protocol_path, frozen_path, manifest_path = (OUT / name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
                                  (protocol_path, frozen_path, manifest_path))
    if protocol["status"] != "declared_before_preparation_and_physical_verification" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != sha(protocol_path) or \
       frozen["selection_sha256"] != sha(OUT / "selection.json") or \
       frozen["source_manifest_sha256"] != sha(manifest_path) or \
       frozen["metric_sha256"] != sha(OUT / "metric.json") or \
       manifest["training_embeddings_sha256"] != sha(OUT / "training_embeddings.json"):
        raise ValueError("Whitened physical matrix is not frozen")
    for key, path in (("broad_protocol", BROAD / "protocol.json"),
                      ("broad_frozen_designs", BROAD / "frozen_designs.json"),
                      ("broad_source_manifest", BROAD / "source_manifest.json"),
                      ("broad_weak_edge_scores", BROAD / "weak_edge_scores.csv")):
        if sha(path) != protocol[f"{key}_sha256"] or \
           manifest[f"{key}_sha256"] != protocol[f"{key}_sha256"]:
            raise ValueError(f"Broad {key} changed")
    for entry in manifest["files"]:
        if sha(OUT / manifest["snapshot_root"] / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Whitened frozen source changed: {entry['path']}")
    for design in frozen["designs"]:
        for kind in ("network", "script"):
            if sha(OUT / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"New whitened {kind} changed: {design['design_id']}")
    if len(frozen["conditions"]) != 16 or \
       {row["design_id"] for row in frozen["conditions"]
        if row["origin"] == "followup"} != {row["design_id"] for row in frozen["designs"]}:
        raise ValueError("Whitened target matrix changed")
    pbs = OUT / manifest["snapshot_root"] / "latent_whitened.pbs"
    if not any(row["path"] == "latent_whitened.pbs" for row in manifest["files"]):
        raise ValueError("Whitened PBS script absent from source manifest")
    ledger_path = OUT / "job_ledger.json"
    if ledger_path.exists() or (OUT / "runs").exists():
        raise FileExistsError("Whitened physical job already submitted or run")
    host = "local" if socket.gethostname().split(".")[0] == "zeus" else "zeus"
    ledger = dict(status="prepared", job_id=None, host=host, submission_attempts=[],
        protocol_sha256=sha(protocol_path), frozen_designs_sha256=sha(frozen_path),
        source_manifest_sha256=sha(manifest_path), metric_sha256=sha(OUT / "metric.json"),
        training_embeddings_sha256=sha(OUT / "training_embeddings.json"),
        broad_frozen_designs_sha256=sha(BROAD / "frozen_designs.json"),
        broad_run_batch_sha256=sha(BROAD / "run_batch.json"),
        pbs_sha256=sha(pbs), runner_sha256=sha(OUT / "code_snapshot/run_latent_whitened.py"),
        collector_sha256=sha(OUT / "code_snapshot/collect_latent_whitened.py"),
        resources=protocol["resources"])
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host=host)
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append(dict(host=host, status="failed",
                                                   exit_code=error.returncode, stderr=error.stderr))
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append(dict(host=host, status="accepted", job_id=job))
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
