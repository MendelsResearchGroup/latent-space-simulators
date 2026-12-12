"""Submit the frozen ID89/118 original-only acquisition once."""
from __future__ import annotations

import json
import subprocess
import sys

from common import ACQUISITION, OUT, ROOT, declared_protocol, dump, sha

sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub


def main() -> None:
    parent = declared_protocol()
    path = ACQUISITION / "protocol.json"
    manifest_path = ACQUISITION / "source_manifest.json"
    protocol = json.loads(path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if protocol["status"] != "frozen_before_original_reference_acquisition" or \
       protocol["parent_protocol_sha256"] != sha(OUT / "protocol.json") or \
       protocol["network_ids"] != [89, 118] or \
       protocol["resources"] != parent["resources"]["reference"] or \
       manifest["protocol_sha256"] != sha(path):
        raise ValueError("Original acquisition freeze changed")
    for row in manifest["files"]:
        if sha(ACQUISITION / manifest["snapshot_root"] / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen acquisition source changed: {row['path']}")
    for network in protocol["networks"].values():
        for name in ("original_network", "original_script", "cached_trajectory",
                     "frozen_network", "frozen_script"):
            entry = network[name]
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Original acquisition input changed: {name}")
    ledger_path = ACQUISITION / "job_ledger.json"
    if ledger_path.exists() or (ACQUISITION / "networks").exists() or \
       (ACQUISITION / "run_batch.json").exists():
        raise FileExistsError("Original reference acquisition already submitted")
    pbs = ACQUISITION / manifest["snapshot_root"] / "reference.pbs"
    ledger = {"status": "prepared", "job_id": None, "host": "zeus",
              "submission_attempts": [], "parent_protocol_sha256": sha(OUT / "protocol.json"),
              "protocol_sha256": sha(path), "source_manifest_sha256": sha(manifest_path),
              "pbs_sha256": sha(pbs),
              "runner_sha256": sha(ACQUISITION / manifest["snapshot_root"] / "run_reference.py"),
              "resources": protocol["resources"]}
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"status": "failed", "host": "zeus",
                                              "exit_code": error.returncode,
                                              "stderr": error.stderr})
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append({"status": "accepted", "host": "zeus",
                                          "job_id": job})
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
