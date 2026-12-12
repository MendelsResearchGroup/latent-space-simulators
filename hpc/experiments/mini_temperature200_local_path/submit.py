"""Submit the frozen ID80 local-path matrix once through normal zeus."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_weak_restoration.submit import dump, sha

OUT = ROOT / "notebooks/results/mini_temperature200_local_path"


def main() -> None:
    protocol_path, frozen_path, manifest_path = (OUT/name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
        (protocol_path, frozen_path, manifest_path))
    if protocol["status"] != "declared_before_design_preparation_or_new_physics" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != sha(protocol_path) or \
       frozen["selection_sha256"] != sha(OUT/"selection.json") or \
       frozen["source_manifest_sha256"] != sha(manifest_path) or \
       len(frozen["designs"]) != protocol["physics"]["unique_conditions_total"]:
        raise ValueError("Local path protocol/source/design matrix changed")
    if manifest["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Local source manifest protocol changed")
    for row in manifest["files"]:
        if sha(OUT/manifest["snapshot_root"]/row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen local source changed: {row['path']}")
    for name, entry in protocol["inputs"].items():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Declared {name} changed")
    for design in frozen["designs"]:
        if design["network_sha256"] != protocol["inputs"]["original_network"]["sha256"]:
            raise ValueError(f"Frozen local prefix changed: {design['design_id']}")
        for kind in ("network", "script"):
            if sha(OUT/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen local {kind} changed: {design['design_id']}")
    pbs = OUT/manifest["snapshot_root"]/"local_path.pbs"
    for name in ("local_path.pbs", "run.py", "collect.py", "submit.py"):
        if not any(row["path"] == name for row in manifest["files"]):
            raise ValueError(f"Frozen local source missing {name}")
    ledger_path = OUT/"job_ledger.json"
    if ledger_path.exists() or (OUT/"runs").exists():
        raise FileExistsError("Local physical batch already submitted or run")
    ledger = dict(status="prepared", job_id=None, host="zeus", submission_attempts=[],
        protocol_sha256=sha(protocol_path), frozen_designs_sha256=sha(frozen_path),
        source_manifest_sha256=sha(manifest_path), pbs_sha256=sha(pbs),
        runner_sha256=sha(OUT/"code_snapshot/run.py"),
        collector_sha256=sha(OUT/"code_snapshot/collect.py"),
        resources=protocol["resources"])
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append(dict(host="zeus", status="failed",
            exit_code=error.returncode, stderr=error.stderr))
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append(dict(host="zeus", status="accepted", job_id=job))
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
