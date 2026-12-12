"""Submit the frozen two-network early-path matrix once through normal zeus."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_weak_restoration.submit import dump, sha

OUT = ROOT / "notebooks/results/mini_temperature200_early_path"


def main() -> None:
    protocol_path = OUT / "protocol.json"
    selection_path = OUT / "selection.json"
    declaration_path = OUT / "correlation_declaration.json"
    frozen_path = OUT / "frozen_designs.json"
    manifest_path = OUT / "source_manifest.json"
    protocol = json.loads(protocol_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if (protocol["status"] != "declared_before_design_preparation_or_new_physics"
            or protocol["stage_frame"] != 0 or protocol["tangent_frame"] != 100
            or sorted(protocol["networks"]) != ["80", "84"]
            or protocol["physics"]["unique_conditions_total"] != 170
            or frozen["status"] != "frozen_before_lammps"
            or frozen["protocol_sha256"] != sha(protocol_path)
            or frozen["selection_sha256"] != sha(selection_path)
            or frozen["correlation_declaration_sha256"] != sha(declaration_path)
            or frozen["source_manifest_sha256"] != sha(manifest_path)
            or manifest["protocol_sha256"] != sha(protocol_path)
            or manifest["selection_sha256"] != sha(selection_path)
            or manifest["correlation_declaration_sha256"] != sha(declaration_path)):
        raise ValueError("Early-path protocol, source, selection or design freeze changed")
    expected_resources = {"cpus": 4, "memory_gb": 4, "place": "free:shared",
                          "queue": "mendels_q", "threads_per_lammps": 1,
                          "walltime": "00:30:00", "workers": 4}
    if protocol["resources"] != expected_resources:
        raise ValueError("Early-path PBS resources changed")
    snapshot = OUT / manifest["snapshot_root"]
    if snapshot.resolve() != (OUT / "code_snapshot").resolve():
        raise ValueError("Unexpected frozen source root")
    required = {"early_path.pbs", "run.py", "collect.py", "submit.py"}
    recorded = {row["path"] for row in manifest["files"]}
    if not required <= recorded:
        raise ValueError("Frozen launch sources are incomplete")
    for row in manifest["files"]:
        if sha(snapshot / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen source changed: {row['path']}")
    for name, entry in protocol["common_inputs"].items():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Declared common input changed: {name}")
    for network_id, network in protocol["networks"].items():
        if network["trajectory_id"] != int(network_id):
            raise ValueError("Network identity changed")
        for name, entry in network["inputs"].items():
            if sha(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"Declared network input changed: {network_id}/{name}")
    designs = frozen["designs"]
    if len(designs) != 170 or len({row["design_id"] for row in designs}) != 170:
        raise ValueError("Frozen condition count or identities changed")
    for network_id in (80, 84):
        group = [row for row in designs if row["trajectory_id"] == network_id]
        if len(group) != 85 or sum(row["arm"] == "baseline" for row in group) != 1:
            raise ValueError(f"Frozen network {network_id} does not have 85 conditions")
        original_sha = protocol["networks"][str(network_id)]["inputs"]["original_network"]["sha256"]
        for design in group:
            if design["network_sha256"] != original_sha:
                raise ValueError(f"Frozen network changed: {design['design_id']}")
            for kind in ("network", "script"):
                if sha(OUT / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                    raise ValueError(f"Frozen input changed: {design['design_id']}/{kind}")
    pbs = snapshot / "early_path.pbs"
    ledger_path = OUT / "job_ledger.json"
    if ledger_path.exists() or (OUT / "runs").exists() or (OUT / "run_batch.json").exists():
        raise FileExistsError("Early-path physical batch already submitted or run")
    ledger = dict(status="prepared", job_id=None, host="zeus", submission_attempts=[],
                  protocol_sha256=sha(protocol_path), selection_sha256=sha(selection_path),
                  correlation_declaration_sha256=sha(declaration_path),
                  frozen_designs_sha256=sha(frozen_path),
                  source_manifest_sha256=sha(manifest_path), pbs_sha256=sha(pbs),
                  runner_sha256=sha(snapshot / "run.py"),
                  collector_sha256=sha(snapshot / "collect.py"),
                  resources=protocol["resources"])
    dump(ledger_path, ledger)
    try:
        job = submit_qsub([str(pbs)], host="zeus")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append(dict(host="zeus", status="failed",
                                                  exit_code=error.returncode,
                                                  stderr=error.stderr))
        dump(ledger_path, ledger)
        raise
    ledger["submission_attempts"].append(dict(host="zeus", status="accepted", job_id=job))
    ledger.update(status="submitted", job_id=job)
    dump(ledger_path, ledger)
    print(job, flush=True)


if __name__ == "__main__":
    main()
