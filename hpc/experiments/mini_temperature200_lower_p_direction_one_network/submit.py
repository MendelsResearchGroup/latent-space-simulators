#!/usr/bin/env python3
"""Freeze this one-graph AE-only analysis and submit once through normal zeus."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network"
SNAP = OUT / "code_snapshot"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    manifest = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
    record = json.loads(manifest.read_text())["datasets"][protocol["source"]]["records"][protocol["target"]["id"]]
    trajectory = Path(record["trajectory_path"])
    network = trajectory.parent.parent / "runs" / f"network_{protocol['target']['id']:05d}" / "network.lmp"
    checkpoint = ROOT / protocol["model"]["checkpoint"]
    for path in (manifest, trajectory, network, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha(checkpoint) != protocol["model"]["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    if sha(trajectory) != record["trajectory_sha256"]:
        raise ValueError("Target trajectory hash differs from data manifest")
    ledger_path = OUT / "job_ledger.json"
    if SNAP.exists() or ledger_path.exists():
        if not (SNAP.is_dir() and ledger_path.is_file()):
            raise FileExistsError("Partial frozen submission exists")
        existing = json.loads(ledger_path.read_text())
        if existing["status"] != "prepared" or existing["job_id"] is not None:
            raise FileExistsError("Frozen submission already submitted")
    else:
        SNAP.mkdir()
        shutil.copytree(ROOT / "src/lss", SNAP / "src/lss", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        graph_utils = Path("/rg/mendels_prj/alexander.z/DL-course-project/.venv/lib/python3.10/site-packages/graph_utils")
        shutil.copytree(graph_utils, SNAP / "src/graph_utils", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(CODE / "run.py", SNAP / "run.py")
    hashes = {label: sha(path) for label, path in {
        "protocol": OUT / "protocol.json", "checkpoint": checkpoint,
        "initial_latents": checkpoint.parent / "initial_latents.csv",
        "recipe": checkpoint.parent / "recipe.json", "completed": checkpoint.parent / "completed.json",
        "data_manifest": manifest, "target_trajectory": trajectory, "network_lmp": network,
        "runner": SNAP / "run.py", "latent_direction": SNAP / "src/lss/engineering/latent_direction.py",
        "autoencoder": SNAP / "src/lss/dynamics/autoencoder.py",
        "simulation": SNAP / "src/lss/dynamics/simulation.py",
        "data": SNAP / "src/lss/data.py", "graph_utils_init": SNAP / "src/graph_utils/__init__.py",
        "graph_utils_box": SNAP / "src/graph_utils/box.py",
        "pbs": CODE / "run.pbs", "submitter": Path(__file__),
    }.items()}
    ledger = {"status": "prepared", "resources": "mendels_q free:shared 4 CPU 8 GB 30 min",
              "source": protocol["source"], "target_id": protocol["target"]["id"],
              "snapshot": str(SNAP), "input_and_code_sha256": hashes, "job_id": None}
    if ledger_path.exists():
        existing_hashes = json.loads(ledger_path.read_text())["input_and_code_sha256"]
        for key, value in hashes.items():
            if key != "submitter" and existing_hashes[key] != value:
                raise ValueError(f"Frozen hash changed: {key}")
        ledger["submission_attempts"] = json.loads(ledger_path.read_text()).get("submission_attempts", [])
        if not ledger["submission_attempts"]:
            ledger["submission_attempts"].append({"host": "zeus", "status": "failed", "exit_code": 255,
                                                   "reason": "SSH transport from zeus to zeus failed before qsub response"})
    else:
        ledger["submission_attempts"] = []
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    try:
        job = submit_qsub([str(CODE / "run.pbs")], host="local")
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"host": "local", "status": "failed",
                                              "exit_code": error.returncode,
                                              "stderr": error.stderr})
        ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
        raise
    ledger["status"] = "submitted"
    ledger["job_id"] = job
    ledger["submission_attempts"].append({"host": "local", "status": "accepted", "job_id": job})
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    print(job)


if __name__ == "__main__":
    main()
