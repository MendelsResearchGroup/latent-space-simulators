"""Freeze and submit the separate paper transfer evaluation snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_matched_gnn60_v1"
CODE = OUT / "transfer_evaluation_code_v1"
SOURCES = ("evaluate_transfer.py", "evaluate_transfer.pbs", "submit_transfer.py", "transfer_protocol.json")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def freeze() -> None:
    if CODE.exists() or (OUT / "transfer_evaluation_ledger.json").exists():
        raise FileExistsError("Transfer evaluation already frozen")
    protocol = json.loads((HERE / "transfer_protocol.json").read_text())
    if protocol["status"] != "specified; not yet submitted" or protocol["final_test"]:
        raise ValueError("Transfer evaluation protocol is ineligible")
    h1 = OUT / "code_v1"
    if sha(h1 / "protocol.json") != protocol["training_protocol_sha256"]:
        raise ValueError("Frozen H1 fit protocol changed")
    h1_manifest_path = h1 / "manifest.json"
    h1_manifest = json.loads(h1_manifest_path.read_text())
    for relative, digest in h1_manifest["snapshot_files"].items():
        if sha(h1 / relative) != digest:
            raise ValueError(f"Frozen H1 fit source changed: {relative}")
    thermal = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/analysis/completed.json"
    if not json.loads(thermal.read_text())["status"] == "completed":
        raise ValueError("Frozen thermal3 evaluation incomplete")
    for study, family in (("paper_matched_gnn60_v1", "latent"),
                          ("paper_matched_gnn60_v1", "gnn"),
                          ("paper_latent_h8_v1", "latent")):
        for seed in (123, 456):
            folder = ROOT / "notebooks/results" / study / f"{family}_s{seed}"
            selected = json.loads((folder / "selected_frozen.json").read_text())
            if selected["status"] != "frozen_before_transfer" or selected["transfer_used_for_selection"] or \
                    sha(folder / "best_response.pt") != selected["selected_checkpoint_sha256"]:
                raise ValueError(f"Unfrozen or changed checkpoint: {folder}")
    CODE.mkdir()
    for name in SOURCES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {
        "snapshot_files": {name: sha(CODE / name) for name in SOURCES},
        "h1_fit_manifest_sha256": sha(h1_manifest_path),
        "thermal3_completed_receipt_sha256": sha(thermal),
        "external_files": {
            "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py":
                sha(ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py"),
        },
    })
    dump(OUT / "transfer_evaluation_ledger.json", {
        "status": "prepared", "prepared_at": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE / "manifest.json"), "job_id": None,
    })
    print("FROZEN", CODE)


def submit() -> None:
    ledger_path = OUT / "transfer_evaluation_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if ledger["status"] != "prepared":
        raise ValueError("Transfer evaluation already submitted")
    manifest_path = CODE / "manifest.json"
    if sha(manifest_path) != ledger["code_manifest_sha256"]:
        raise ValueError("Transfer evaluation manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for relative, digest in manifest["snapshot_files"].items():
        if sha(CODE / relative) != digest:
            raise ValueError(f"Transfer evaluation source changed: {relative}")
    for relative, digest in manifest["external_files"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Transfer evaluation dependency changed: {relative}")
    if (OUT / "transfer_comparison_v1").exists():
        raise FileExistsError("Transfer evaluation output already exists")
    job = submit_qsub(["-v", f"LSS_EVAL_CODE={CODE}", str(CODE / "evaluate_transfer.pbs")], host="zeus")
    ledger.update({"status": "submitted", "job_id": job,
                   "submitted_at": datetime.now(timezone.utc).isoformat()})
    dump(ledger_path, ledger)
    print(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "submit"))
    args = parser.parse_args()
    (freeze if args.mode == "freeze" else submit)()
