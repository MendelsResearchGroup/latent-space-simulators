"""Freeze code/models, then submit fresh physics and dependent evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
ACTIVE = ROOT / "hpc/experiments/paper_fresh_structure30_v1"
OUT = ROOT / "notebooks/results/paper_fresh_structure30_v1"
SNAPSHOT = OUT / "code_v1"
COHORT = OUT / "cohort_manifest.json"
FREEZE = OUT / "global_freeze.json"
LEDGER = OUT / "job_ledger.json"
TRANSFER = ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_evaluation_code_v1"
OLD_PROTOCOL = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/code_v1/protocol.json"
SNAPSHOT_NAMES = ("protocol.json", "prepare.py", "simulate.py", "simulate.pbs",
                  "submit.py", "evaluate.py", "evaluate.pbs")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)

def checked(path: Path, digest: str) -> None:
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Frozen input missing or changed: {path}")

def model_files() -> tuple[dict[str, str], dict[str, dict]]:
    """Bind exactly the selected AE/H16/H1/H8/GNN checkpoints and receipts."""
    old = json.loads(OLD_PROTOCOL.read_text())
    files = {str(OLD_PROTOCOL): sha256(OLD_PROTOCOL)}
    models: dict[str, dict] = {}
    for mode, key in (("ae", "ae_checkpoint"), ("h16_s123", "attention_123"),
                      ("h16_s456", "attention_456")):
        item = old["frozen_inputs"][key]
        path = ROOT / item["path"]
        checked(path, item["sha256"])
        files[str(path)] = item["sha256"]
        if mode == "ae":
            receipt_path = path.parent / "ae_fit_completed.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] != "completed" or receipt["terminal_checkpoint_sha256"] != item["sha256"]:
                raise ValueError("Terminal AE fit receipt changed")
        else:
            receipt_path = path.parent / "selected_frozen.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] != "frozen_before_final_test" or receipt["test_response_used"] or \
                    receipt["selected_checkpoint_sha256"] != item["sha256"] or \
                    int(receipt["seed"]) != int(mode[-3:]):
                raise ValueError(f"Historical H16 {mode} selection receipt changed")
        files[str(receipt_path)] = sha256(receipt_path)
        models[mode] = {"path": str(path), "sha256": item["sha256"],
                        "selection_receipt": str(receipt_path), "receipt_sha256": files[str(receipt_path)]}
    for study, mode_prefix, folder_prefix in (("paper_matched_gnn60_v1", "h1", "latent"),
                                               ("paper_latent_h8_v1", "h8", "latent"),
                                               ("paper_matched_gnn60_v1", "gnn", "gnn")):
        code_manifest = ROOT / "notebooks/results" / study / "code_v1/manifest.json"
        files[str(code_manifest)] = sha256(code_manifest)
        for seed in (123, 456):
            folder = ROOT / "notebooks/results" / study / f"{folder_prefix}_s{seed}"
            receipt_path = folder / "selected_frozen.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] != "frozen_before_transfer" or int(receipt["seed"]) != seed or \
                    receipt["transfer_used_for_selection"] or receipt["code_manifest_sha256"] != files[str(code_manifest)]:
                raise ValueError(f"Selected {mode_prefix} seed{seed} receipt changed")
            checkpoint = folder / "best_response.pt"
            checked(checkpoint, receipt["selected_checkpoint_sha256"])
            mode = f"{mode_prefix}_s{seed}"
            files[str(checkpoint)] = receipt["selected_checkpoint_sha256"]
            files[str(receipt_path)] = sha256(receipt_path)
            models[mode] = {"path": str(checkpoint), "sha256": receipt["selected_checkpoint_sha256"],
                            "selection_receipt": str(receipt_path), "receipt_sha256": files[str(receipt_path)],
                            "selected_epoch": int(receipt["selected_epoch"])}
    if set(models) != {"ae", "h16_s123", "h16_s456", "h1_s123", "h1_s456",
                       "h8_s123", "h8_s456", "gnn_s123", "gnn_s456"}:
        raise ValueError("Frozen model inventory incomplete")
    return files, models

def freeze() -> dict:
    if CODE != ACTIVE:
        raise ValueError("Freeze must copy from the active reviewed source")
    if SNAPSHOT.exists() or FREEZE.exists() or LEDGER.exists():
        raise FileExistsError("A frozen snapshot, global freeze or submission ledger already exists")
    cohort = json.loads(COHORT.read_text())
    if cohort["status"] != "prepared_before_physics" or cohort["study"] != "paper_fresh_structure30_v1":
        raise ValueError("Fresh cohort is not prepared")
    for name, digest in cohort["code_sha256"].items():
        checked(ACTIVE / name, digest)
    for source in cohort["source_order"]:
        rows = cohort["records"][source]
        if len(rows) != 30 or [row["source_index"] for row in rows] != list(range(200, 230)):
            raise ValueError(f"Incomplete {source} cohort")
        for row in rows:
            checked(Path(row["initial_graph"]), row["initial_graph_sha256"])
    transfer_manifest_path = TRANSFER / "manifest.json"
    transfer_manifest = json.loads(transfer_manifest_path.read_text())
    external_files = {str(transfer_manifest_path): sha256(transfer_manifest_path)}
    for name, digest in transfer_manifest["snapshot_files"].items():
        path = TRANSFER / name
        checked(path, digest)
        external_files[str(path)] = digest
    for name, digest in transfer_manifest["external_files"].items():
        path = ROOT / name
        checked(path, digest)
        external_files[str(path)] = digest
    models_files, models = model_files()
    external_files.update(models_files)
    SNAPSHOT.mkdir(parents=True)
    for name in SNAPSHOT_NAMES:
        shutil.copy2(ACTIVE / name, SNAPSHOT / name)
    snapshot_files = {name: sha256(SNAPSHOT / name) for name in SNAPSHOT_NAMES}
    manifest = {"study": "paper_fresh_structure30_v1", "snapshot_files": snapshot_files,
                "protocol_sha256": snapshot_files["protocol.json"],
                "cohort_manifest_sha256": sha256(COHORT),
                "transfer_manifest_sha256": sha256(transfer_manifest_path),
                "model_checkpoints": models, "external_files": external_files}
    manifest_path = SNAPSHOT / "manifest.json"
    atomic_json(manifest_path, manifest)
    global_freeze = {
        "study": "paper_fresh_structure30_v1", "status": "frozen_before_physics",
        "cohort_manifest_sha256": sha256(COHORT),
        "evaluation_manifest_path": str(manifest_path),
        "evaluation_manifest_sha256": sha256(manifest_path),
        "transfer_manifest_path": str(transfer_manifest_path),
        "transfer_manifest_sha256": sha256(transfer_manifest_path),
        "frozen_files": {**external_files, str(manifest_path): sha256(manifest_path),
                         **{str(SNAPSHOT / name): digest for name, digest in snapshot_files.items()}},
        "model_checkpoints": models,
        "frozen_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(FREEZE, global_freeze)
    return global_freeze

def frozen_state() -> dict:
    if CODE != SNAPSHOT:
        raise ValueError("Submit frozen jobs from code_v1/submit.py")
    protocol = json.loads((CODE / "protocol.json").read_text())
    cohort = json.loads(COHORT.read_text())
    global_freeze = json.loads(FREEZE.read_text())
    manifest_path = CODE / "manifest.json"
    if global_freeze["status"] != "frozen_before_physics" or \
            global_freeze["cohort_manifest_sha256"] != sha256(COHORT) or \
            global_freeze["evaluation_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Global freeze identity changed")
    for path, digest in global_freeze["frozen_files"].items():
        checked(Path(path), digest)
    if cohort["code_sha256"] != {name: sha256(CODE / name) for name in cohort["code_sha256"]}:
        raise ValueError("Prepared code changed in snapshot")
    return protocol

def submit_simulate() -> dict:
    protocol = frozen_state()
    if LEDGER.exists():
        raise FileExistsError(f"Submission already attempted: {LEDGER}")
    if (OUT / "physics").exists() and any((OUT / "physics").iterdir()):
        raise ValueError("Physics output exists before submission; reconcile first")
    args = ["-J", f"0-{protocol['generation']['array_tasks']-1}%{protocol['resources']['array_concurrency']}",
            "-v", f"LSS_FRESH_CODE={CODE}", str(CODE / "simulate.pbs")]
    ledger = {"study": protocol["study"], "status": "simulation_submission_attempt_in_progress",
              "cohort_manifest_sha256": sha256(COHORT), "global_freeze_sha256": sha256(FREEZE),
              "simulated_conditions": protocol["generation"]["conditions"],
              "simulation_attempt": {"pbs_arguments": args, "attempted_utc": datetime.now(timezone.utc).isoformat()},
              "evaluation_attempt": None, "jobs": {}}
    atomic_json(LEDGER, ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["status"] = "simulation_attempt_requires_scheduler_reconciliation"
        ledger["simulation_attempt"]["error"] = repr(error)
        atomic_json(LEDGER, ledger)
        raise
    ledger["jobs"]["simulation_array"] = job_id
    ledger["status"] = "simulation_submitted"
    atomic_json(LEDGER, ledger)
    return ledger

def submit_evaluate() -> dict:
    frozen_state()
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "simulation_submitted" or set(ledger["jobs"]) != {"simulation_array"} or \
            ledger["evaluation_attempt"] is not None:
        raise ValueError("Simulation submission must be reconciled before evaluation submission")
    parent = ledger["jobs"]["simulation_array"]
    args = ["-W", f"depend=afterany:{parent}", "-v", f"LSS_FRESH_CODE={CODE}",
            str(CODE / "evaluate.pbs")]
    ledger["evaluation_attempt"] = {"pbs_arguments": args, "depends_afterany": parent,
                                    "attempted_utc": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "evaluation_submission_attempt_in_progress"
    atomic_json(LEDGER, ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["status"] = "evaluation_attempt_requires_scheduler_reconciliation"
        ledger["evaluation_attempt"]["error"] = repr(error)
        atomic_json(LEDGER, ledger)
        raise
    ledger["jobs"]["evaluation"] = job_id
    ledger["status"] = "evaluation_held_after_simulation"
    atomic_json(LEDGER, ledger)
    return ledger

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "simulate", "evaluate"))
    action = parser.parse_args().action
    result = {"freeze": freeze, "simulate": submit_simulate, "evaluate": submit_evaluate}[action]()
    print(json.dumps(result, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
