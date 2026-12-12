"""Freeze the CPU timing recipe, then submit one shared-queue benchmark."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_inference_speed_v1"
CODE = OUT / "code_v1"
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def freeze():
    if CODE.exists() or (OUT / "freeze_receipt.json").exists():
        raise FileExistsError("Timing recipe already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in ("benchmark.py", "benchmark.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    files = [CODE / name for name in ("benchmark.py", "benchmark.pbs", "submit.py")]
    files.extend(ROOT / path for path in (
        "hpc/experiments/paper_matched_gnn60_v1/evaluate_transfer.py",
        "hpc/experiments/paper_matched_gnn60_v1/transfer_protocol.json",
        "hpc/experiments/paper_fresh_structure30_v1/evaluate.py",
        "notebooks/results/paper_matched_gnn60_v1/transfer_evaluation_code_v1/manifest.json",
        "notebooks/results/paper_fresh_structure30_v1/cohort_manifest.json",
        "notebooks/results/paper_fresh_structure30_v1/global_freeze.json",
        "notebooks/results/paper_fresh_structure30_v1/evaluation/completed.json",
        "notebooks/results/mixed200_max2k_thermal3_v1/analysis/completed.json",
        "src/lss/dynamics/gnn_tuning.py",
        "src/lss/dynamics/paper_matched_gnn.py",
        "src/lss/dynamics/latent_influence_gnn.py",
    ))
    models = {
        "gnn_h16_clean_s123": ROOT / "notebooks/results/paper_gnn_stability_v1/h16_clean_w64_d4_lr3e4_s123",
        "gnn_h8_noise_f01_s123": ROOT / "notebooks/results/paper_gnn_stability_v1/h8_noise_f01_w64_d4_lr3e4_s123",
        "latent_h8_s123": ROOT / "notebooks/results/paper_latent_h8_v1/latent_s123",
    }
    model_receipts = {}
    for method, folder in models.items():
        selected, checkpoint, completed = (folder / "selected_frozen.json", folder / "best_response.pt",
                                           folder / "fit_completed.json")
        selection = json.loads(selected.read_text())
        if selection["status"] != "frozen_before_transfer" or selection["transfer_used_for_selection"] or \
                selection["selected_checkpoint_sha256"] != sha(checkpoint):
            raise ValueError(f"Unfrozen or changed model: {method}")
        model_receipts[method] = {"selected_receipt_sha256": sha(selected),
                                  "checkpoint_sha256": sha(checkpoint), "selected_epoch": selection["selected_epoch"]}
        files.extend((selected, checkpoint, completed))
    receipt = {"status": "frozen_before_benchmark", "frozen_at": datetime.now(timezone.utc).isoformat(),
               "frozen_files": {str(path): sha(path) for path in files}, "models": model_receipts,
               "cohort_ids": list(range(200, 210)), "warmup_ids": [210],
               "source_order": ["node_mixed", "stiffness_mixed"], "thermal_seed_base": 904297,
               "timed_repeats": 5, "threads": 8,
               "timing_boundary": "Resident trajectories through full201 physical positions, includes static graph/context and fresh 3-frame encoding, all198-step propagation and future decoding; excludes loading and scoring"}
    dump(OUT / "freeze_receipt.json", receipt)
    dump(OUT / "job_ledger.json", {"status": "frozen", "freeze_receipt_sha256": sha(OUT / "freeze_receipt.json")})
    print("frozen", sha(OUT / "freeze_receipt.json"))

def submit():
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if ledger["status"] != "frozen" or ledger["freeze_receipt_sha256"] != sha(OUT / "freeze_receipt.json"):
        raise ValueError("Timing submission ledger changed")
    receipt = json.loads((OUT / "freeze_receipt.json").read_text())
    for path, digest in receipt["frozen_files"].items():
        if sha(path) != digest:
            raise ValueError(f"Frozen timing dependency changed: {path}")
    job = submit_qsub(["-v", f"LSS_SPEED_CODE={CODE}", str(CODE / "benchmark.pbs")], host="zeus")
    ledger.update({"status": "submitted", "job_id": job,
                   "submitted_at": datetime.now(timezone.utc).isoformat()})
    dump(ledger_path, ledger)
    print(job)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "submit"))
    mode = parser.parse_args().mode
    (freeze if mode == "freeze" else submit)()
