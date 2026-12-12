"""Freeze two completed GNNs and submit independent serial-cohort evaluations."""
from __future__ import annotations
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
OUT = ROOT / "notebooks/results/paper_gnn_interim_transfer_v1"
CODE = OUT / "code_v1"
CONFIGS = ("h16_clean_w64_d4_lr3e4", "h8_noise_f01_w64_d4_lr3e4")

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def main():
    if CODE.exists() or (OUT / "freeze_receipt.json").exists():
        raise FileExistsError("Interim evaluation already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in ("evaluate.py", "evaluate.pbs", "submit.py"):
        shutil.copy2(HERE / name, CODE / name)
    frozen = {}
    configs = {}
    paths = [CODE / name for name in ("evaluate.py", "evaluate.pbs", "submit.py")]
    paths += [ROOT / "src/lss/dynamics/gnn_tuning.py",
              ROOT / "src/lss/dynamics/paper_matched_gnn.py",
              ROOT / "src/lss/dynamics/latent_influence_gnn.py",
              ROOT / "hpc/experiments/paper_matched_gnn60_v1/evaluate_transfer.py",
              ROOT / "hpc/experiments/paper_fresh_structure30_v1/evaluate.py",
              ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_evaluation_code_v1/manifest.json",
              ROOT / "notebooks/results/paper_fresh_structure30_v1/code_v1/manifest.json",
              ROOT / "notebooks/results/paper_fresh_structure30_v1/cohort_manifest.json",
              ROOT / "notebooks/results/paper_fresh_structure30_v1/global_freeze.json",
              ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_comparison_v1/per_network.csv",
              ROOT / "notebooks/results/paper_fresh_structure30_v1/evaluation/per_network.csv",
              ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/analysis/completed.json",
              ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py"]
    protocol = ROOT / "notebooks/results/paper_gnn_stability_v1/source_snapshot/hpc/experiments/paper_gnn_stability_v1/protocol.json"
    paths.append(protocol)
    for config in CONFIGS:
        folder = ROOT / "notebooks/results/paper_gnn_stability_v1" / f"{config}_s123"
        selected = folder / "selected_frozen.json"
        completed = folder / "fit_completed.json"
        checkpoint = folder / "best_response.pt"
        selection = json.loads(selected.read_text())
        completion = json.loads(completed.read_text())
        if selection["status"] != "frozen_before_transfer" or selection["transfer_used_for_selection"] or selection["config_id"] != config or selection["seed"] != 123:
            raise ValueError(f"Checkpoint not frozen: {config}")
        if selection["protocol_sha256"] != sha(protocol) or selection["selected_checkpoint_sha256"] != sha(checkpoint) or completion["best_response_sha256"] != sha(checkpoint) or completion["status"] != "completed":
            raise ValueError(f"Checkpoint provenance mismatch: {config}")
        configs[config] = {"checkpoint": str(checkpoint), "selected_checkpoint_sha256": sha(checkpoint),
                           "selected_epoch": selection["selected_epoch"], "fit_job_id": completion["job_id"],
                           "selection_validation_h200_mean_r2": selection["selection_validation_h200_mean_r2"]}
        paths.extend((selected, completed, checkpoint))
    frozen = {str(path): sha(path) for path in paths}
    dump(OUT / "freeze_receipt.json", {"status": "frozen_before_transfer", "frozen_at": datetime.now(timezone.utc).isoformat(),
         "configs": configs, "frozen_files": frozen, "model_seed": 123,
         "cohorts": {"existing40_development_reused": "IDs 60..99 per source; prior validation/development identities",
                     "fresh30_structure_heldout_reused": "IDs 200..229 per source; held-out structures with previously inspected results"},
         "thermal_seed_bases": [904297, 104729, 224737], "horizons": [100, 150, 200],
         "estimator": "three physical strain curves averaged before original time-OLS p-ratio; all three complete required",
         "training_or_checkpoint_selection": False,
         "selection_boundary": "These scores excluded from ongoing validation-only union screen and top-two repeats"})
    ledger = {"status": "frozen", "freeze_receipt_sha256": sha(OUT / "freeze_receipt.json"), "jobs": {}}
    dump(OUT / "job_ledger.json", ledger)
    for config in CONFIGS:
        job = submit_qsub(["-v", f"LSS_EVAL_CODE={CODE},LSS_GNN_CONFIG={config}", str(CODE / "evaluate.pbs")], host="zeus")
        ledger["jobs"][config] = {"job_id": job, "submitted_at": datetime.now(timezone.utc).isoformat(), "status": "submitted"}
        dump(OUT / "job_ledger.json", ledger)
        print(config, job, flush=True)
    ledger["status"] = "submitted"
    dump(OUT / "job_ledger.json", ledger)

if __name__ == "__main__":
    main()
