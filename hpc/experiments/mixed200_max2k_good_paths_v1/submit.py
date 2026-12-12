"""Freeze and submit one bounded, read-only frozen-transfer latent gallery."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_max2k_good_paths_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_good_paths_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("gallery.py", "gallery.pbs", "protocol.json", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def freeze() -> dict:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Good-path gallery already frozen or attempted")
    p = json.loads((HERE / "protocol.json").read_text())
    if p["model_seed"] != 123 or p["validation_ids"] != [60, 99] or \
            p["frames"] != [0, 200] or p["display_filter_max_absolute_p_error"] != .05 or \
            p["display_count_per_source"] != 3 or p["resources"] != {
                "queue": "mendels_q", "place": "free:shared", "cpus": 4,
                "memory_gb": 8, "walltime": "01:00:00"}:
        raise ValueError("Predeclared good-path gallery scope changed")
    source = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
    trace = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1/code_v1"
    references = {"attention_s123_per_network": source / "attention_s123/per_network.csv",
                  "ae_reconstruction_per_network": source / "ae_reconstruction/per_network.csv",
                  "frozen_transfer_code_manifest": source / "code_v1/manifest.json",
                  "frozen_trace_export_code_manifest": trace / "manifest.json",
                  "aggregation_recovery_receipt": source / "aggregation_recovery/recovery_receipt.json"}
    for name, path in references.items():
        if sha(path) != p["source_artifact_sha256"][name]:
            raise ValueError(f"Frozen gallery source changed: {name}")
    if sha(ROOT / p["editorial_style_source"]) != p["editorial_style_sha256"]:
        raise ValueError("Editorial source changed")
    for name in FILES:
        compile((HERE / name).read_text(), str(HERE / name), "exec") if name.endswith(".py") else None
    frame = pd.read_csv(references["attention_s123_per_network"])
    rows = frame.loc[frame.horizon.eq(200)].copy()
    expected = {(source_name, ident) for source_name in p["sources"]
                for ident in range(60, 100)}
    if len(rows) != 80 or set(zip(rows.source, rows.trajectory_id)) != expected or \
            len(set(zip(rows.source, rows.trajectory_id))) != 80:
        raise ValueError("Frozen h200 validation cohort changed")
    errors = (rows.pred_p_ratio - rows.true_p_ratio).abs()
    valid = rows.true_valid.astype(bool) & rows.pred_valid.astype(bool) & \
            rows.complete_201_finite_prediction.astype(bool)
    passing = rows.loc[valid & errors.le(.05)]
    actual = {source_name: sorted(passing.loc[passing.source.eq(source_name),
                                       "trajectory_id"].astype(int).tolist())
              for source_name in p["sources"]}
    if actual != p["expected_passing_ids"] or len(passing) != 23:
        raise ValueError(f"Response illustration filter changed: {actual}")
    if any((OUT / name).exists() for name in p["outputs"]):
        raise FileExistsError("Good-path numerical/figure outputs already exist")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    save(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    receipt = {"status": "passed", "checks": ["exact frozen source hashes",
               "80 unique validation h200 identities", "23 exact response-passing IDs",
               "Python source syntax", "fresh output lifecycle"],
               "passing_counts_by_source": {key: len(value) for key, value in actual.items()},
               "frozen_file_manifest_sha256": sha(CODE / "manifest.json"),
               "no_raw_trajectories_loaded": True, "no_training_or_test": True}
    save(OUT / "check_receipt.json", receipt)
    ledger = {"status": "frozen_before_submission", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "check_receipt_sha256": sha(OUT / "check_receipt.json"),
              "source_artifact_sha256": p["source_artifact_sha256"],
              "resources": p["resources"], "jobs": [], "attempts": [],
              "evaluation_only": True, "training_or_checkpoint_selection": False,
              "final_test_used": False}
    save(LEDGER, ledger)
    return ledger


def running_count() -> int:
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes",
               "-o", "ConnectTimeout=8", "zeus", "/opt/pbs/bin/qstat -u alexander.z"]
    output = subprocess.run(command, capture_output=True, text=True,
                            check=True, timeout=120).stdout
    rows = [line.split() for line in output.splitlines()
            if re.match(r"^\d+[^ ]*\.zeus", line)]
    if not rows:
        raise ValueError("PBS running-job count unavailable")
    return sum(parts[-2] == "R" for parts in rows)


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] != "frozen_before_submission" or ledger["jobs"] or ledger["attempts"] or \
            sha(CODE / "manifest.json") != ledger["code_manifest_sha256"] or \
            sha(OUT / "check_receipt.json") != ledger["check_receipt_sha256"]:
        raise ValueError("Gallery frozen state changed or submission already attempted")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen gallery code changed: {name}")
    active_before = running_count()
    if active_before > 15:
        raise ValueError(f"No free slot under approved cap16: {active_before} running")
    rich = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    loader = ROOT / "notebooks/results/mixed200_ae_source_gradients_v1/code_v1"
    evaluator = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1/code_v1"
    transfer = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/code_v1"
    trace = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1/code_v1"
    variables = (f"LSS_GALLERY_CODE={CODE},LSS_TRACE_CODE={trace},LSS_TRANSFER_CODE={transfer},"
                 f"LSS_SOURCE_GRAD_CODE={loader},LSS_EVAL_CODE={evaluator},LSS_RICH_CODE={rich},"
                 f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}")
    args = ["-l", "select=1:ncpus=4:mem=8gb", "-v", variables, str(CODE / "gallery.pbs")]
    ledger["status"] = "submission_attempt_in_progress"
    ledger["attempts"].append({"host": "zeus", "pbs_arguments": args,
        "active_running_before": active_before, "timeout_seconds": 120,
        "attempted_at_utc": datetime.now(timezone.utc).isoformat()})
    save(LEDGER, ledger)
    try:
        job_id = submit_qsub(args, host="zeus", timeout=120)
    except Exception as error:
        ledger["status"] = "error_requires_exact_attempt_reconciliation"
        ledger["attempts"][-1]["error"] = repr(error)
        save(LEDGER, ledger)
        raise
    ledger["status"] = "submitted"
    ledger["attempts"][-1]["job_id"] = job_id
    ledger["jobs"] = [{"job_id": job_id, "host": "zeus", "code_root": str(CODE),
                       "ncpus": 4, "mem_gb": 8, "walltime": "01:00:00",
                       "submitted_at_utc": datetime.now(timezone.utc).isoformat()}]
    save(LEDGER, ledger)
    return ledger["jobs"][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    print(json.dumps({"freeze": freeze, "submit": submit}[parser.parse_args().action](),
                     indent=2, sort_keys=True))
