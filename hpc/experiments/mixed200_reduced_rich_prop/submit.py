"""Freeze the 60/40/100 study and submit prep, six fits, then gated test."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_reduced_rich_prop"
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("protocol.json", "prepare.py", "raw_cache.py", "run.py", "scoring.py",
         "final_eval.py", "collect.py", "checks.py", "prepare.pbs", "run.pbs",
         "final_eval.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def validate_inputs(p: dict):
    for key in ("frozen_ae", "old_training_cache", "old_validation_cache",
                "old_rich_training_cache", "old_rich_statistics_cache",
                "old_rich_validation_cache", "data_manifest", "split",
                "historical_reference_propagator"):
        assert sha(ROOT / p[key]) == p[key + "_sha256"], key
    for key in ("dimension_run", "count_run", "prop_run", "matched_common", "matched_latent"):
        assert sha(ROOT / p["frozen_helpers"][key]) == p["frozen_helpers"][key + "_sha256"]
    assert sha((ROOT / p["frozen_helpers"]["matched_common"]).parent / "manifest.json") == p["frozen_matched_code_manifest_sha256"]
    assert sha(ROOT / "notebooks/results/mixed200_ae_denoise/code_v1/manifest.json") == p["frozen_base_code_manifest_sha256"]
    assert sha(ROOT / p["ae_development_reconstruction"] / "source_horizon_summary.csv") == p["ae_development_reconstruction_summary_sha256"]


def freeze():
    assert not CODE.exists() and not LEDGER.exists()
    p = json.loads((HERE / "protocol.json").read_text())
    validate_inputs(p)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(ROOT / "src/lss/dynamics/history_graph_propagator.py", CODE / "history_graph_propagator.py")
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in (*FILES, "history_graph_propagator.py")})
    ledger = {"status": "prepared", "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "frozen_ae_sha256": p["frozen_ae_sha256"],
              "input_sha256": {key: p[key + "_sha256"] for key in
                  ("old_training_cache", "old_validation_cache", "data_manifest", "split")},
              "resources": p["resources"],
              "dependency_plan": "prep afterok -> six fits -> afterok all six gated final evaluation and aggregation",
              "jobs": {}}
    dump(LEDGER, ledger)
    return ledger


def checked():
    ledger = json.loads(LEDGER.read_text())
    assert sha(CODE / "manifest.json") == ledger["code_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest, name
    p = json.loads((CODE / "protocol.json").read_text())
    validate_inputs(p)
    return ledger, p


def submit_prep():
    ledger, _ = checked()
    assert ledger["status"] == "prepared"
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    job = submit_qsub(["-v", env, str(CODE / "prepare.pbs")], host="zeus")
    ledger["jobs"]["preparation"] = job
    ledger["status"] = "preparation_submitted"
    ledger["submitted_at"] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    return ledger


def submit_runs():
    ledger, p = checked()
    assert ledger["status"] in ("preparation_submitted", "runs_partly_submitted")
    prep = ledger["jobs"]["preparation"]
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for arm in p["arms"]:
        for seed in p["seeds"]:
            key = f"{arm}_s{seed}"
            if key in ledger["jobs"]:
                continue
            env = (f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base},"
                   f"LSS_ARM={arm},LSS_SEED={seed}")
            job = submit_qsub(["-W", f"depend=afterok:{prep}", "-v", env,
                               str(CODE / "run.pbs")], host="zeus")
            ledger["jobs"][key] = job
            ledger["status"] = "runs_partly_submitted"
            dump(LEDGER, ledger)
    assert len(ledger["jobs"]) == 7
    ledger["status"] = "all_submitted"
    dump(LEDGER, ledger)
    return ledger


def submit_final():
    ledger, _ = checked()
    assert ledger["status"] == "all_submitted" and "final_evaluation" not in ledger["jobs"]
    fits = [ledger["jobs"][f"{arm}_s{seed}"]
            for arm in ("canonical", "history_mean", "history_attention")
            for seed in (123, 456)]
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    job = submit_qsub(["-W", f"depend=afterok:{':'.join(fits)}", "-v", env,
                       str(CODE / "final_eval.pbs")], host="zeus")
    ledger["jobs"]["final_evaluation"] = job
    ledger["status"] = "all_submitted_with_gated_final_evaluation"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit_prep", "submit_runs", "submit_final"))
    args = parser.parse_args()
    print(json.dumps({"freeze": freeze, "submit_prep": submit_prep,
                      "submit_runs": submit_runs, "submit_final": submit_final}[args.operation](), indent=2, sort_keys=True))
