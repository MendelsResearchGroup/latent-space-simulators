"""Freeze reviewed multistep matrix and submit exact eight jobs via shared helper."""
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

HERE = ROOT / "hpc/experiments/mixed200_multistep_training_v1"
OUT = ROOT / "notebooks/results/mixed200_multistep_training_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
FILES = ("fit.py", "fit.pbs", "protocol.json", "submit.py", "collect.py", "checks.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol: dict) -> None:
    cache_receipt = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/cache/receipt.json"
    if sha(cache_receipt) != protocol["prepared_cache_receipt_sha256"] or \
            sha(OLD / "manifest.json") != protocol["old_code_manifest_sha256"]:
        raise ValueError("Old frozen cache or code receipt changed")
    old_protocol = json.loads((OLD / "protocol.json").read_text())
    if sha(ROOT / old_protocol["frozen_ae"]) != protocol["frozen_ae_sha256"]:
        raise ValueError("Frozen AE changed")
    receipt = json.loads(cache_receipt.read_text())
    for name, digest in receipt["files_sha256"].items():
        if sha(cache_receipt.parent / f"{name}.pt") != digest:
            raise ValueError(f"Prepared {name} cache changed")
    if receipt["validation_gt_h200_valid_per_source"] != {s: 40 for s in protocol["sources"]}:
        raise ValueError("Validation GT valid count changed")
    for seed, metadata in protocol["warm_checkpoints"].items():
        path = ROOT / metadata["path"]
        frozen = json.loads((path.parent / "selected_frozen.json").read_text())
        if sha(path) != metadata["sha256"] or \
                frozen["selected_checkpoint_sha256"] != metadata["sha256"] or \
                frozen["selected_epoch"] != metadata["selected_epoch"]:
            raise ValueError(f"Warm checkpoint/selection changed for seed{seed}")


def freeze() -> dict:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Study already frozen")
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify_inputs(protocol)
    checks = OUT / "checks_receipt.json"
    checked = json.loads(checks.read_text())
    if checked["status"] != "passed" or checked["test_response_used"]:
        raise ValueError("Focused checks did not pass")
    for name, key in (("checks.py", "checks_script_sha256"),
                      ("fit.py", "fit_script_sha256"),
                      ("protocol.json", "protocol_sha256")):
        if sha(HERE / name) != checked[key]:
            raise ValueError(f"Focused checks not bound to final source: {name}")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "frozen_before_submission", "frozen_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "old_code_manifest_sha256": protocol["old_code_manifest_sha256"],
              "prepared_cache_receipt_sha256": protocol["prepared_cache_receipt_sha256"],
              "warm_checkpoints": protocol["warm_checkpoints"],
              "checks_receipt_sha256": sha(checks),
              "frozen_ae_sha256": protocol["frozen_ae_sha256"],
              "resources": protocol["resources"], "jobs": {}, "final_test_job": False}
    dump(LEDGER, ledger)
    return ledger


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] not in ("frozen_before_submission", "partly_submitted"):
        raise ValueError("Bad submission state")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Frozen code manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen code changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify_inputs(protocol)
    if sha(OUT / "checks_receipt.json") != ledger["checks_receipt_sha256"]:
        raise ValueError("Focused checks receipt changed")
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for arm in protocol["arms"]:
        for seed in protocol["seeds"]:
            key = f"{arm}_s{seed}"
            if key in ledger["jobs"]:
                continue
            env = (f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD},LSS_MATCHED_CODE={matched},"
                   f"LSS_BASE_CODE={base},LSS_ARM={arm},LSS_SEED={seed}")
            job = submit_qsub(["-v", env, str(CODE / "fit.pbs")], host="zeus")
            ledger["jobs"][key] = job
            ledger["status"] = "partly_submitted"
            dump(LEDGER, ledger)
    ledger["status"] = "all_eight_submitted"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps({"freeze": freeze, "submit": submit}[args.action](), indent=2))
