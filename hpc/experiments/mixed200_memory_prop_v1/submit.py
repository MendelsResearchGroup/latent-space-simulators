"""Freeze two matched memory fits and submit through normal zeus."""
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

HERE = ROOT / "hpc/experiments/mixed200_memory_prop_v1"
OUT = ROOT / "notebooks/results/mixed200_memory_prop_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
FILES = ("fit.py", "fit.pbs", "protocol.json", "submit.py", "collect.py", "checks.py")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def verify_inputs(protocol):
    cache = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/cache/receipt.json"
    if sha(cache) != protocol["prepared_cache_receipt_sha256"]:
        raise ValueError("prepared cache receipt changed")
    if sha(OLD / "manifest.json") != protocol["old_code_manifest_sha256"]:
        raise ValueError("old code manifest changed")
    old_protocol = json.loads((OLD / "protocol.json").read_text())
    if sha(ROOT / old_protocol["frozen_ae"]) != protocol["frozen_ae_sha256"]:
        raise ValueError("frozen AE changed")
    warm = ROOT / protocol["warm_checkpoint"]
    if sha(warm) != protocol["warm_checkpoint_sha256"]:
        raise ValueError("warm checkpoint changed")
    if json.loads((warm.parent / "selected_frozen.json").read_text())["selected_checkpoint_sha256"] != protocol["warm_checkpoint_sha256"]:
        raise ValueError("warm selected receipt changed")
    receipt = json.loads(cache.read_text())
    for name, digest in receipt["files_sha256"].items():
        if sha(cache.parent / f"{name}.pt") != digest:
            raise ValueError(f"prepared {name} cache changed")
    if receipt["validation_gt_h200_valid_per_source"] != {s: 40 for s in protocol["sources"]}:
        raise ValueError("validation truth count changed")


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("study already frozen")
    protocol = json.loads((HERE / "protocol.json").read_text())
    verify_inputs(protocol)
    checks = OUT / "checks_receipt.json"
    checked = json.loads(checks.read_text())
    if checked["status"] != "passed" or checked["test_response_used"]:
        raise ValueError("focused checks not passed")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(ROOT / "src/lss/dynamics/memory_propagator.py", CODE / "memory_propagator.py")
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in (*FILES, "memory_propagator.py")})
    ledger = {"status": "frozen_before_submission", "frozen_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "old_code_manifest_sha256": protocol["old_code_manifest_sha256"],
              "prepared_cache_receipt_sha256": protocol["prepared_cache_receipt_sha256"],
              "warm_checkpoint_sha256": protocol["warm_checkpoint_sha256"],
              "checks_receipt_sha256": sha(checks),
              "frozen_ae_sha256": protocol["frozen_ae_sha256"],
              "resources": protocol["resources"], "jobs": {}, "final_test_job": False}
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] not in ("frozen_before_submission", "partly_submitted"):
        raise ValueError("bad submission state")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("frozen manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"frozen code changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify_inputs(protocol)
    if sha(OUT / "checks_receipt.json") != ledger["checks_receipt_sha256"]:
        raise ValueError("focused checks receipt changed")
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for arm in protocol["arms"]:
        if arm in ledger["jobs"]:
            continue
        env = (f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD},LSS_MATCHED_CODE={matched},"
               f"LSS_BASE_CODE={base},LSS_ARM={arm}")
        job = submit_qsub(["-v", env, str(CODE / "fit.pbs")], host="zeus")
        ledger["jobs"][arm] = job
        ledger["status"] = "partly_submitted"
        dump(LEDGER, ledger)
    ledger["status"] = "both_submitted"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps({"freeze": freeze, "submit": submit}[args.action](), indent=2))
