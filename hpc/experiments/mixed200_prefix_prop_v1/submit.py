"""Freeze the reviewed prefix recipe, then submit four one-to-one gated fits."""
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

HERE = ROOT / "hpc/experiments/mixed200_prefix_prop_v1"
OUT = ROOT / "notebooks/results/mixed200_prefix_prop_v1"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "run.py", "preflight.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def checked_preflight() -> dict:
    receipt = json.loads((OUT / "preflight_receipt.json").read_text())
    assert receipt["status"] == "passed_no_training_or_physical_evaluation"
    assert receipt["reference_500_statistics_exact_tensor_parity"]
    assert receipt["protocol_sha256"] == sha(HERE / "protocol.json")
    assert receipt["run_source_sha256"] == sha(HERE / "run.py")
    assert receipt["preflight_source_sha256"] == sha(HERE / "preflight.py")
    protocol = json.loads((HERE / "protocol.json").read_text())
    assert receipt["initial_state_sha256"] == protocol["reference_initial_state_sha256"]
    assert {int(k): v["training_windows"] for k, v in receipt["prefix_checks"].items()} == {200: 21840, 300: 33840}
    return receipt


def freeze() -> None:
    preflight = checked_preflight()
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    manifest = {name: sha(CODE / name) for name in FILES}
    dump(CODE / "manifest.json", manifest)
    dump(CODE / "manifest_receipt.json", {"manifest_sha256": sha(CODE / "manifest.json"),
                                         "preflight_receipt_sha256": sha(OUT / "preflight_receipt.json")})
    protocol = json.loads((CODE / "protocol.json").read_text())
    dump(OUT / "job_ledger.json", {
        "status": "prepared_not_submitted",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "preflight_receipt_sha256": sha(OUT / "preflight_receipt.json"),
        "reference_code_manifest_sha256": protocol["reference_code_manifest_sha256"],
        "frozen_ae_sha256": protocol["frozen_ae_sha256"],
        "immediate_jobs": protocol["immediate_jobs"],
        "dependencies_afterany": protocol["dependency_jobs_afterany"],
        "resource_request": protocol["resources"],
        "preflight_checks": preflight["prefix_checks"],
        "jobs": {}})
    print("FROZEN", sha(CODE / "manifest.json"))


def checked_code() -> tuple[dict, dict]:
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    receipt = json.loads((CODE / "manifest_receipt.json").read_text())
    assert sha(CODE / "manifest.json") == receipt["manifest_sha256"] == ledger["code_manifest_sha256"]
    assert sha(OUT / "preflight_receipt.json") == receipt["preflight_receipt_sha256"] == ledger["preflight_receipt_sha256"]
    for name, expected in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == expected, name
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert protocol["immediate_jobs"] == ledger["immediate_jobs"]
    assert protocol["dependency_jobs_afterany"] == ledger["dependencies_afterany"]
    assert set(protocol["immediate_jobs"]) == {"200_123"}
    assert set(protocol["dependency_jobs_afterany"]) == {"200_456", "300_123", "300_456"}
    assert len(set(protocol["dependency_jobs_afterany"].values())) == 3
    return ledger, protocol


def submit() -> None:
    ledger, protocol = checked_code()
    assert ledger["status"] in ("prepared_not_submitted", "partly_submitted")
    reference = ROOT / protocol["reference_code"]
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for length, seed in ((200, 123), (200, 456), (300, 123), (300, 456)):
        key = f"{length}_{seed}"
        if key in ledger["jobs"]:
            continue
        env = (f"LSS_CODE_ROOT={CODE},LSS_REFERENCE_CODE={reference},"
               f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base},"
               f"LSS_PREFIX={length},LSS_SEED={seed}")
        if key in protocol["immediate_jobs"]:
            arguments = ["-v", env, str(CODE / "run.pbs")]
            relationship = {"launch": "immediate"}
        else:
            dependency = protocol["dependency_jobs_afterany"][key]
            arguments = ["-W", f"depend=afterany:{dependency}", "-v", env,
                         str(CODE / "run.pbs")]
            relationship = {"launch": "afterany", "dependency": dependency}
        job = submit_qsub(arguments, host="zeus")
        ledger["jobs"][key] = {"job_id": job, **relationship, "length": length, "seed": seed}
        ledger["status"] = "partly_submitted"
        dump(OUT / "job_ledger.json", ledger)
        print(key, job)
    assert len(ledger["jobs"]) == 4
    ledger["status"] = "submitted"
    ledger["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    dump(OUT / "job_ledger.json", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "submit"))
    args = parser.parse_args()
    freeze() if args.action == "freeze" else submit()
