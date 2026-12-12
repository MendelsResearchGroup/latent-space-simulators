"""Freeze and submit two matched frozen-AE graph-context pilots."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_frozen_graph_context"
OUT = ROOT / "notebooks/results/mixed200_reduced_frozen_graph_context"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "run.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def verify_snapshot(folder: Path, expected: str) -> None:
    assert sha(folder / "manifest.json") == expected
    for name, digest in json.loads((folder / "manifest.json").read_text()).items():
        assert sha(folder / name) == digest


def inputs(p: dict) -> dict:
    for path_key, hash_key in (("prop_frozen_code", "prop_code_manifest_sha256"),
                               ("matched_frozen_code", "matched_code_manifest_sha256"),
                               ("base_frozen_code", "base_code_manifest_sha256")):
        verify_snapshot(ROOT / p[path_key], p[hash_key])
    for stem in ("frozen_ae", "frozen_feature_cache", "ae_reconstruction_summary", "data_manifest", "split"):
        assert sha(ROOT / p[stem]) == p[f"{stem}_sha256"]
    cache = ROOT / p["baseline_cache"]
    assert sha(cache / "cache_manifest.json") == p["baseline_cache_manifest_sha256"]
    receipt = json.loads((cache / "cache_manifest.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["counts"] == {"training": 40, "validation": 40, "development": 80}
    assert receipt["frozen_ae_sha256"] == p["frozen_ae_sha256"]
    for name, digest in receipt["files_sha256"].items():
        assert sha(cache / f"{name}.pt") == digest
    audit = json.loads((ROOT / p["frozen_feature_receipt"]).read_text())
    assert audit["frozen_feature_cache_sha256"] == p["frozen_feature_cache_sha256"]
    assert audit["development_or_response_labels_used"] is False
    split = json.loads((ROOT / p["split"]).read_text())
    assert split["sources"] == p["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    return {"frozen_ae_sha256": p["frozen_ae_sha256"],
            "frozen_feature_cache_sha256": p["frozen_feature_cache_sha256"],
            "baseline_cache_manifest_sha256": p["baseline_cache_manifest_sha256"],
            "baseline_cache_files_sha256": receipt["files_sha256"],
            "split_sha256": p["split_sha256"],
            "data_manifest_sha256": p["data_manifest_sha256"]}


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    p = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(p)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "prepared", "study": p["study"], "arms": p["arms"],
              "jobs": {}, "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "resources": p["resources"], **evidence}
    dump(OUT / "job_ledger.json", ledger)
    return ledger


def submit() -> dict:
    path = OUT / "job_ledger.json"
    ledger = json.loads(path.read_text())
    assert ledger["status"] in ("prepared", "partially_submitted")
    verify_snapshot(CODE, ledger["code_manifest_sha256"])
    p = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[key] == value for key, value in inputs(p).items())
    for arm in ledger["arms"]:
        if arm in ledger["jobs"]:
            continue
        environment = (f"LSS_CODE_ROOT={CODE},"
                       f"LSS_MATCHED_CODE={ROOT / p['matched_frozen_code']},"
                       f"LSS_BASE_CODE={ROOT / p['base_frozen_code']},LSS_ARM={arm}")
        job = submit_qsub(["-v", environment, str(CODE / "run.pbs")], host="zeus")
        ledger["jobs"][arm] = job
        ledger["status"] = "partially_submitted"
        ledger["last_submission_at"] = datetime.now(timezone.utc).isoformat()
        dump(path, ledger)
    ledger["status"] = "submitted"
    dump(path, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
