"""Freeze and submit the bounded early-window propagator pilot."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_prop_early_window"
OUT = ROOT / "notebooks/results/mixed200_reduced_prop_early_window"
CODE = OUT / "code_v1"
FILES = ("protocol.json", "run.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def verify_snapshot(path: Path, digest: str):
    assert sha(path / "manifest.json") == digest
    for name, expected in json.loads((path / "manifest.json").read_text()).items():
        assert sha(path / name) == expected


def inputs(protocol: dict) -> dict:
    for stem in ("frozen_ae", "historical_prop", "baseline_terminal"):
        assert sha(ROOT / protocol[stem]) == protocol[f"{stem}_sha256"]
    for stem in ("prop", "matched", "base"):
        verify_snapshot(ROOT / protocol[f"{stem}_frozen_code"],
                        protocol[f"{stem}_code_manifest_sha256"])
    split_path, manifest_path = ROOT / protocol["split"], ROOT / protocol["data_manifest"]
    assert sha(split_path) == protocol["split_sha256"]
    assert sha(manifest_path) == protocol["data_manifest_sha256"]
    split = json.loads(split_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert split["sources"] == protocol["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    assert manifest["status"] == "complete"
    for source in protocol["sources"]:
        entry = manifest["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    cache = ROOT / protocol["baseline_cache"]
    assert sha(cache / "cache_manifest.json") == protocol["baseline_cache_manifest_sha256"]
    receipt = json.loads((cache / "cache_manifest.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["train_ids"] == split["train_ids_by_count"]["20"]
    assert receipt["validation_ids"] == split["validation_ids"]
    assert receipt["development_ids"] == split["development_ids"]
    for part in ("training", "validation", "development"):
        assert sha(cache / f"{part}.pt") == receipt["files_sha256"][part]
    return {"split_sha256": sha(split_path), "data_manifest_sha256": sha(manifest_path),
            "frozen_ae_sha256": protocol["frozen_ae_sha256"],
            "historical_prop_sha256": protocol["historical_prop_sha256"],
            "baseline_terminal_sha256": protocol["baseline_terminal_sha256"],
            "baseline_cache_manifest_sha256": sha(cache / "cache_manifest.json")}


def freeze():
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    write(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "prepared", "study": protocol["study"],
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "jobs": {}, "resources": protocol["resources"], **evidence}
    write(OUT / "job_ledger.json", ledger)
    return ledger


def submit():
    path = OUT / "job_ledger.json"
    ledger = json.loads(path.read_text())
    assert ledger["status"] == "prepared" and not ledger["jobs"]
    verify_snapshot(CODE, ledger["code_manifest_sha256"])
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[key] == value for key, value in inputs(protocol).items())
    env = (f'LSS_CODE_ROOT={CODE},'
           f'LSS_MATCHED_CODE={ROOT / protocol["matched_frozen_code"]},'
           f'LSS_BASE_CODE={ROOT / protocol["base_frozen_code"]}')
    job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
    ledger["jobs"]["early_window_terminal"] = job
    ledger["status"] = "submitted"
    ledger["submitted_at"] = datetime.now(timezone.utc).isoformat()
    write(path, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
