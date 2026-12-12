"""Freeze and submit the single inference-only stiffness latent-path job."""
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

HERE = ROOT / "hpc/experiments/mixed200_stiffness_latent_paths"
OUT = ROOT / "notebooks/results/mixed200_stiffness_latent_paths"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("protocol.json", "run.py", "run.pbs", "submit.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def inputs(p: dict):
    for label in ("frozen_ae", "frozen_prop", "data_manifest", "split"):
        assert sha(ROOT / p[label]) == p[label + "_sha256"], label
    for label in ("reference_ae", "reference_rollout"):
        assert sha(ROOT / p[label] / "source_horizon_summary.csv") == p[label + "_summary_sha256"]
    split = json.loads((ROOT / p["split"]).read_text())
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    return {label + "_sha256": p[label + "_sha256"] for label in ("frozen_ae", "frozen_prop", "data_manifest", "split")}


def freeze():
    assert not CODE.exists() and not LEDGER.exists()
    p = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(p)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "prepared", "study": p["study"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "resources": p["resources"], **evidence}
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    assert ledger["status"] == "prepared"
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest
    assert sha(CODE / "manifest.json") == ledger["code_manifest_sha256"]
    p = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[k] == v for k, v in inputs(p).items())
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    job = submit_qsub(["-v", env, str(CODE / "run.pbs")], host="zeus")
    ledger.update(status="submitted", submitted_at=datetime.now(timezone.utc).isoformat(), job_id=job)
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
