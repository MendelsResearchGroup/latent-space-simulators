"""Freeze and submit matched-horizon latent fits through normal zeus."""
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
from hpc.experiments.paper_latent_h8_v1.submit import verify_inputs

HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_latent_horizon_sweep_v1"
CODE = OUT / "code_v1"
H8 = ROOT / "notebooks/results/paper_latent_h8_v1/code_v1"
SOURCES = ("run.py", "run.pbs", "submit.py", "protocol.json")
HORIZONS = (1, 4, 16)
SEEDS = (123, 456, 786, 1024, 2048)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inputs() -> dict:
    source_manifest = json.loads((H8 / "manifest.json").read_text())
    for name, digest in source_manifest["snapshot_files"].items():
        if sha(H8 / name) != digest:
            raise ValueError(f"Original H8 snapshot changed: {name}")
    source_protocol = json.loads((H8 / "protocol.json").read_text())
    if verify_inputs(source_protocol) != source_manifest["frozen_inputs"]:
        raise ValueError("Original H8 frozen inputs changed")
    protocol = json.loads((HERE / "protocol.json").read_text())
    for key in ("data_manifest_sha256", "latent_predictor", "selection"):
        if protocol[key] != source_protocol[key]:
            raise ValueError(f"Matched-horizon recipe changed: {key}")
    return {"h8_manifest_sha256": sha(H8 / "manifest.json"),
            "h8_protocol_sha256": sha(H8 / "protocol.json"),
            "frozen_inputs": source_manifest["frozen_inputs"]}


def freeze() -> None:
    if CODE.exists() or (OUT / "job_ledger.json").exists():
        raise FileExistsError("Sweep snapshot or ledger already exists")
    provenance = inputs()
    CODE.mkdir(parents=True)
    for name in SOURCES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {"snapshot_files": {
        name: sha(CODE / name) for name in SOURCES}, "frozen_inputs": provenance})
    dump(OUT / "job_ledger.json", {"status": "prepared", "jobs": {},
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "protocol_sha256": sha(CODE / "protocol.json")})


def submit(horizon: int, seed: int) -> None:
    if horizon not in HORIZONS or seed not in SEEDS:
        raise ValueError("Unexpected sweep horizon/seed")
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Sweep manifest changed")
    manifest = json.loads((CODE / "manifest.json").read_text())
    for name, digest in manifest["snapshot_files"].items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Sweep snapshot changed: {name}")
    if sha(CODE / "protocol.json") != ledger["protocol_sha256"]:
        raise ValueError("Sweep protocol changed")
    if inputs() != manifest["frozen_inputs"]:
        raise ValueError("Sweep frozen inputs changed")
    key = f"h{horizon}_s{seed}"
    if key in ledger["jobs"] or (OUT / key).exists():
        raise FileExistsError(f"Sweep fit already exists: {key}")
    job = submit_qsub(["-v", f"LSS_CODE_ROOT={CODE},LSS_HORIZON={horizon},LSS_SEED={seed}",
                       str(CODE / "run.pbs")], host="zeus")
    ledger["jobs"][key] = {"job_id": job,
                           "submitted_at": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "submitted"
    dump(ledger_path, ledger)
    print(key, job, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "freeze":
        freeze()
    elif len(sys.argv) == 4 and sys.argv[1] == "submit":
        submit(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit("Usage: submit.py freeze | submit HORIZON SEED")
