"""Freeze the H8 recipe and submit its two fresh fits through normal zeus."""
from __future__ import annotations

import argparse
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
OUT = ROOT / "notebooks/results/paper_latent_h8_v1"
CODE = OUT / "code_v1"
SOURCES = ("run.py", "run.pbs", "submit.py", "protocol.json")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol: dict) -> dict:
    h1 = protocol["frozen_h1_snapshot"]
    h1_code = ROOT / h1["code_root"]
    manifest_path = ROOT / h1["manifest"]
    if sha(manifest_path) != h1["manifest_sha256"]:
        raise ValueError("Frozen H1 manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for relative, digest in manifest["snapshot_files"].items():
        if sha(h1_code / relative) != digest:
            raise ValueError(f"Frozen H1 file changed: {relative}")
    data_path = ROOT / protocol["data_manifest"]
    if sha(data_path) != protocol["data_manifest_sha256"]:
        raise ValueError("Training data manifest changed")
    data = json.loads(data_path.read_text())
    if data["status"] != "complete":
        raise ValueError("Training data cache is incomplete")
    for source in protocol["sources"]:
        item = data["datasets"][source]
        if sha(Path(item["cache_path"])) != item["cache_sha256"]:
            raise ValueError(f"Training data cache changed: {source}")
    predictor = protocol["latent_predictor"]
    if sha(ROOT / predictor["frozen_ae"]) != predictor["frozen_ae_sha256"]:
        raise ValueError("Frozen AE changed")
    receipt_path = ROOT / predictor["cache_receipt"]
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "completed" or receipt["frozen_ae_sha256"] != predictor["frozen_ae_sha256"]:
        raise ValueError("Latent cache receipt is ineligible")
    cache = ROOT / predictor["cached_latents"]
    for name, digest in receipt["files_sha256"].items():
        if sha(cache / f"{name}.pt") != digest:
            raise ValueError(f"Latent cache changed: {name}")
    return {"h1_manifest_sha256": h1["manifest_sha256"],
            "data_manifest_sha256": protocol["data_manifest_sha256"],
            "data_cache_sha256": {source: data["datasets"][source]["cache_sha256"]
                                  for source in protocol["sources"]},
            "frozen_ae_sha256": predictor["frozen_ae_sha256"],
            "latent_cache_receipt_sha256": sha(receipt_path),
            "latent_cache_files_sha256": receipt["files_sha256"]}


def freeze() -> None:
    if CODE.exists() or (OUT / "job_ledger.json").exists():
        raise FileExistsError("H8 snapshot or ledger already exists")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if protocol["status"] != "specified; not yet submitted":
        raise ValueError("H8 protocol status changed")
    inputs = verify_inputs(protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in SOURCES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {
        "snapshot_files": {name: sha(CODE / name) for name in SOURCES},
        "frozen_inputs": inputs,
    })
    dump(OUT / "job_ledger.json", {
        "status": "prepared", "study": protocol["study"],
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "jobs": {}, "code_manifest_sha256": sha(CODE / "manifest.json"),
        "protocol_sha256": sha(CODE / "protocol.json"),
    })
    print("FROZEN", CODE)


def submit(seed: int, resume: bool) -> None:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    manifest_path = CODE / "manifest.json"
    if sha(manifest_path) != ledger["code_manifest_sha256"]:
        raise ValueError("H8 code manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest["snapshot_files"].items():
        if sha(CODE / name) != digest:
            raise ValueError(f"H8 snapshot changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    if sha(CODE / "protocol.json") != ledger["protocol_sha256"]:
        raise ValueError("H8 protocol changed")
    if verify_inputs(protocol) != manifest["frozen_inputs"]:
        raise ValueError("H8 frozen input set changed")
    if seed not in protocol["seeds"]:
        raise ValueError(f"Unexpected H8 seed: {seed}")
    key = f"latent_s{seed}"
    if (OUT / key / "selected_frozen.json").exists():
        raise FileExistsError(f"H8 seed {seed} already completed")
    existing = ledger["jobs"].get(key, [])
    if bool(existing) != resume:
        raise ValueError("Use --resume only after an incomplete prior submission")
    job = submit_qsub(["-v", f"LSS_CODE_ROOT={CODE},LSS_SEED={seed}",
                       str(CODE / "run.pbs")], host="zeus")
    ledger["jobs"].setdefault(key, []).append({
        "job_id": job, "submitted_at": datetime.now(timezone.utc).isoformat(),
        "resume": resume,
    })
    ledger["status"] = "submitted"
    dump(ledger_path, ledger)
    print(job)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "submit"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "freeze":
        if args.seed is not None or args.resume:
            parser.error("freeze accepts neither --seed nor --resume")
        freeze()
    else:
        if args.seed is None:
            parser.error("submit requires --seed")
        submit(args.seed, args.resume)


if __name__ == "__main__":
    main()
