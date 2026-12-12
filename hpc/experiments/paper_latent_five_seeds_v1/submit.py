"""Freeze and submit the three additional H8 propagator seeds."""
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

BASE = ROOT / "notebooks/results/paper_latent_h8_v1/code_v1"
OUT = ROOT / "notebooks/results/paper_latent_five_seeds_v1"
CODE = OUT / "code_v1"
SEEDS = (786, 1024, 2048)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verified_source() -> dict:
    manifest_path = BASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest["snapshot_files"].items():
        if sha(BASE / name) != digest:
            raise ValueError(f"Original H8 snapshot changed: {name}")
    protocol = json.loads((BASE / "protocol.json").read_text())
    if tuple(protocol["seeds"]) != (123, 456):
        raise ValueError("Original H8 seed protocol changed")
    if verify_inputs(protocol) != manifest["frozen_inputs"]:
        raise ValueError("Original H8 frozen input set changed")
    return {"source_manifest_sha256": sha(manifest_path),
            "source_protocol_sha256": sha(BASE / "protocol.json"),
            "frozen_inputs": manifest["frozen_inputs"]}


def freeze() -> None:
    if CODE.exists() or (OUT / "job_ledger.json").exists():
        raise FileExistsError("Additional H8 snapshot or ledger already exists")
    provenance = verified_source()
    CODE.mkdir(parents=True)
    for name in ("run.py", "run.pbs"):
        source = (BASE / name).read_text()
        changed = source.replace("paper_latent_h8_v1", "paper_latent_five_seeds_v1")
        if changed == source:
            raise ValueError(f"Expected output path missing in {name}")
        if name == "run.pbs":
            changed = changed.replace("ncpus=8:mem=16gb", "ncpus=6:mem=8gb")
            changed = changed.replace("OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8",
                                      "OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6")
            if "ncpus=6:mem=8gb" not in changed or "OMP_NUM_THREADS=6" not in changed:
                raise ValueError("Expected resource request missing in original H8 PBS")
        (CODE / name).write_text(changed)
    protocol = json.loads((BASE / "protocol.json").read_text())
    protocol["study"] = "paper_latent_five_seeds_v1"
    protocol["status"] = "three additional propagator seeds; original two retained separately"
    protocol["seeds"] = list(SEEDS)
    protocol["claim_boundary"] += " Additional propagator seeds condition on the same single frozen AE; they are not independent AE seeds."
    dump(CODE / "protocol.json", protocol)
    dump(CODE / "manifest.json", {"snapshot_files": {
        name: sha(CODE / name) for name in ("run.py", "run.pbs", "protocol.json")},
        "source": provenance})
    dump(OUT / "job_ledger.json", {"status": "prepared", "jobs": {},
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "protocol_sha256": sha(CODE / "protocol.json")})


def submit(seed: int) -> None:
    if seed not in SEEDS:
        raise ValueError(f"Unexpected H8 seed {seed}")
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("Additional H8 manifest changed")
    manifest = json.loads((CODE / "manifest.json").read_text())
    for name, digest in manifest["snapshot_files"].items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Additional H8 code changed: {name}")
    if sha(CODE / "protocol.json") != ledger["protocol_sha256"]:
        raise ValueError("Additional H8 protocol changed")
    if verified_source() != manifest["source"]:
        raise ValueError("Original H8 source or frozen inputs changed")
    key = f"latent_s{seed}"
    if key in ledger["jobs"] or (OUT / key).exists():
        raise FileExistsError(f"Additional H8 seed {seed} already launched")
    job_id = submit_qsub(["-v", f"LSS_CODE_ROOT={CODE},LSS_SEED={seed}",
                           str(CODE / "run.pbs")], host="zeus")
    ledger["jobs"][key] = {"job_id": job_id,
                           "submitted_at": datetime.now(timezone.utc).isoformat()}
    ledger["status"] = "submitted"
    dump(ledger_path, ledger)
    print(seed, job_id)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "freeze":
        freeze()
    elif len(sys.argv) == 3 and sys.argv[1] == "submit":
        submit(int(sys.argv[2]))
    else:
        raise SystemExit("Usage: submit.py freeze | submit SEED")
