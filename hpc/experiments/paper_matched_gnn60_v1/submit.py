"""Freeze a hashed study snapshot, then submit through normal zeus once per job."""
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
OUT = ROOT / "notebooks/results/paper_matched_gnn60_v1"
CODE = OUT / "code_v1"
GRAPH_UTILS = Path("/rg/mendels_prj/alexander.z/DL-course-project/.venv/lib/python3.10/site-packages/graph_utils")
SOURCES = ("run.py", "run_latent.py", "run.pbs", "submit.py", "protocol.json")
FROZEN_EXTERNAL = {
    "notebooks/results/mixed200_reduced_rich_prop_60_40_100/validation_ae_per_network.csv",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def freeze():
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    protocol = json.loads((HERE / "protocol.json").read_text())
    assert protocol["status"] == "specified; not yet submitted"
    data = ROOT / protocol["data_manifest"]
    assert sha(data) == protocol["data_manifest_sha256"]
    manifest_data = json.loads(data.read_text())
    assert manifest_data["status"] == "complete"
    for source in protocol["sources"]:
        entry = manifest_data["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    (CODE / "dependencies" / "frozen").mkdir(parents=True)
    for name in SOURCES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copytree(ROOT / "src/lss", CODE / "dependencies/src/lss",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(GRAPH_UTILS, CODE / "dependencies/src/graph_utils",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    frozen = {
        "common.py": ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py",
        "protocol.json": ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/protocol.json",
        "scoring.py": ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1/scoring.py",
        "thermal_metric.py": ROOT / "notebooks/results/mixed200_ae_denoise/code_v1/thermal_metric.py",
    }
    for name, source in frozen.items():
        shutil.copy2(source, CODE / "dependencies/frozen" / name)
    snapshots = {str(path.relative_to(CODE)): sha(path) for path in CODE.rglob("*") if path.is_file()}
    assert snapshots["dependencies/src/lss/dynamics/paper_matched_gnn.py"] == sha(ROOT / "src/lss/dynamics/paper_matched_gnn.py")
    assert snapshots["dependencies/src/lss/dynamics/latent_influence_gnn.py"] == sha(ROOT / "src/lss/dynamics/latent_influence_gnn.py")
    assert snapshots["dependencies/frozen/common.py"] == sha(frozen["common.py"])
    assert snapshots["dependencies/frozen/scoring.py"] == sha(frozen["scoring.py"])
    dump(CODE / "manifest.json", {"snapshot_files": snapshots,
        "frozen_external_files": {relative: sha(ROOT / relative) for relative in FROZEN_EXTERNAL},
        "data_manifest_sha256": protocol["data_manifest_sha256"],
        "data_cache_sha256": {source: manifest_data["datasets"][source]["cache_sha256"]
                              for source in protocol["sources"]}})
    dump(OUT / "job_ledger.json", {"status": "prepared", "study": protocol["study"],
        "prepared_at": datetime.now(timezone.utc).isoformat(), "jobs": {},
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "data_manifest_sha256": protocol["data_manifest_sha256"]})
    print("FROZEN", CODE)


def submit(mode: str, seed: int | None, resume: bool):
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    manifest = json.loads((CODE / "manifest.json").read_text())
    assert sha(CODE / "manifest.json") == ledger["code_manifest_sha256"]
    assert sha(CODE / "protocol.json") == ledger["protocol_sha256"]
    for relative, digest in manifest["snapshot_files"].items():
        assert sha(CODE / relative) == digest, relative
    for relative, digest in manifest["frozen_external_files"].items():
        assert sha(ROOT / relative) == digest, relative
    protocol = json.loads((CODE / "protocol.json").read_text())
    assert mode in ("prepare", "gnn", "latent")
    if mode == "prepare":
        assert seed is None and not resume
        assert not (OUT / "cache/receipt.json").exists()
        key = "prepare"
        dependency = None
    else:
        assert seed in protocol["seeds"]
        key = f"{mode}_s{seed}"
        assert not (OUT / f"{mode}_s{seed}" / "selected_frozen.json").exists()
        if mode == "gnn" and not (OUT / "cache/receipt.json").exists():
            assert "prepare" in ledger["jobs"], "submit preparation first"
            dependency = ledger["jobs"]["prepare"][0]["job_id"]
        else:
            dependency = None
    existing = ledger["jobs"].get(key, [])
    assert bool(existing) == resume, "use --resume only for an already submitted incomplete fit"
    env = f"LSS_CODE_ROOT={CODE},LSS_MODE={mode}"
    if seed is not None:
        env += f",LSS_SEED={seed}"
    arguments = ["-v", env]
    if dependency is not None:
        arguments += ["-W", f"depend=afterok:{dependency}"]
    arguments.append(str(CODE / "run.pbs"))
    job = submit_qsub(arguments, host="zeus")
    ledger["jobs"].setdefault(key, []).append({"job_id": job,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "dependency_afterok": dependency, "resume": resume})
    ledger["status"] = "submitted"
    dump(ledger_path, ledger)
    print(job)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "prepare", "gnn", "latent"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "freeze":
        assert args.seed is None and not args.resume
        freeze()
    else:
        submit(args.mode, args.seed, args.resume)


if __name__ == "__main__":
    main()
