"""Freeze and submit one read-only full-frame checkpoint evaluation."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_fullframe_reuse"
OUT = ROOT / "notebooks/results/mixed200_reduced_fullframe_reuse"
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
    for kind in ("matched", "base"):
        verify_snapshot(ROOT / p[f"{kind}_frozen_code"], p[f"{kind}_code_manifest_sha256"])
    for name, digest in p["historical_inference_sha256"].items():
        assert sha(ROOT / p["base_frozen_code"] / "src" / name) == digest
        for count in (20, 40):
            assert sha(Path(p[f"fullframe_{count}_root"]) / "snapshot/src" / name) == digest
    for stem in ("current_data_manifest", "current_split"):
        assert sha(ROOT / p[stem]) == p[f"{stem}_sha256"]
    for count in (20, 40):
        folder = Path(p[f"fullframe_{count}_root"])
        assert sha(folder / "source_manifest.json") == p[f"fullframe_{count}_source_manifest_sha256"]
        assert sha(folder / "ae/ae.pt") == p[f"fullframe_{count}_ae_sha256"]
        assert json.loads((folder / "ae/receipt.json").read_text())["status"] == "complete"
    twenty = Path(p["fullframe_20_root"])
    assert sha(twenty / "prop/propagator.pt") == p["fullframe_20_prop_sha256"]
    assert json.loads((twenty / "prop/receipt.json").read_text())["status"] == "complete"
    manifest = json.loads((ROOT / p["current_data_manifest"]).read_text())
    split = json.loads((ROOT / p["current_split"]).read_text())
    assert split["sources"] == p["sources"]
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    assert manifest["status"] == "complete"
    cache = {}
    for source in p["sources"]:
        entry = manifest["datasets"][source]
        measured = sha(Path(entry["cache_path"]))
        assert measured == entry["cache_sha256"]
        cache[source] = measured
    for mode, path in p["baseline_prefix_paths"].items():
        assert sha(ROOT / path) == p["baseline_prefix_sha256"][mode]
        frame = path.replace("per_network_prefix.csv", "per_network_frame.csv")
        assert sha(ROOT / frame) == p["baseline_frame_sha256"][mode]
    return {"verified_cache_sha256": cache,
            "current_data_manifest_sha256": p["current_data_manifest_sha256"],
            "current_split_sha256": p["current_split_sha256"],
            "fullframe_20_ae_sha256": p["fullframe_20_ae_sha256"],
            "fullframe_20_prop_sha256": p["fullframe_20_prop_sha256"],
            "fullframe_40_ae_sha256": p["fullframe_40_ae_sha256"]}


def freeze() -> dict:
    assert not CODE.exists() and not (OUT / "job_ledger.json").exists()
    p = json.loads((HERE / "protocol.json").read_text())
    evidence = inputs(p)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "prepared", "study": p["study"],
              "prepared_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "resources": p["resources"], **evidence}
    dump(OUT / "job_ledger.json", ledger)
    return ledger


def submit() -> dict:
    ledger_path = OUT / "job_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["status"] == "prepared"
    verify_snapshot(CODE, ledger["code_manifest_sha256"])
    p = json.loads((CODE / "protocol.json").read_text())
    assert all(ledger[k] == v for k, v in inputs(p).items())
    environment = (f"LSS_CODE_ROOT={CODE},"
                   f"LSS_MATCHED_CODE={ROOT / p['matched_frozen_code']},"
                   f"LSS_BASE_CODE={ROOT / p['base_frozen_code']}")
    job = submit_qsub(["-v", environment, str(CODE / "run.pbs")], host="zeus")
    ledger["job_id"] = job
    ledger["status"] = "submitted"
    ledger["submitted_at"] = datetime.now(timezone.utc).isoformat()
    dump(ledger_path, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == "freeze" else submit(), indent=2, sort_keys=True))
