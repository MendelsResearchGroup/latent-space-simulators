"""Freeze and submit two exact full-200 terminal-checkpoint reruns."""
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

HERE = ROOT / "hpc/experiments/mixed200_reduced_full_rollout_terminal"
OUT = ROOT / "notebooks/results/mixed200_reduced_full_rollout_terminal"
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
    for path_key, hash_key in (("frozen_prior_code", "frozen_prior_code_manifest_sha256"),
                               ("matched_frozen_code", "matched_code_manifest_sha256"),
                               ("base_frozen_code", "base_code_manifest_sha256")):
        verify_snapshot(ROOT / p[path_key], p[hash_key])
    assert sha(ROOT / p["frozen_prior_code"] / "run.py") == p["frozen_prior_run_sha256"]
    for stem in ("baseline_ae", "baseline_prop", "data_manifest", "split"):
        assert sha(ROOT / p[stem]) == p[f"{stem}_sha256"]
    split = json.loads((ROOT / p["split"]).read_text())
    manifest = json.loads((ROOT / p["data_manifest"]).read_text())
    assert split["sources"] == p["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    assert manifest["status"] == "complete"
    cache_sha = {}
    for source in p["sources"]:
        entry = manifest["datasets"][source]
        measured = sha(Path(entry["cache_path"]))
        assert measured == entry["cache_sha256"]
        cache_sha[source] = measured
    for arm in p["arms"]:
        folder = ROOT / p["prior_result"] / arm
        assert sha(folder / "model.pt") == p["prior_initial_checkpoint_sha256"]
        assert sha(folder / "history.csv") == p["prior_history_sha256"][arm]
        assert json.loads((folder / "fit_completed.json").read_text())["selected_epoch"] == -1
        for mode, key in (("latent", "prior_initial_rollout_summary_sha256"),
                          ("ae_reconstruction", "prior_initial_ae_reconstruction_summary_sha256")):
            assert sha(folder / mode / "development/source_horizon_summary.csv") == p[key]
    return {"split_sha256": p["split_sha256"],
            "data_manifest_sha256": p["data_manifest_sha256"],
            "baseline_ae_sha256": p["baseline_ae_sha256"],
            "baseline_prop_sha256": p["baseline_prop_sha256"],
            "prior_initial_checkpoint_sha256": p["prior_initial_checkpoint_sha256"],
            "verified_source_cache_sha256": cache_sha}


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
              "arms": p["arms"], "jobs": {}, "resources": p["resources"], **evidence}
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
