"""Freeze and submit one evaluation-only recovery of the frozen nine-fit study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/one_traj_motion_origin_200_v1"
OUT = ROOT / "notebooks/results/one_traj_motion_origin_200_v1"
FROZEN = OUT / "source_snapshot/code_v1"
RECOVERY = OUT / "recovery_v1"
CODE = RECOVERY / "source_snapshot"
LEDGER = RECOVERY / "job_ledger.json"
MANIFEST = CODE / "manifest.json"
ORIGINAL_MANIFEST_SHA = "9cee301c406097c7844734db8118dd28e45d60b9673a1ba2153ce94c9d64bb79"
FAILED_EVAL_JOB = "4831654.zeus-master"
FAILED_COLLECT_JOB = "4831655.zeus-master"
CELLS = tuple((arm, seed) for arm in ("frame0_only", "short", "full") for seed in (123, 456, 786))
FILES = ("recover_evaluation.py", "recovery_evaluate.pbs", "submit_recovery.py")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def verify_original_snapshot() -> None:
    path = FROZEN / "manifest.json"
    if sha(path) != ORIGINAL_MANIFEST_SHA:
        raise ValueError("Original frozen source manifest changed")
    expected = json.loads(path.read_text())["files"]
    actual = {str(p.relative_to(FROZEN)): sha(p) for p in sorted(FROZEN.rglob("*"))
              if p.is_file() and p != path and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if actual != expected:
        raise ValueError("Original frozen source files changed")


def frozen_inputs() -> dict:
    prep = json.loads((OUT / "preparation.json").read_text())
    if prep["status"] != "completed" or sha(OUT / "prepared.pt") != prep["prepared_sha256"]:
        raise ValueError("Nine-fit preparation incomplete or changed")
    fits = {}
    for arm, seed in CELLS:
        folder = OUT / "fits" / f"{arm}_s{seed}"
        receipt_path = folder / "completed.json"
        receipt = json.loads(receipt_path.read_text())
        if receipt["status"] != "completed" or receipt["arm"] != arm or receipt["seed"] != seed or \
                sha(folder / "checkpoint.pt") != receipt["checkpoint_sha256"]:
            raise ValueError(f"Frozen fit failed identity/hash check: {arm} seed{seed}")
        fits[f"{arm}_s{seed}"] = {"checkpoint_sha256": receipt["checkpoint_sha256"],
                                 "completed_sha256": sha(receipt_path), "job_id": receipt["job_id"]}
    original_eval = OUT / "evaluation"
    if not original_eval.is_dir() or any(original_eval.iterdir()):
        raise ValueError("Original failed evaluation directory is not empty")
    failed_log = OUT / "logs" / f"evaluate_{FAILED_EVAL_JOB}.log"
    if "size of tensor a (13) must match the size of tensor b (4)" not in failed_log.read_text():
        raise ValueError("Original evaluation failure identity changed")
    collection_path = OUT / "collection.json"
    collection = json.loads(collection_path.read_text())
    if collection["job_id"] != FAILED_COLLECT_JOB or collection["status"] != "incomplete" or \
            collection["completed_valid_fits"] != 9 or collection["evaluation_status"] != "missing":
        raise ValueError("Original incomplete collection changed")
    return {"preparation_sha256": sha(OUT / "prepared.pt"),
            "preparation_receipt_sha256": sha(OUT / "preparation.json"),
            "fits": fits, "failed_evaluation_log_sha256": sha(failed_log),
            "incomplete_collection_sha256": sha(collection_path)}


def freeze(reviewed_recovery_sha256: str) -> None:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Recovery already frozen or submitted; preserve it")
    if sha(HERE / "recover_evaluation.py") != reviewed_recovery_sha256:
        raise ValueError("Reviewed recovery source changed")
    for name in FILES:
        if not (HERE / name).is_file():
            raise FileNotFoundError(HERE / name)
    verify_original_snapshot()
    inputs = frozen_inputs()
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(MANIFEST, {
        "files": {name: sha(CODE / name) for name in FILES},
        "original_source_snapshot_manifest_sha256": ORIGINAL_MANIFEST_SHA,
        "reviewed_recovery_sha256": reviewed_recovery_sha256,
        "frozen_inputs": inputs,
        "scope": "One evaluation-only recovery; nine prior checkpoints and original failed evaluation preserved",
    })
    dump(LEDGER, {
        "status": "frozen_before_submission", "frozen_at_utc": now(),
        "source_snapshot": str(CODE), "source_snapshot_manifest_sha256": sha(MANIFEST),
        "original_source_snapshot_manifest_sha256": ORIGINAL_MANIFEST_SHA,
        "reviewed_recovery_sha256": reviewed_recovery_sha256,
        "failed_original_evaluation_job": FAILED_EVAL_JOB,
        "failed_original_collection_job": FAILED_COLLECT_JOB,
        "frozen_inputs": inputs,
        "resources": {"queue": "mendels_q", "place": "free:shared", "ncpus": 8,
                      "memory": "16gb", "walltime": "06:00:00"},
        "attempt": None, "job": None,
    })
    print(json.dumps({"status": "frozen_before_submission", "manifest_sha256": sha(MANIFEST)}))


def verify_recovery_snapshot(ledger: dict) -> None:
    if sha(MANIFEST) != ledger["source_snapshot_manifest_sha256"]:
        raise ValueError("Recovery snapshot manifest changed")
    manifest = json.loads(MANIFEST.read_text())
    if manifest["files"] != {name: sha(CODE / name) for name in FILES} or \
            manifest["frozen_inputs"] != ledger["frozen_inputs"]:
        raise ValueError("Recovery snapshot files or provenance changed")
    verify_original_snapshot()
    if frozen_inputs() != ledger["frozen_inputs"]:
        raise ValueError("Original frozen checkpoints or failure artifacts changed before submission")


def frozen_submit(arguments: list[str]) -> str:
    helper = FROZEN / "hpc/submission.py"
    spec = importlib.util.spec_from_file_location("otm_frozen_submission", helper)
    if spec is None or spec.loader is None:
        raise ImportError(helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.submit_qsub(arguments, host="zeus", timeout=120)


def submit() -> None:
    ledger = json.loads(LEDGER.read_text())
    if ledger["attempt"] is not None or ledger["job"] is not None:
        raise RuntimeError("Recovery submission previously attempted; reconcile before any retry")
    verify_recovery_snapshot(ledger)
    variables = ",".join((
        f"LSS_CODE_ROOT={FROZEN}",
        f"LSS_LEGACY_CODE_ROOT={FROZEN / 'notebooks/results/mini_temperature200_frames500/code_v6'}",
        f"LSS_RECOVERY_CODE_ROOT={CODE}",
    ))
    arguments = ["-N", "otm200_recover", "-v", variables, str(CODE / "recovery_evaluate.pbs")]
    ledger["attempt"] = {"status": "attempted_requires_reconciliation_if_uncertain",
                         "at_utc": now(), "arguments": arguments}
    dump(LEDGER, ledger)
    try:
        job_id = frozen_submit(arguments)
    except Exception as error:
        ledger["attempt"]["error"] = repr(error)
        dump(LEDGER, ledger)
        raise
    ledger["attempt"].update(status="accepted", job_id=job_id)
    ledger["job"] = {"job_id": job_id, "name": "otm200_recover", "accepted_at_utc": now()}
    ledger["status"] = "submitted"
    dump(LEDGER, ledger)
    print(json.dumps({"status": "submitted", "job_id": job_id}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    parser.add_argument("--recovery-sha")
    args = parser.parse_args()
    if args.operation == "freeze":
        if not args.recovery_sha:
            parser.error("freeze requires the reviewed --recovery-sha")
        freeze(args.recovery_sha)
    else:
        submit()
