"""Submit frozen iterative study stages, then the guarded physics chain."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_matched_inter_rerank10_v1"
IDS = range(80, 120)
JOB = re.compile(r"\d+(?:\[\d*\])?\.[\w.-]+")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot() -> str:
    """Preserve every current Python/PBS source dependency before the first job."""
    target = OUT / "source_snapshot"
    if not target.exists():
        target.mkdir(parents=True)
        files = list(CODE.glob("*.py")) + list(CODE.glob("*.pbs")) + [CODE / "protocol.json", ROOT / "hpc/submission.py"]
        for name in ("ae40_matched_inter_direction_v1", "ae40_matched_inter_direction_expand30_v1",
                     "ae40_matched_inter_dose_v1", "mini_temperature200_ae40_node_joint10",
                     "mini_temperature200_ae40_node_fixedk40", "mini_temperature200_ae40_node_geometry",
                     "mini_temperature200_ae40_node_geometry_larger",
                     "mini_temperature200_ae40_node_geometry_fixed_boundary_v2",
                     "mini_temperature200_frames500", "mini_temperature200_rc40_early"):
            files.extend((ROOT / "hpc/experiments" / name).glob("*.py"))
        files.extend((ROOT / "src/lss").rglob("*.py"))
        files.extend((ROOT / "tools/analysis").glob("*.py"))
        hashes = {}
        for source in sorted(set(files)):
            relative = source.relative_to(ROOT)
            saved = target / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, saved)
            hashes[str(relative)] = sha(source)
        write(target / "hashes.json", hashes)
    hashes = json.loads((target / "hashes.json").read_text())
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected or sha(target / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    return sha(target / "hashes.json")


def submit(state: dict, key: str, name: str, args: list[str]) -> str:
    if key in state["jobs"]:
        return state["jobs"][key]
    if any(item["key"] == key for item in state["attempts"]):
        raise RuntimeError(f"Ambiguous prior submission for {key}; reconcile PBS before continuing")
    item = {"key": key, "name": name, "arguments": args, "status": "attempting", "started_at_unix": time.time()}
    state["attempts"].append(item)
    write(OUT / "job_ledger.json", state)
    try:
        job = submit_qsub(["-N", name, *args], host="zeus", timeout=120)
    except Exception as error:
        item.update(status="ambiguous_after_attempt", error=f"{type(error).__name__}: {error}")
        write(OUT / "job_ledger.json", state)
        raise
    if not JOB.fullmatch(job):
        raise ValueError(f"Invalid accepted PBS ID: {job}")
    item.update(status="accepted", job_id=job)
    state["jobs"][key] = job
    write(OUT / "job_ledger.json", state)
    print(key, job, flush=True)
    return job


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage-only", action="store_true")
    mode.add_argument("--downstream", action="store_true")
    args = parser.parse_args()
    protocol_path = CODE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["study"] != "ae40_matched_inter_rerank10_v1" or \
       protocol["cohort"]["ids_first"] != 80 or protocol["cohort"]["ids_last"] != 119:
        raise ValueError("Iterative protocol/cohort changed")
    review_path = OUT / "primary_review.json"
    if args.downstream:
        review = json.loads(review_path.read_text())
        if review.get("status") != "approved" or review.get("protocol_sha256") != sha(protocol_path):
            raise ValueError("Primary review receipt does not match protocol")
    source_hash = snapshot()
    dependency_path = OUT / "parent_dependency.json"
    dependency = json.loads(dependency_path.read_text())
    if dependency != {"parent_collector_job_id": "4858338.zeus-master",
                      "parent_iterative_global_freeze_sha256": protocol["parent_iterative_global_freeze_sha256"],
                      "parent_iterative_frozen_designs_sha256": protocol["parent_iterative_frozen_designs_sha256"]}:
        raise ValueError("Parent dependency receipt changed")
    ledger = OUT / "job_ledger.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else {
        "study": protocol["study"], "protocol_sha256": sha(protocol_path),
        "source_snapshot_hashes_sha256": source_hash,
        "parent_dependency_sha256": sha(dependency_path),
        "attempts": [], "jobs": {}}
    if state["study"] != protocol["study"] or state["protocol_sha256"] != sha(protocol_path) or \
       state["source_snapshot_hashes_sha256"] != source_hash or \
       state["parent_dependency_sha256"] != sha(dependency_path):
        raise ValueError("Frozen submission ledger changed")
    write(ledger, state)
    if args.stage_only:
        for index in IDS:
            submit(state, f"stage_{index}", f"arr_s{index}_1103",
                   ["-v", f"INDEX={index}", str(CODE / "prepare.pbs")])
        return
    stages = [state["jobs"].get(f"stage_{index}") for index in IDS]
    if any(job is None for job in stages):
        raise ValueError("All 40 preparation jobs must be recorded before downstream submission")
    for index in IDS:
        receipt = OUT / "stage" / f"network_{index:05d}_receipt.json"
        if not receipt.exists() or json.loads(receipt.read_text()).get("job_id") != state["jobs"][f"stage_{index}"]:
            raise ValueError(f"Preparation receipt absent or wrong PBS ID: {index}")
    for name in ("merge.py", "physical.py", "collect.py", "merge.pbs", "physical.pbs", "collect.pbs"):
        if not (CODE / name).exists():
            raise FileNotFoundError(CODE / name)
    parent = ROOT / "notebooks/results/ae40_matched_inter_iterative_v1"
    if sha(parent / "global_freeze.json") != protocol["parent_iterative_global_freeze_sha256"] or sha(parent / "frozen_designs.json") != protocol["parent_iterative_frozen_designs_sha256"]:
        raise ValueError("Parent frozen study changed")
    state["primary_review_sha256"] = sha(review_path)
    write(ledger, state)
    merge = submit(state, "merge", "arr_merge_1103",
                   ["-W", "depend=afterok:" + ":".join(stages), str(CODE / "merge.pbs")])
    physical = [submit(state, f"physical_{index}", f"arr_p{index}_1103",
                       ["-W", f"depend=afterok:{merge}", "-v", f"INDEX={index}",
                        str(CODE / "physical.pbs")]) for index in IDS]
    submit(state, "collector", "arr_collect_1103",
           ["-W", "depend=afterany:" + ":".join(physical) + ":4858338.zeus-master", str(CODE / "collect.pbs")])


if __name__ == "__main__":
    main()
