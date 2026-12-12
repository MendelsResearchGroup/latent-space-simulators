"""Submit the isolated certified-geometry zero-K continuation chain."""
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
OUT = ROOT / "notebooks/results/ae40_coordinate_joint_zero_fast_v1"
IDS = (85,107,115)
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
        files = list(CODE.glob("*.py")) + list(CODE.glob("*.pbs")) + [CODE / "protocol.json", CODE / "REVIEW.md", ROOT / "hpc/submission.py"]
        for name in ("ae40_coordinate_joint_v1", "ae40_autonomous_within_joint_v1", "ae40_highp_autonomous_exhaust_v1", "ae40_highp_autonomous_vs_observed_v1",
                     "ae40_highp_obs1_vs5_v1", "ae40_highp_autonomous_coordinate_more_v1", "ae40_highp_autonomous_coordinate_v1", "ae40_highp_coordinate_continue_v1",
                     "ae40_matched_inter_exhaust_v1", "ae40_matched_inter_rerank10_v1",
                     "ae40_matched_inter_direction_v1", "ae40_matched_inter_direction_expand30_v1",
                     "ae40_matched_inter_dose_v1", "mini_temperature200_ae40_node_joint10",
                     "mini_temperature200_ae40_node_fixedk40", "mini_temperature200_ae40_node_geometry",
                     "mini_temperature200_ae40_node_geometry_larger",
                     "mini_temperature200_ae40_node_geometry_fixed_boundary_v2",
                     "mini_temperature200_frames500", "mini_temperature200_rc40_early",
                     "ae40_coordinate_joint_zero_v1"):
            files.extend((ROOT / "hpc/experiments" / name).glob("*.py"))
        files.extend((ROOT / "src/lss").rglob("*.py"))
        files.extend(path for path in (ROOT / "tools/analysis").glob("*.py")
                     if path.name != "plot_ae40_highp_coordinate_references.py")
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
    mode.add_argument("--snapshot-only", action="store_true")
    mode.add_argument("--stage-only", action="store_true")
    mode.add_argument("--downstream", action="store_true")
    args = parser.parse_args()
    protocol_path = CODE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["study"] != "ae40_coordinate_joint_zero_fast_v1" or protocol["ids"] != list(IDS) or \
       protocol["arms"] != ["node_then_K_zero_fast"] or protocol['endpoints']!=['sweep300','sweep360']:
        raise ValueError("Study protocol/cohort changed")
    parent=ROOT/"notebooks/results/ae40_coordinate_joint_zero_v1"
    if sha(parent/'job_ledger.json')!=protocol['parent_job_ledger_sha256']:
        raise ValueError('Parent job ledger changed')
    for index,expected in protocol['completed_parent_stage_sha256'].items():
        if sha(parent/'stage'/f'network_{int(index):05d}_node_then_K_zero.json')!=expected:
            raise ValueError(f'Completed parent stage changed: {index}')
    for key,path in (("absolute_k_route_sha256",ROOT/"hpc/experiments/ae40_coordinate_joint_zero_v1/route.py"),
                     ("zero_exporter_sha256",ROOT/"hpc/experiments/ae40_coordinate_joint_zero_v1/export_design.py"),
                     ("joint_optimizer_sha256",ROOT/"hpc/experiments/ae40_coordinate_joint_v1/prepare.py"),
                     ("incremental_checker_sha256",ROOT/"src/lss/engineering/incremental_geometry.py"),
                     ("incremental_audit_result_sha256",ROOT/"notebooks/results/geometry_speed_audit_v3/benchmark_retry1.json")):
        if sha(path)!=protocol[key]:raise ValueError(f'Pinned source changed: {key}')
    source_hash=snapshot()
    print('source_snapshot_hashes_sha256',source_hash,flush=True)
    if args.snapshot_only:return
    review_path=OUT/'primary_review.json'
    review=json.loads(review_path.read_text())
    if review.get('status')!='approved' or review.get('protocol_sha256')!=sha(protocol_path) or \
       review.get('source_snapshot_hashes_sha256')!=source_hash:
        raise ValueError('Primary review receipt mismatch')
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text()) if ledger.exists() else {
        'study':protocol['study'],'protocol_sha256':sha(protocol_path),
        'source_snapshot_hashes_sha256':source_hash,'primary_review_sha256':sha(review_path),
        'attempts':[],'jobs':{}}
    if state['study']!=protocol['study'] or state['protocol_sha256']!=sha(protocol_path) or \
       state['source_snapshot_hashes_sha256']!=source_hash or state['primary_review_sha256']!=sha(review_path):
        raise ValueError('Frozen submission ledger changed')
    write(ledger,state)
    if args.stage_only:
        freeze=submit(state,'freeze_parent','aczf_freeze',
            ['-W','depend=afterok:'+protocol['parent_stage_jobs']['107'],str(CODE/'freeze_parent.pbs')])
        for index in IDS:
            submit(state,f'stage_{index}_node_then_K_zero_fast',f'aczf_s{index}',
                ['-W',f'depend=afterok:{freeze}','-v',f'INDEX={index},ARM=node_then_K_zero_fast',str(CODE/'prepare.pbs')])
        return
    stages=[state['jobs'].get(f'stage_{index}_node_then_K_zero_fast') for index in IDS]
    if any(job is None for job in stages):raise ValueError('All three stage jobs must be submitted first')
    merge=submit(state,'merge','aczf_merge',
        ['-W','depend=afterok:'+':'.join(stages),str(CODE/'merge.pbs')])
    physical=[submit(state,f'physical_{index}',f'aczf_p{index}',
        ['-W',f'depend=afterok:{merge}','-v',f'INDEX={index}',str(CODE/'physical.pbs')]) for index in IDS]
    submit(state,'collector','aczf_collect',
        ['-W','depend=afterany:'+':'.join(physical),str(CODE/'collect.pbs')])

if __name__ == '__main__':main()
