"""Frozen matrix and source checks for matched inter-direction engineering."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
MODEL = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
IDS = tuple(range(80, 90))
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_source_snapshot() -> None:
    manifest = json.loads((OUT / "source_snapshot" / "hashes.json").read_text())
    for relative, expected in manifest.items():
        source = ROOT / relative
        preserved = OUT / "source_snapshot" / relative
        if sha(source) != expected or sha(preserved) != expected:
            raise ValueError(f"Production source changed: {relative}")


def verify_protocol_sources() -> None:
    protocol = json.loads((CODE / "protocol.json").read_text())
    if protocol["model"]["checkpoint_sha256"] != sha(MODEL) or \
       protocol["model"]["recipe_sha256"] != sha(MODEL.parent / "recipe.json") or \
       protocol["data"]["manifest_sha256"] != sha(MANIFEST):
        raise ValueError("Protocol model/recipe/source manifest hashes changed")


def guard(stage: str, index: int | None = None) -> None:
    verify_source_snapshot()
    verify_protocol_sources()
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    jobs = ledger["jobs"]
    current = os.environ.get("PBS_JOBID")
    expected_key = ("rank_80_84" if stage == "rank" and os.environ.get("BATCH") == "80:81:82:83:84" else
                    "rank_85_89" if stage == "rank" and os.environ.get("BATCH") == "85:86:87:88:89" else
                    f"physical_{index}" if stage == "physical" else stage)
    if current and expected_key in jobs and current != jobs[expected_key]:
        raise ValueError(f"Current {stage} job ID differs from accepted submission")
    if stage == "calibration" or stage == "collector":
        return
    if stage == "rank":
        if expected_key not in ("rank_80_84", "rank_85_89"):
            raise ValueError("Unexpected ranking batch")
        calibration = json.loads((OUT / "calibration.json").read_text())
        if calibration["job_id"] != jobs["calibration"] or \
           calibration["calibration_paths_npz_sha256"] != sha(OUT / "calibration_paths.npz"):
            raise ValueError("Calibration parent has no successful matching receipt")
        return
    if stage == "prepare":
        for target in IDS:
            selection = json.loads((OUT / "stage1" / f"network_{target:05d}" / "selection.json").read_text())
            rank_key = "rank_80_84" if target <= 84 else "rank_85_89"
            if selection["job_id"] != jobs[rank_key] or \
               selection["calibration_sha256"] != sha(OUT / "calibration.json") or \
               selection["node_gradients_sha256"] != sha(OUT / "stage1" / f"network_{target:05d}" / "node_gradients.csv"):
                raise ValueError(f"Ranking parent {target} has no successful matching receipt")
        return
    if stage == "physical":
        frozen, receipt = verify_freeze()
        if receipt["job_id"] != jobs["prepare"]:
            raise ValueError("Global freeze parent has no successful matching receipt")
        return
    raise ValueError(f"Unknown stage guard {stage}")


def verify_freeze(*, allow_failed: bool = False):
    """Every network must have 23 frozen designs or one declared freeze failure."""
    frozen_path = OUT / "frozen_designs.json"
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    if receipt["frozen_designs_sha256"] != sha(frozen_path):
        raise ValueError("Global freeze receipt does not match design manifest")
    frozen = json.loads(frozen_path.read_text())
    protocol = CODE / "protocol.json"
    if frozen["protocol_sha256"] != sha(protocol) or receipt["protocol_sha256"] != sha(protocol):
        raise ValueError("Frozen protocol changed")
    if frozen["model_sha256"] != sha(MODEL):
        raise ValueError("Frozen AE changed")
    if frozen["calibration_sha256"] != sha(OUT / "calibration.json") or \
       frozen["calibration_paths_sha256"] != sha(OUT / "calibration_paths.npz") or \
       frozen["calibration_csv_sha256"] != sha(OUT / "calibration_paths.csv"):
        raise ValueError("Frozen calibration changed")
    if frozen["lammps_wrapper_sha256"] != sha(LMP) or frozen["lammps_binary_sha256"] != sha(BINARY):
        raise ValueError("Frozen simulator binary changed")
    networks = frozen["networks"]
    if set(networks) != {str(i) for i in IDS}:
        raise ValueError("Incomplete ten-network freeze")
    designs = frozen["designs"]
    if len({d["design_id"] for d in designs}) != len(designs):
        raise ValueError("Repeated frozen design ID")
    for index in IDS:
        entry = networks[str(index)]
        selected = [d for d in designs if d["trajectory_id"] == index]
        if entry["status"] == "frozen":
            if len(selected) != 23:
                raise ValueError(f"Network {index} lacks 23 declared designs")
            if len([d for d in selected if d["kind"] == "baseline"]) != 1:
                raise ValueError(f"Network {index} lacks one baseline")
            if {(d["kind"], d["trial"], d["polarity"]) for d in selected} != \
               {("baseline", -1, 0)} | {(kind, trial, sign)
                 for kind, trial in [("top", -1)] + [("random", j) for j in range(10)]
                 for sign in (-1, 1)}:
                raise ValueError(f"Network {index} has incorrect design matrix")
        elif entry["status"] == "freeze_failed":
            if selected or not entry["failure"]:
                raise ValueError(f"Invalid freeze failure entry {index}")
        else:
            raise ValueError(f"Unknown network freeze status {index}")
    for design in designs:
        for key in ("network", "script"):
            if sha(OUT / design[f"{key}_path"]) != design[f"{key}_sha256"]:
                raise ValueError(f"Frozen {key} changed: {design['design_id']}")
    if receipt["designs_total"] != len(designs) or receipt["networks_total"] != 10:
        raise ValueError("Global freeze count mismatch")
    if not allow_failed and (receipt["networks_failed"] or len(designs) != 230):
        raise ValueError("A required design failed global freeze; all physical verification is blocked")
    return frozen, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard", required=True, choices=("calibration", "rank", "prepare", "physical", "collector"))
    options = parser.parse_args()
    guard(options.guard, int(os.environ["INDEX"]) if options.guard == "physical" else None)
