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
OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_expand30_v1"
CAL_OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
MODEL = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
IDS = tuple(range(90, 120))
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
    calibration = protocol["frozen_calibration"]
    for key, name in (("receipt_sha256", "calibration.json"),
                      ("paths_npz_sha256", "calibration_paths.npz"),
                      ("paths_csv_sha256", "calibration_paths.csv")):
        if sha(CAL_OUT / name) != calibration[key]:
            raise ValueError(f"Frozen prior calibration changed: {name}")
    if sha(ROOT / "hpc/experiments/ae40_matched_inter_direction_v1/protocol.json") != \
       calibration["prior_protocol_sha256"]:
        raise ValueError("Original calibration protocol changed")


def guard(stage: str, index: int | None = None) -> None:
    verify_source_snapshot()
    verify_protocol_sources()
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    jobs = ledger["jobs"]
    current = os.environ.get("PBS_JOBID")
    expected_key = (f"rank_{os.environ['BATCH'].replace(':', '_')}" if stage == "rank" else
                    f"physical_{index}" if stage == "physical" else stage)
    if current and (expected_key not in jobs or current != jobs[expected_key]):
        raise ValueError(f"Current {stage} job ID differs from accepted submission")
    if stage == "collector":
        return
    if stage == "rank":
        batch = [int(value) for value in os.environ["BATCH"].split(":")]
        if len(batch) != 5 or batch != list(range(batch[0], batch[0] + 5)) or \
           batch[0] not in range(90, 120, 5):
            raise ValueError("Unexpected ranking batch")
        verify_protocol_sources()
        return
    if stage == "prepare":
        for target in IDS:
            selection = json.loads((OUT / "stage1" / f"network_{target:05d}" / "selection.json").read_text())
            rank_key = "rank_" + "_".join(str(value) for value in range(90 + 5 * ((target - 90) // 5),
                                                                          95 + 5 * ((target - 90) // 5)))
            if selection["job_id"] != jobs[rank_key] or \
               selection["calibration_sha256"] != sha(CAL_OUT / "calibration.json") or \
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
    if frozen["calibration_sha256"] != sha(CAL_OUT / "calibration.json") or \
       frozen["calibration_paths_sha256"] != sha(CAL_OUT / "calibration_paths.npz") or \
       frozen["calibration_csv_sha256"] != sha(CAL_OUT / "calibration_paths.csv"):
        raise ValueError("Frozen calibration changed")
    if frozen["lammps_wrapper_sha256"] != sha(LMP) or frozen["lammps_binary_sha256"] != sha(BINARY):
        raise ValueError("Frozen simulator binary changed")
    networks = frozen["networks"]
    if set(networks) != {str(i) for i in IDS}:
        raise ValueError("Incomplete thirty-network freeze")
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
    if receipt["designs_total"] != len(designs) or receipt["networks_total"] != 30:
        raise ValueError("Global freeze count mismatch")
    if not allow_failed and (receipt["networks_failed"] or len(designs) != 690):
        raise ValueError("A required design failed global freeze; all physical verification is blocked")
    return frozen, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard", required=True, choices=("rank", "prepare", "physical", "collector"))
    options = parser.parse_args()
    guard(options.guard, int(os.environ["INDEX"]) if options.guard == "physical" else None)
