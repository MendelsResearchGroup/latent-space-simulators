"""Exact inputs and global-freeze guards for the lower-p dose matrix."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_matched_inter_dose_v1"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
MODEL = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
CAL = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
IDS = tuple(range(80, 120))
DOSES = (.5, 1, 2, 3, 4, 6, 8, 10)
NEW_DOSES = tuple(d for d in DOSES if d != 1)
PARENTS = ("ae40_matched_inter_direction_v1", "ae40_matched_inter_direction_expand30_v1")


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


def parent_for(index: int) -> tuple[str, Path]:
    if index not in IDS:
        raise ValueError(f"Out-of-scope original {index}")
    name = PARENTS[0 if index < 90 else 1]
    return name, ROOT / "notebooks/results" / name


def check_inputs() -> dict:
    protocol = json.loads((CODE / "protocol.json").read_text())
    if protocol["study"] != "ae40_matched_inter_dose_v1" or \
       protocol["cohort"]["ids_first"] != 80 or protocol["cohort"]["ids_last"] != 119 or \
       protocol["edits"]["dose_multipliers"] != list(DOSES) or \
       protocol["matrix"]["logical_conditions"] != 3560 or \
       protocol["model"]["sha256"] != sha(MODEL) or \
       protocol["model"]["recipe_sha256"] != sha(MODEL.parent / "recipe.json") or \
       protocol["data_manifest"]["sha256"] != sha(MANIFEST) or \
       protocol["calibration"]["receipt_sha256"] != sha(CAL / "calibration.json") or \
       protocol["calibration"]["paths_npz_sha256"] != sha(CAL / "calibration_paths.npz") or \
       Path(protocol["verification"]["lammps_wrapper"]) != LMP or \
       Path(protocol["verification"]["lammps_binary"]) != BINARY:
        raise ValueError("Frozen dose protocol or model/source/calibration changed")
    for name, declared in protocol["parents"].items():
        parent = ROOT / "notebooks/results" / name
        recipe = ROOT / "hpc/experiments" / name / "protocol.json"
        parent_frozen = json.loads((parent / "frozen_designs.json").read_text())
        if parent_frozen["lammps_wrapper_sha256"] != sha(LMP) or \
           parent_frozen["lammps_binary_sha256"] != sha(BINARY):
            raise ValueError(f"Prior study {name} used a different LAMMPS executable")
        for key, path in (("protocol_sha256", recipe),
                          ("frozen_designs_sha256", parent / "frozen_designs.json"),
                          ("global_freeze_sha256", parent / "global_freeze.json"),
                          ("physical_completion_sha256", parent / "physical_completion.json"),
                          ("physical_effects_sha256", parent / "physical_effects.csv"),
                          ("baseline_replay_sha256", parent / "baseline_replay.json"),
                          ("audit_sha256", parent / "audit_20261027.json")):
            if sha(path) != declared[key]:
                raise ValueError(f"Prior study {name} changed: {key}")
    return protocol


def verify_snapshot() -> None:
    hashes = json.loads((OUT / "source_snapshot/hashes.json").read_text())
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected or sha(OUT / "source_snapshot" / relative) != expected:
            raise ValueError(f"Source snapshot changed: {relative}")


def verify_freeze(*, check_files: bool = False) -> tuple[dict, dict]:
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    path = OUT / "frozen_designs.json"
    frozen = json.loads(path.read_text())
    if receipt["frozen_designs_sha256"] != sha(path) or \
       receipt["protocol_sha256"] != sha(CODE / "protocol.json") or \
       frozen["protocol_sha256"] != receipt["protocol_sha256"] or \
       len(frozen["conditions"]) != 3560 or \
       len({c["condition_id"] for c in frozen["conditions"]}) != 3560:
        raise ValueError("Incomplete or changed global dose freeze")
    counts = {"reused_baseline": 0, "reused_lambda1": 0, "new_feasible": 0, "new_infeasible": 0}
    for index in IDS:
        selected = [c for c in frozen["conditions"] if c["trajectory_id"] == index]
        if len(selected) != 89 or len([c for c in selected if c["kind"] == "baseline"]) != 1:
            raise ValueError(f"Network {index} has incomplete dose matrix")
        if {(c["dose"], c["kind"], c["trial"]) for c in selected if c["kind"] != "baseline"} != \
           {(dose, kind, trial) for dose in DOSES
            for kind, trial in [("top", -1)] + [("random", j) for j in range(10)]}:
            raise ValueError(f"Network {index} dose/control matrix changed")
        for condition in selected:
            status = condition["status"]
            if status not in counts:
                raise ValueError(f"Unknown frozen status: {status}")
            counts[status] += 1
            if check_files and status == "new_feasible":
                for key in ("network", "script"):
                    if sha(OUT / condition[f"{key}_path"]) != condition[f"{key}_sha256"]:
                        raise ValueError(f"Frozen {key} changed: {condition['condition_id']}")
    if counts["reused_baseline"] != 40 or counts["reused_lambda1"] != 440 or \
       counts["new_feasible"] + counts["new_infeasible"] != 3080 or \
       counts != receipt["status_counts"]:
        raise ValueError("Frozen dose status counts changed")
    return frozen, receipt
