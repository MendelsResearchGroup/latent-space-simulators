"""Run the frozen local-path physical matrix with a baseline compatibility gate."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
OUT = ROOT / "notebooks/results/mini_temperature200_local_path"
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
spec = importlib.util.spec_from_file_location("frozen_weak_physical", PARENT/"code_snapshot/run_physical.py")
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)

STEPS = np.arange(0, 50001, 200, dtype=np.int64)
PREFIX = slice(0, 201)
CONTINUATION = slice(200, 251)


def read_dump(path: Path, frame_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the declared LAMMPS custom dump in atom-ID order, including velocity."""
    lines = path.read_text().splitlines()
    positions, velocities, boxes, steps = [], [], [], []
    offset = 0
    while offset < len(lines):
        if lines[offset] != "ITEM: TIMESTEP":
            raise ValueError(f"Unexpected LAMMPS dump record at line {offset+1}")
        step = int(lines[offset+1])
        if lines[offset+2] != "ITEM: NUMBER OF ATOMS":
            raise ValueError("LAMMPS dump atom-count header changed")
        count = int(lines[offset+3])
        if not lines[offset+4].startswith("ITEM: BOX BOUNDS"):
            raise ValueError("LAMMPS dump box header changed")
        box = [float(lines[offset+5].split()[0]), float(lines[offset+5].split()[1]),
               float(lines[offset+6].split()[0]), float(lines[offset+6].split()[1])]
        columns = lines[offset+8].split()
        if columns[:2] != ["ITEM:", "ATOMS"]:
            raise ValueError("LAMMPS dump atom header changed")
        col = {name: i for i, name in enumerate(columns[2:])}
        required = ("id", "x", "y", "vx", "vy")
        if not all(name in col for name in required):
            raise ValueError("LAMMPS dump lacks ID, position or velocity")
        xyz = np.full((count, 2), np.nan, dtype=float)
        vel = np.full((count, 2), np.nan, dtype=float)
        seen = np.zeros(count, dtype=bool)
        for line in lines[offset+9:offset+9+count]:
            fields = line.split()
            atom = int(fields[col["id"]])-1
            if atom < 0 or atom >= count or seen[atom]:
                raise ValueError("Invalid or duplicate LAMMPS atom ID")
            seen[atom] = True
            xyz[atom] = [float(fields[col["x"]]), float(fields[col["y"]])]
            vel[atom] = [float(fields[col["vx"]]), float(fields[col["vy"]])]
        if not seen.all() or not np.isfinite(xyz).all() or not np.isfinite(vel).all() or \
           not np.isfinite(box).all():
            raise ValueError("Missing/nonfinite LAMMPS frame values")
        steps.append(step)
        positions.append(xyz)
        velocities.append(vel)
        boxes.append(box)
        offset += 9+count
    if len(steps) != frame_count or not np.array_equal(steps, np.arange(frame_count)*200):
        raise ValueError("LAMMPS dump frame count or cadence changed")
    positions = np.stack(positions)
    velocities = np.stack(velocities)
    boxes = np.asarray(boxes, dtype=float)
    if positions.shape != (frame_count, 140, 2) or velocities.shape != positions.shape or \
       boxes.shape != (frame_count, 4):
        raise ValueError("LAMMPS atom count or array shape changed")
    return positions, velocities, boxes, np.asarray(steps, dtype=np.int64)


def prefix_check(positions: np.ndarray, velocities: np.ndarray, boxes: np.ndarray,
                 reference: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                 tolerance: float) -> dict:
    ref_pos, ref_vel, ref_box, ref_steps = reference
    if not np.array_equal(ref_steps[PREFIX], STEPS[PREFIX]):
        raise ValueError("Reference prefix cadence changed")
    errors = dict(prefix_position_max_abs=float(np.max(np.abs(positions[PREFIX]-ref_pos[PREFIX]))),
                  prefix_velocity_max_abs=float(np.max(np.abs(velocities[PREFIX]-ref_vel[PREFIX]))),
                  prefix_box_max_abs=float(np.max(np.abs(boxes[PREFIX]-ref_box[PREFIX]))))
    return dict(**errors, prefix_tolerance=tolerance,
                prefix_valid=all(value <= tolerance for value in errors.values()))


def preflight(out: Path) -> tuple[dict, dict]:
    protocol_path, frozen_path, manifest_path = (out/name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
        (protocol_path, frozen_path, manifest_path))
    if protocol["status"] != "declared_before_design_preparation_or_new_physics" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != physical.sha(protocol_path) or \
       frozen["source_manifest_sha256"] != physical.sha(manifest_path) or \
       frozen["selection_sha256"] != physical.sha(out/"selection.json"):
        raise ValueError("Local path protocol, inputs and selection are not frozen")
    if manifest["protocol_sha256"] != physical.sha(protocol_path) or \
       FROZEN_SRC != (out/manifest["snapshot_root"]/"src").resolve():
        raise ValueError("Frozen local source identity changed")
    for row in manifest["files"]:
        if physical.sha(out/manifest["snapshot_root"]/row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen local source changed: {row['path']}")
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    if manifest["parent_source_manifest_sha256"] != physical.sha(PARENT/"source_manifest.json") or \
       physical.sha(PARENT/"code_snapshot/run_physical.py") != next(
           row["sha256"] for row in parent_manifest["files"] if row["path"] == "run_physical.py"):
        raise ValueError("Frozen parent physical geometry/parser changed")
    if manifest["data_manifest_sha256"] != physical.sha(physical.DATA_MANIFEST) or \
       manifest["lammps_wrapper_sha256"] != physical.sha(physical.LMP) or \
       manifest["lammps_binary_sha256"] != physical.sha(physical.BINARY):
        raise ValueError("Frozen data or LAMMPS runtime changed")
    for name, entry in protocol["inputs"].items():
        if physical.sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Declared {name} changed")
    if len(frozen["designs"]) != protocol["physics"]["unique_conditions_total"] or \
       len(frozen["designs"]) != 85:
        raise ValueError("Local path physical matrix count changed")
    ids = [row["design_id"] for row in frozen["designs"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate local path design ID")
    baseline = [row for row in frozen["designs"] if row["arm"] == "baseline"]
    if len(baseline) != 1 or baseline[0]["changes"] or \
       baseline[0]["amplitude"] != "baseline" or baseline[0]["orientation"] != "baseline":
        raise ValueError("Local path baseline identity changed")
    for design in frozen["designs"]:
        if design["network_sha256"] != protocol["inputs"]["original_network"]["sha256"]:
            raise ValueError(f"Local prefix network differs from original: {design['design_id']}")
        for kind in ("network", "script"):
            if physical.sha(out/design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen local {kind} changed: {design['design_id']}")
    for amplitude in ("small", "large"):
        for orientation in ("forward", "reverse"):
            group = [row for row in frozen["designs"] if row["amplitude"] == amplitude
                     and row["orientation"] == orientation]
            if len(group) != 21 or sum(row["arm"] == "target" for row in group) != 1 or \
               sorted(row["trial"] for row in group if row["arm"] == "random") != list(range(20)):
                raise ValueError(f"Local arm matrix changed: {amplitude}/{orientation}")
    if (out/"runs").exists():
        raise FileExistsError("Local path physical runs already exist")
    return protocol, frozen


def run_one(out: Path, design: dict, geometry: tuple,
            reference: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> dict:
    did = design["design_id"]
    directory = out/"runs"/did
    directory.mkdir()
    baseline = design["arm"] == "baseline"
    result = dict(design_id=did, arm=design["arm"], amplitude=design["amplitude"],
        orientation=design["orientation"], trial=design["trial"],
        status="failed", valid=False, error=None, job_id=os.environ.get("PBS_JOBID"),
        network_sha256=design["network_sha256"], script_sha256=design["script_sha256"],
        started_at_unix=time.time())
    try:
        for kind, destination in (("network", "network.lmp"), ("script", "in.compression")):
            shutil.copyfile(out/design[f"{kind}_path"], directory/destination)
            if physical.sha(directory/destination) != design[f"{kind}_sha256"]:
                raise ValueError(f"Copied frozen {kind} hash mismatch")
        with (directory/"stdout.log").open("w") as stdout, (directory/"stderr.log").open("w") as stderr:
            completed = subprocess.run([str(physical.LMP), "-screen", "none", "-in", "in.compression"],
                cwd=directory, stdout=stdout, stderr=stderr, check=False, timeout=900)
        result["lammps_returncode"] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f"LAMMPS exited {completed.returncode}")
        trajectory = directory/"trajectory.lammpstrj"
        positions, velocities, boxes, steps = read_dump(trajectory, 251)
        np.savez_compressed(directory/"trajectory.npz", positions=positions,
                            velocities=velocities, boxes=boxes, steps=steps)
        result.update(frames_total=251, frames_valid=251,
            trajectory_sha256=physical.sha(trajectory),
            trajectory_npz_sha256=physical.sha(directory/"trajectory.npz"),
            trajectory_path=str((directory/"trajectory.npz").relative_to(out)))
        tolerance = 1e-10 if baseline else 1e-12
        result.update(prefix_check(positions, velocities, boxes, reference, tolerance))
        if baseline:
            result.update(continuation_position_max_abs_vs_prior=float(np.max(
                np.abs(positions[201:251]-reference[0][201:251]))),
                continuation_velocity_max_abs_vs_prior=float(np.max(
                np.abs(velocities[201:251]-reference[1][201:251]))),
                continuation_box_max_abs_vs_prior=float(np.max(
                np.abs(boxes[201:251]-reference[2][201:251]))))
            result.update(physical.audit_geometry(positions, boxes, *geometry))
            result["geometry_evaluation_frames"] = 251
            result.update(axial_box_parity_valid=True, axial_box_max_abs=0.0)
        else:
            # The frozen audit must see frame 0 to retain the original periodic
            # spring-image reference. The common prefix has already passed its
            # baseline geometry check; frames 200..250 are the edited window.
            result.update(physical.audit_geometry(positions, boxes, *geometry))
            result["geometry_evaluation_frames"] = 51
            axial_error = float(np.max(np.abs(boxes[CONTINUATION, :2]-reference[2][CONTINUATION, :2])))
            result.update(axial_box_parity_valid=axial_error <= 1e-10,
                          axial_box_max_abs=axial_error)
        result["valid"] = bool(result["prefix_valid"] and result["geometry_valid"] and
                               result["axial_box_parity_valid"])
        result["status"] = "completed" if result["valid"] else "invalid"
        if not result["valid"]:
            result["error"] = "Prefix, geometry or imposed axial box parity invalid"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log = directory/"log.lammps"
        result["log_tail"] = log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"] = time.time()
    physical.dump(directory/"result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    out = parser.parse_args().output_root.resolve()
    if out != OUT:
        raise ValueError("Unexpected local-path output root")
    torch.set_num_threads(1)
    protocol, frozen = preflight(out)
    designs = frozen["designs"]
    baseline_design = next(row for row in designs if row["arm"] == "baseline")
    geometry = physical.original_geometry(Path(protocol["inputs"]["original_network"]["path"]))
    reference = read_dump(Path(protocol["inputs"]["physical_reference_dump"]["path"]), 500)
    (out/"runs").mkdir()
    physical.dump(out/"run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), protocol_sha256=physical.sha(out/"protocol.json"),
        frozen_designs_sha256=physical.sha(out/"frozen_designs.json"),
        source_manifest_sha256=physical.sha(out/"source_manifest.json"),
        runner_sha256=physical.sha(Path(__file__)),
        parent_physical_runner_sha256=physical.sha(PARENT/"code_snapshot/run_physical.py"),
        lammps_wrapper_sha256=physical.sha(physical.LMP),
        lammps_binary_sha256=physical.sha(physical.BINARY),
        declared_input_sha256={name: entry["sha256"] for name, entry in protocol["inputs"].items()},
        planned_design_ids=[row["design_id"] for row in designs],
        planned_design_input_sha256={row["design_id"]: dict(
            network=row["network_sha256"], script=row["script_sha256"]) for row in designs},
        max_workers=4))
    baseline = run_one(out, baseline_design, geometry, reference)
    rows = [baseline]
    pd.DataFrame(rows).to_csv(out/"design_progress.csv", index=False)
    print(baseline["design_id"], baseline["status"], flush=True)
    if not baseline["valid"]:
        physical.dump(out/"run_complete.json", dict(job_id=os.environ.get("PBS_JOBID"),
            finished_at_unix=time.time(), status="baseline_compatibility_failed",
            designs_run=1, designs_planned=len(designs), baseline_result_sha256=physical.sha(
                out/"runs"/baseline["design_id"]/"result.json")))
        raise RuntimeError(f"Baseline compatibility gate failed: {baseline['error']}")
    with np.load(out/"runs"/baseline_design["design_id"]/"trajectory.npz") as replay:
        common = (replay["positions"].copy(), replay["velocities"].copy(),
                  replay["boxes"].copy(), replay["steps"].copy())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_one, out, design, geometry, common): design["design_id"]
                   for design in designs if design["arm"] != "baseline"}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                did = futures[future]
                row = dict(design_id=did, status="failed", valid=False,
                           error=f"Uncaught {type(error).__name__}: {error}")
                directory = out/"runs"/did
                directory.mkdir(exist_ok=True)
                physical.dump(directory/"result.json", row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"design_progress.csv", index=False)
            print(row["design_id"], row["status"], flush=True)
    physical.dump(out/"run_complete.json", dict(job_id=os.environ.get("PBS_JOBID"),
        finished_at_unix=time.time(), status="completed", designs_run=len(rows),
        designs_planned=len(designs), designs_valid=sum(bool(row["valid"]) for row in rows),
        designs_invalid=sum(not row["valid"] for row in rows)))


if __name__ == "__main__":
    main()
