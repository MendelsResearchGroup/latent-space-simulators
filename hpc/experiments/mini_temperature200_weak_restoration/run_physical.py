"""Run and score the frozen weak-spring restoration matrix once."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"]).resolve()
sys.path.insert(0, str(FROZEN_SRC))
from auxetic.thermal import read_lammps_dump
from graph_utils import calc_p_ratio_rollout_sides, directional_side_indices_from_box
from graph_utils.box import Box
from lss.engineering.planarity import PlanarConstraints

DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
IDS = (100, 119, 86)
STEPS = list(range(0, 100000, 200))
FIT = np.arange(30, 500)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def original_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text().splitlines()

    def section(name: str) -> list[list[str]]:
        start = next(i for i, line in enumerate(lines)
                     if line.strip().split(" #")[0] == name)
        rows = []
        for line in lines[start + 1:]:
            fields = line.split("#")[0].split()
            if not fields:
                if rows:
                    break
                continue
            rows.append(fields)
        return rows

    atoms, bonds = section("Atoms"), section("Bonds")
    xy = np.full((len(atoms), 2), np.nan)
    for fields in atoms:
        xy[int(fields[0]) - 1] = [float(fields[4]), float(fields[5])]
    edges = np.asarray([(int(fields[2]) - 1, int(fields[3]) - 1)
                        for fields in bonds], dtype=int).T
    if not np.isfinite(xy).all() or edges.shape[0] != 2 or not len(bonds):
        raise ValueError("Invalid frozen planar network")
    if np.any(edges < 0) or np.any(edges >= len(xy)):
        raise ValueError("Frozen bond endpoint outside atom table")
    return xy, edges


def graph(position: np.ndarray, bounds: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(x=torch.as_tensor(position, dtype=torch.float64),
                           box=Box(*map(float, bounds), -0.1, 0.1))


def score(positions: np.ndarray, boxes: np.ndarray, sides: dict) -> tuple[dict, pd.DataFrame]:
    if len(positions) != 500 or boxes.shape != (500, 4):
        raise ValueError("Expected 500 positions and four planar box bounds per frame")
    if not np.isfinite(positions).all() or not np.isfinite(boxes).all():
        raise ValueError("Nonfinite trajectory")
    left = positions[:, sides["left"], 0].mean(1)
    right = positions[:, sides["right"], 0].mean(1)
    bottom = positions[:, sides["bottom"], 1].mean(1)
    top = positions[:, sides["top"], 1].mean(1)
    width, height = right - left, top - bottom
    lx, ly = boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 2]
    if min(abs(width[0]), abs(height[0]), abs(lx[0]), abs(ly[0])) <= 1e-12:
        raise ValueError("Degenerate reference dimensions")
    boundary_x, boundary_y = (width-width[0])/width[0], (height-height[0])/height[0]
    box_x, box_y = (lx-lx[0])/lx[0], (ly-ly[0])/ly[0]

    def fitted(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        slope_x = float(np.polyfit(FIT, x[FIT], 1)[0])
        slope_y = float(np.polyfit(FIT, y[FIT], 1)[0])
        if abs(slope_x) <= 1e-12:
            raise ValueError("Undefined axial fitted strain slope")
        return -slope_y/slope_x, slope_x, slope_y

    primary, bx, by = fitted(boundary_x, boundary_y)
    box_fit, box_bx, box_by = fitted(box_x, box_y)
    endpoint = float(calc_p_ratio_rollout_sides(
        [graph(positions[0], boxes[0]), graph(positions[-1], boxes[-1])], side_idx=sides))
    if not all(math.isfinite(x) for x in (primary, box_fit, endpoint)):
        raise ValueError("Nonfinite physical response")
    dx, dy = float(width[-1]-width[0]), float(height[-1]-height[0])
    branch = "minus_dy_over_dx" if abs(dy) < abs(dx) else "minus_dx_over_dy"
    metrics = dict(p_boundary_fit_30_499=primary, p_box_fit_30_499=box_fit,
                   p_boundary_endpoint_499=endpoint, endpoint_branch=branch,
                   boundary_fit_slope_x=bx, boundary_fit_slope_y=by,
                   box_fit_slope_x=box_bx, box_fit_slope_y=box_by,
                   frames_valid=500, frames_total=500,
                   boundary_fit_valid_frames=470, boundary_fit_total_frames=470,
                   box_fit_valid_frames=470, box_fit_total_frames=470)
    curve = pd.DataFrame(dict(frame=np.arange(500), md_step=STEPS,
                              boundary_width=width, boundary_height=height,
                              boundary_epsilon_x=boundary_x, boundary_epsilon_y=boundary_y,
                              box_lx=lx, box_ly=ly, box_epsilon_x=box_x, box_epsilon_y=box_y))
    return metrics, curve


def audit_geometry(positions: np.ndarray, boxes: np.ndarray,
                   initial_xy: np.ndarray, edges: np.ndarray) -> dict:
    initial_box = np.array([boxes[0, 1]-boxes[0, 0], boxes[0, 3]-boxes[0, 2]])
    planar = PlanarConstraints(initial_xy, edges, initial_box, .05)
    failures = []
    for frame, (position, bounds) in enumerate(zip(positions, boxes)):
        box = np.array([bounds[1]-bounds[0], bounds[3]-bounds[2]])
        planar.box = box
        planar.shifts = np.asarray(list(product((-1, 0, 1), repeat=2))) * box
        winding = np.round((position[planar.edges[:, 1]]-
                            position[planar.edges[:, 0]])/box)
        changed = int(np.any(winding != planar.images, axis=1).sum())
        if changed:
            failures.append(dict(frame=frame, kind="periodic_edge_winding_changed", count=changed))
        bad = planar.violating_pairs(position, enforce_clearance=False)
        if len(bad):
            failures.append(dict(frame=frame, kind="spring_crossing_or_overlap", count=len(bad)))
    return dict(geometry_valid=not failures, geometry_frames_checked=len(positions),
                geometry_failure_count=len(failures),
                geometry_first_failure=failures[0] if failures else None)


def preflight(out: Path) -> tuple[dict, dict, dict[int, dict]]:
    protocol_path, frozen_path = out/"protocol.json", out/"frozen_designs.json"
    protocol, frozen = json.loads(protocol_path.read_text()), json.loads(frozen_path.read_text())
    if frozen["status"] != "frozen_before_lammps" or frozen["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Physical protocol/designs were not frozen together")
    arm_count = len(protocol["intervention"]["rankings"])
    expected_conditions = len(IDS) * (1 + arm_count + protocol["controls"]["count_per_network"])
    if tuple(protocol["cohort"]["ids"]) != IDS or len(frozen["conditions"]) != expected_conditions:
        raise ValueError("Frozen cohort or matrix count changed")
    if len(frozen["designs"]) > expected_conditions or len(frozen["designs"]) < 3:
        raise ValueError("Invalid deduplicated physical design count")
    if frozen["selection_sha256"] != sha(out/"selection.json"):
        raise ValueError("Frozen model-only selection changed")
    if frozen["source_manifest_sha256"] != sha(out/"source_manifest.json"):
        raise ValueError("Frozen source manifest changed")
    source_manifest = json.loads((out/"source_manifest.json").read_text())
    if source_manifest["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Frozen source manifest protocol changed")
    if source_manifest["originals"] != frozen["originals"]:
        raise ValueError("Frozen original identities differ between manifests")
    if FROZEN_SRC != (out/source_manifest["snapshot_root"]/"src").resolve():
        raise ValueError("Frozen source import path differs from manifest")
    for entry in source_manifest["files"]:
        if sha(out/source_manifest["snapshot_root"]/entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen source file changed: {entry['path']}")
    if sha(DATA_MANIFEST) != source_manifest["data_manifest_sha256"]:
        raise ValueError("Cached source manifest changed")
    for name, model in protocol["models"].items():
        if sha(ROOT/model["checkpoint"]) != model["sha256"]:
            raise ValueError("Frozen ranking checkpoint changed")
        if source_manifest["model_sha256"][name] != model["sha256"]:
            raise ValueError("Frozen ranking checkpoint manifest differs")
    if sha(LMP) != source_manifest["lammps_wrapper_sha256"] or sha(BINARY) != source_manifest["lammps_binary_sha256"]:
        raise ValueError("Frozen LAMMPS runtime changed")
    records = json.loads(DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    originals = {int(row["trajectory_id"]): row for row in frozen["originals"]}
    if set(originals) != set(IDS):
        raise ValueError("Frozen original network IDs changed")
    for index, row in originals.items():
        record = records[index]
        for kind in ("network", "script"):
            if sha(Path(row[f"original_{kind}_path"])) != row[f"original_{kind}_sha256"]:
                raise ValueError(f"Original {kind} changed: {index}")
        if sha(Path(record["trajectory_path"])) != row["original_trajectory_sha256"]:
            raise ValueError(f"Original cached trajectory changed: {index}")
        if record["trajectory_sha256"] != row["original_trajectory_sha256"]:
            raise ValueError(f"Original cached trajectory manifest mismatch: {index}")
    design_ids = set()
    for design in frozen["designs"]:
        did = design["design_id"]
        if did in design_ids or int(design["trajectory_id"]) not in originals or design["source"] != "stiffness_low":
            raise ValueError("Duplicate/invalid frozen design identity")
        design_ids.add(did)
        for name in ("network", "script"):
            if sha(out/design[f"{name}_path"]) != design[f"{name}_sha256"]:
                raise ValueError(f"Frozen {name} changed: {did}")
    for condition in frozen["conditions"]:
        if condition["design_id"] not in design_ids or int(condition["trajectory_id"]) not in originals:
            raise ValueError("Condition references unknown frozen design/network")
    if (out/"runs").exists():
        raise FileExistsError("Physical runs already exist")
    return protocol, frozen, originals


def run_one(out: Path, design: dict, sides: dict, geometry: tuple) -> dict:
    did = design["design_id"]
    directory = out/"runs"/did
    directory.mkdir()
    result = dict(design_id=did, source=design["source"], trajectory_id=design["trajectory_id"],
                  status="failed", valid=False, error=None, job_id=os.environ.get("PBS_JOBID"),
                  started_at_unix=time.time())
    try:
        for name, dest in (("network", "network.lmp"), ("script", "in.compression")):
            shutil.copyfile(out/design[f"{name}_path"], directory/dest)
            if sha(directory/dest) != design[f"{name}_sha256"]:
                raise ValueError(f"Copied frozen {name} hash mismatch")
        with (directory/"stdout.log").open("w") as stdout, (directory/"stderr.log").open("w") as stderr:
            completed = subprocess.run([str(LMP), "-screen", "none", "-in", "in.compression"],
                                       cwd=directory, stdout=stdout, stderr=stderr,
                                       check=False, timeout=900)
        result["lammps_returncode"] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f"LAMMPS exited {completed.returncode}")
        trajectory = directory/"trajectory.lammpstrj"
        frames = read_lammps_dump(trajectory)
        if len(frames) != 500 or [int(frame["step"]) for frame in frames] != STEPS:
            raise ValueError("Physical frame count/cadence differs from 0..99800/200")
        positions = np.stack([frame["positions"] for frame in frames])
        boxes = np.asarray([frame["box"] for frame in frames], dtype=float)
        if positions.ndim != 3 or positions.shape[2] != 2 or positions.shape[1] != len(geometry[0]):
            raise ValueError("Physical atom count differs from frozen network")
        result.update(audit_geometry(positions, boxes, *geometry))
        metrics, curve = score(positions, boxes, sides)
        result.update(metrics)
        curve.to_csv(directory/"curve_0_499.csv", index=False)
        np.savez_compressed(directory/"trajectory_0_499.npz", positions=positions,
                            boxes=boxes, steps=STEPS)
        result.update(status="completed", valid=bool(result["geometry_valid"]),
                      trajectory_sha256=sha(trajectory),
                      curve_sha256=sha(directory/"curve_0_499.csv"),
                      trajectory_npz_sha256=sha(directory/"trajectory_0_499.npz"),
                      curve_path=str((directory/"curve_0_499.csv").relative_to(out)),
                      trajectory_path=str((directory/"trajectory_0_499.npz").relative_to(out)))
        if not result["geometry_valid"]:
            result["error"] = f"Physical geometry invalid: {result['geometry_first_failure']}"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log = directory/"log.lammps"
        result["log_tail"] = log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"] = time.time()
    dump(directory/"result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    out = args.output_root.resolve()
    torch.set_num_threads(1)
    _, frozen, _ = preflight(out)
    records = json.loads(DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    sides = {}
    geometry = {}
    for index in IDS:
        source = torch.load(records[index]["trajectory_path"], map_location="cpu", weights_only=False)
        if len(source) < 500:
            raise ValueError(f"Original trajectory lacks 500 frames: {index}")
        source0 = source[0].clone()
        source0.x = source0.x.double()
        sides[index] = directional_side_indices_from_box(source0, quantile=.10)
        baseline = next(row for row in frozen["conditions"]
                        if int(row["trajectory_id"]) == index and row["arm"] == "baseline")
        design = next(row for row in frozen["designs"] if row["design_id"] == baseline["design_id"])
        geometry[index] = original_geometry(out/design["network_path"])
        if source0.x.shape[0] != len(geometry[index][0]):
            raise ValueError("Source and physical network atom counts differ")
    (out/"runs").mkdir()
    dump(out/"run_batch.json", dict(job_id=os.environ.get("PBS_JOBID"),
        started_at_unix=time.time(), frozen_designs_sha256=sha(out/"frozen_designs.json"),
        protocol_sha256=sha(out/"protocol.json"), runner_sha256=sha(Path(__file__)),
        planned_design_ids=[row["design_id"] for row in frozen["designs"]], max_workers=8,
        fixed_side_indices={str(k): {side: value.tolist() for side, value in group.items()}
                            for k, group in sides.items()}))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run_one, out, design, sides[int(design["trajectory_id"])],
                               geometry[int(design["trajectory_id"])]): design["design_id"]
                   for design in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = dict(design_id=futures[future], status="failed", valid=False,
                           error=f"Uncaught {type(error).__name__}: {error}")
                dump(out/"runs"/futures[future]/"result.json", row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"design_progress.csv", index=False)
            print(row["design_id"], row["status"], flush=True)
    dump(out/"run_complete.json", dict(job_id=os.environ.get("PBS_JOBID"),
        finished_at_unix=time.time(), designs_total=len(rows),
        designs_valid=sum(bool(row["valid"]) for row in rows),
        designs_failed=sum(not row["valid"] for row in rows)))


if __name__ == "__main__":
    main()
