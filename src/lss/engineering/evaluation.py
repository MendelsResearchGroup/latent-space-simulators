"""Freeze and physically verify ML-selected network designs."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from auxetic.scripts import ElasticScript
from auxetic.utils import write_network
from graph_utils import calc_p_ratio_rollout_sides
from graph_utils.box import Box

from .optimization import OptimizationResult
from .planarity import PlanarConstraints

COMPRESSION_SCALE = 0.9700106999999999
COMPRESSION_STEPS = 120


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    paths = [root / name for name in ("model.py", "geometry.py", "planarity.py", "optimization.py", "evaluation.py", "animation.py")]
    paths.extend([root.parent / "data.py", root.parent / "graph.py"])
    paths.extend(sorted((root.parent / "dynamics").glob("*.py")))
    return {str(path.resolve()): sha256(path) for path in paths}


def freeze_final_designs(result: OptimizationResult, output: Path, *, dataset_path: Path, known_case_refactor_verification: bool, verification_protocol: dict) -> dict:
    """Write and hash the predeclared original and ML-selected final graphs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    graphs = {"original": result.original, "optimized": result.optimized}
    records = []
    for name, graph in graphs.items():
        path = output / f"{name}.pt"
        torch.save(graph, path)
        records.append({"name": name, "graph_path": str(path.resolve()), "graph_sha256": sha256(path)})
    history_path = output / "history.csv"
    result.history.to_csv(history_path, index=False)
    edits_path = output / "edits.pt"
    torch.save({"log_stiffness": result.log_stiffness, "position_q": result.position_q}, edits_path)
    recipe = {
        "known_case_refactor_verification": known_case_refactor_verification,
        "source": result.network.source,
        "index": result.network.index,
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_sha256": sha256(Path(dataset_path)),
        "bundle_path": str(result.model.bundle_path),
        "bundle_sha256": result.model.bundle_sha256,
        "optimization": result.config.__dict__,
        "initial_score": result.initial_score,
        "best_score": result.best_score,
        "steps": result.steps,
        "stop_reason": result.stop_reason,
        "selection": "strict lowest frozen z1 score among initial and all feasible post-update iterates",
        "geometry_constraints": result.geometry_summary,
        "verification": deepcopy(verification_protocol),
        "designs": records,
        "history_path": str(history_path.resolve()),
        "history_sha256": sha256(history_path),
        "edits_path": str(edits_path.resolve()),
        "edits_sha256": sha256(edits_path),
        "source_hashes": _source_hashes(),
    }
    recipe_path = output / "frozen_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    manifest = {"recipe_path": str(recipe_path.resolve()), "recipe_sha256": sha256(recipe_path), "designs": records}
    (output / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _parse_dump(path: Path, graph):
    lines = Path(path).read_text().splitlines()
    cursor, positions, boxes, graphs = 0, [], [], []
    while cursor < len(lines):
        if lines[cursor] != "ITEM: TIMESTEP":
            raise ValueError("Invalid LAMMPS dump")
        count = int(lines[cursor + 3])
        cursor += 4
        bounds = [list(map(float, lines[cursor + offset].split()[:2])) for offset in range(1, 4)]
        cursor += 4
        names = lines[cursor].split()[2:]
        cursor += 1
        rows = np.array([list(map(float, lines[cursor + offset].split())) for offset in range(count)])
        cursor += count
        rows = rows[np.argsort(rows[:, names.index("id")])]
        position = rows[:, [names.index("xu"), names.index("yu")]]
        frame = deepcopy(graph)
        frame.x = torch.tensor(position, dtype=torch.float64)
        frame.box = Box(*bounds[0], *bounds[1], *bounds[2])
        positions.append(position)
        boxes.append(bounds[:2])
        graphs.append(frame)
    return np.asarray(positions), np.asarray(boxes), graphs


def _input_script() -> str:
    increment = COMPRESSION_SCALE ** (1 / COMPRESSION_STEPS)
    return f"""dimension 2
include init.mod
include potential.mod
fix planar all enforce2d
fix relax all box/relax y 0.0 vmax 0.001
minimize 0.0 1e-10 10000 100000
unfix relax
write_dump all custom frame_0.dump id xu yu modify sort id format float %.15g
variable increment loop {COMPRESSION_STEPS}
label compression
change_box all x scale {increment:.17g} remap units box
fix relax all box/relax y 0.0 vmax 0.001
minimize 0.0 1e-10 10000 100000
unfix relax
write_dump all custom frame_${{increment}}.dump id xu yu modify sort id format float %.15g
next increment
jump SELF compression
write_dump all custom final.dump id x y xu yu modify sort id format float %.15g
"""


def _audit_reid_geometry(graph, positions: np.ndarray, boxes: np.ndarray) -> dict:
    """Check unwrapped springs in the changing box against their original winding."""
    edges = graph.edge_index.cpu().numpy()
    original = graph.x[:, :2].cpu().numpy()
    planar = PlanarConstraints(original, edges, [graph.box.x, graph.box.y], 0.05)
    images = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    failures = []
    contacts = [0] * len(positions)
    for frame, (xy, bounds) in enumerate(zip(positions, boxes, strict=True)):
        length = bounds[:, 1] - bounds[:, 0]
        if not np.isfinite(xy).all() or not np.isfinite(length).all() or np.any(length <= 0):
            reason = "invalid_coordinates_or_box"
        else:
            planar.box = length
            planar.shifts = images * length
            vector = xy[planar.edges[:, 1]] - xy[planar.edges[:, 0]]
            if np.any(np.rint(vector / length) != planar.images):
                reason = "periodic_winding"
            elif np.any(np.linalg.norm(vector - planar.images * length, axis=1) <= planar.tolerance):
                reason = "collapsed_spring"
            else:
                contacts[frame] = len(planar.violating_pairs(xy, enforce_clearance=False))
                if not contacts[frame]:
                    continue
                reason = "crossing_or_overlap"
        failures.append({"frame": frame, "reason": reason})
    return {"geometry_valid": not failures, "geometry_frames_checked": len(positions),
            "geometry_bad_frames": len(failures), "geometry_failures": failures,
            "contact_pairs_by_frame": contacts}


def verify_frozen_designs(output: Path, lammps_path: Path) -> dict:
    """Run the fixed final-only LAMMPS protocol and retain all 121 frames."""
    output = Path(output)
    manifest = json.loads((output / "frozen_manifest.json").read_text())
    verification = json.loads(Path(manifest["recipe_path"]).read_text())["verification"]
    if verification["protocol"] != "Reid athermal x compression with y box relaxation":
        raise ValueError("This verifier requires the declared Reid athermal protocol")
    if verification["scale_x"] != COMPRESSION_SCALE or verification["increments"] != COMPRESSION_STEPS:
        raise ValueError("Declared Reid protocol does not match this verifier")
    if verification["feedback_to_optimizer"]:
        raise ValueError("Final verification cannot feed back to optimization")
    if sha256(Path(manifest["recipe_path"])) != manifest["recipe_sha256"]:
        raise RuntimeError("Frozen recipe hash mismatch")
    results = {}
    status_path = output / "verification_status.json"
    status = {"declared_designs": [record["name"] for record in manifest["designs"]], "completed": [], "invalid": []}
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    for record in manifest["designs"]:
        graph_path = Path(record["graph_path"])
        if sha256(graph_path) != record["graph_sha256"]:
            raise RuntimeError("Frozen graph hash mismatch")
        graph = torch.load(graph_path, weights_only=False, map_location="cpu")
        run_path = output / "verification" / record["name"]
        run_path.mkdir(parents=True, exist_ok=False)
        (run_path / "status.json").write_text(json.dumps({"status": "running", **record}, indent=2) + "\n")
        write_network(run_path, deepcopy(graph), mass=1e6, angles=0.0, box=graph.box)
        ElasticScript("network.lmp").write_to_file(str(run_path))
        (run_path / "in.engineering").write_text(_input_script())
        with (run_path / "stdout.txt").open("w") as stdout, (run_path / "stderr.txt").open("w") as stderr:
            try:
                subprocess.run([str(lammps_path), "-screen", "none", "-in", "in.engineering"], cwd=run_path, check=True, stdout=stdout, stderr=stderr, text=True)
            except subprocess.CalledProcessError as error:
                (run_path / "status.json").write_text(json.dumps({"status": "failed", "returncode": error.returncode, **record}, indent=2) + "\n")
                raise
        parsed = [_parse_dump(run_path / f"frame_{step}.dump", graph) for step in range(COMPRESSION_STEPS + 1)]
        if any(len(item[2]) != 1 for item in parsed):
            raise ValueError("Expected one frame per retained dump")
        positions = np.concatenate([item[0] for item in parsed])
        boxes = np.concatenate([item[1] for item in parsed])
        frames = [item[2][0] for item in parsed]
        audit = _audit_reid_geometry(graph, positions, boxes)
        p_ratio = np.full(len(frames), np.nan)
        endpoint = endpoint_parity_error = None
        if audit["geometry_valid"]:
            for step in range(1, len(frames)):
                p_ratio[step] = float(calc_p_ratio_rollout_sides([frames[0], frames[step]], -1))
            final_frame = _parse_dump(run_path / "final.dump", graph)[2][0]
            endpoint = float(calc_p_ratio_rollout_sides([frames[0], final_frame], -1))
            endpoint_parity_error = abs(float(p_ratio[-1]) - endpoint)
            if not np.isfinite(endpoint_parity_error) or endpoint_parity_error > 1e-12:
                raise RuntimeError("Endpoint and retained-frame p-ratio disagree or are nonfinite")
        outcome = "completed" if audit["geometry_valid"] else "invalid"
        np.savez_compressed(output / f"{record['name']}_trajectory.npz", positions=positions, boxes=boxes, p_ratio=p_ratio)
        results[record["name"]] = {
            **record, **audit, "status": outcome, "valid": audit["geometry_valid"],
            "trajectory_path": str((output / f"{record['name']}_trajectory.npz").resolve()),
            "trajectory_sha256": sha256(output / f"{record['name']}_trajectory.npz"),
            "physical_p_ratio": endpoint,
            "endpoint_parity_error": endpoint_parity_error,
            "frame_count": len(positions),
            "lammps_path": str(lammps_path),
            "lammps_sha256": sha256(lammps_path),
            "pbs_job_id": os.environ.get("PBS_JOBID"),
            "verification_source_sha256": sha256(Path(__file__)),
        }
        (run_path / "status.json").write_text(json.dumps(results[record["name"]], indent=2) + "\n")
        status[outcome].append(record["name"])
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        (output / "verification_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
