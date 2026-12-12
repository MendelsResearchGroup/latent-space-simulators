"""Freeze, then physically verify, the matched chapter-4 low-T JEPA edits."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import random
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .common import (ROOT, CODE, OUT, IDS, CAL, FRAMES, LMP, sha, dump, load_module,
                     model_bundle, simulations, standard_latent, read_network, conditional_latent)

PINNED = ROOT.parent / "lss-dependencies/MetaForge/src"
sys.path[:0] = [str(PINNED), str(ROOT / "src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
from graph_utils import directional_side_indices_from_box
from auxetic.thermal import read_lammps_dump
from lss.engineering.planarity import PlanarConstraints

P = json.loads((CODE / "protocol.json").read_text())
GEOMETRY = load_module("paper_jepa_lowt_fixed_geometry",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/prepare.py")
EXPORT = load_module("paper_jepa_lowt_fixed_k_export",
    ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/export_design.py")
MEASURE_SOURCE = ROOT / "hpc/experiments/mini_temperature200_rc40_early/run_physical.py"
MEASURE = load_module("paper_jepa_lowt_measure", MEASURE_SOURCE).measure


def physical_path(index: int):
    return simulations()[index][:51]


def physical_p(index: int):
    graphs = physical_path(index)
    sides = directional_side_indices_from_box(graphs[0], quantile=.1)
    frames = [{"step": int(g.time), "positions": g.x.numpy(),
               "box": np.asarray([g.box.x1, g.box.x2, g.box.y1, g.box.y2])} for g in graphs]
    metrics, curve, _, _ = MEASURE(frames, sides)
    return float(metrics["p_boundary_fit_10_50"]), curve, sides


def interpolate(progress, z, target):
    if np.any(np.diff(progress) < -1e-9):
        raise ValueError("Nonmonotone calibration compression")
    unique, first = np.unique(progress, return_index=True)
    if target < unique[0] - 1e-9 or target > unique[-1] + 1e-9:
        raise ValueError("Target compression outside calibration path")
    target = float(np.clip(target, unique[0], unique[-1]))
    return np.asarray([np.interp(target, unique, z[first, j]) for j in range(z.shape[1])])


def calibration():
    ids, pvals, progress, latents = [], [], [], []
    for index in CAL:
        p, curve, _ = physical_p(index)
        lx = curve.box_lx.to_numpy(float)
        ids.append(index); pvals.append(p); progress.append(1 - lx / lx[0])
        latents.append(np.stack([standard_latent(index, frame).numpy() for frame in range(51)]))
    order = sorted(range(len(ids)), key=lambda j: (pvals[j], ids[j]))
    low, high = [ids[j] for j in order[:5]], [ids[j] for j in order[-5:]]
    result = {"ids": ids, "p": pvals, "progress": np.stack(progress), "z": np.stack(latents),
              "low_ids": low, "high_ids": high}
    np.savez_compressed(OUT / "calibration_paths.npz", ids=np.asarray(ids), p=np.asarray(pvals),
                        progress=result["progress"], z=result["z"])
    dump(OUT / "calibration.json", {"calibration_ids": ids, "p_by_id": dict(zip(map(str, ids), pvals)),
         "low_ids": low, "high_ids": high, "estimator": P["verification"]["physical_estimator"],
         "paths_sha256": sha(OUT / "calibration_paths.npz")})
    return result


def between_directions(cal, index):
    _, curve, _ = physical_p(index)
    lx = curve.box_lx.to_numpy(float); target_progress = 1 - lx / lx[0]
    locations = {value: j for j, value in enumerate(cal["ids"])}
    directions = {}
    for frame in FRAMES:
        def mean(group):
            return np.mean([interpolate(cal["progress"][locations[i]], cal["z"][locations[i]],
                                        target_progress[frame]) for i in group], axis=0)
        difference = mean(cal["high_ids"]) - mean(cal["low_ids"])
        if not np.isfinite(difference).all() or np.linalg.norm(difference) <= 0:
            raise ValueError(f"Undefined calibrated direction {index}/{frame}")
        directions[frame] = torch.as_tensor(difference / np.linalg.norm(difference), dtype=torch.float64)
    return directions


def gradients(info, cal):
    n = len(info["atoms"]); zero = torch.zeros((n, 2), dtype=torch.float64, requires_grad=True)
    edge_zero = torch.zeros(info["sim"][0].edge_index.shape[1], dtype=torch.float64, requires_grad=True)
    z0 = conditional_latent(info, zero, 0, edge_zero)
    within_pos, between_pos, within_edge, between_edge = [], [], [], []
    directions = between_directions(cal, info["index"])
    parity = {str(frame): float((conditional_latent(info, zero, frame).detach() -
                                  standard_latent(info["index"], frame)).abs().max())
              for frame in (0,) + FRAMES}
    if max(parity.values()) > 1e-5:
        raise ValueError(f"Zero-edit latent parity failed {info['index']}: {parity}")
    for frame in FRAMES:
        z = conditional_latent(info, zero, frame, edge_zero)
        previous = conditional_latent(info, zero, frame - 1, edge_zero)
        tangent = (z.detach() - previous.detach())
        tangent = tangent / tangent.norm()
        gp, gk = torch.autograd.grad((z - z0).dot(tangent), (zero, edge_zero), retain_graph=True)
        within_pos.append(gp.detach()); within_edge.append(gk.detach())
        gp, gk = torch.autograd.grad(z.dot(directions[frame]), (zero, edge_zero), retain_graph=True)
        between_pos.append(gp.detach()); between_edge.append(gk.detach())
    calibration_z0 = [(candidate, standard_latent(candidate, 0)) for candidate in CAL]
    nearest_id, nearest_z = min(calibration_z0, key=lambda row: (float((z0.detach() - row[1]).norm()), row[0]))
    away = z0.detach() - nearest_z; away = away / away.norm()
    aux_pos, aux_edge = torch.autograd.grad(z0.dot(away), (zero, edge_zero))
    return {"within": torch.stack(within_pos), "between": torch.stack(between_pos),
            "aux_initial": aux_pos.detach()[None]}, \
           {"within": torch.stack(within_edge), "between": torch.stack(between_edge),
            "aux_initial": aux_edge.detach()[None]}, parity, directions, nearest_id


def select_groups(info, stacks, edge_stacks):
    movable = np.flatnonzero(~info["fixed"].numpy()).tolist()
    count = math.ceil(.05 * len(movable)); selected = {}; vectors = {}
    for objective in ("within", "between", "aux_initial"):
        stack = stacks[objective]
        score = stack.norm(dim=2).mean(0); signed = stack.mean(0)
        chosen = sorted(movable, key=lambda node: (-float(score[node]), node))[:count]
        raw = signed[chosen].numpy(); norms = np.linalg.norm(raw, axis=1)
        if np.any(norms <= 0) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid selected gradient {info['index']}/{objective}")
        selected[objective] = chosen; vectors[objective] = raw / norms.max()
    edge_count = math.ceil(.05 * len(info["bonds"])); selected_edges = {}
    for objective in ("within", "aux_initial"):
        scores = edge_stacks[objective].abs().mean(0)
        selected_edges[objective] = sorted(range(len(scores)), key=lambda edge: (-float(scores[edge]), edge))[:edge_count]
    union = set(selected["within"]) | set(selected["aux_initial"])
    edge_union = set(selected_edges["within"]) | set(selected_edges["aux_initial"])
    node_population = [node for node in movable if node not in union]
    edge_population = [edge for edge in range(len(info["bonds"])) if edge not in edge_union]
    rng = random.Random(20261007 + info["index"])
    def draws(population, size):
        if len(population) < size: raise ValueError("Uniform-control population too small")
        rows, seen = [], set()
        for _ in range(10):
            for _attempt in range(100000):
                row = rng.sample(population, size); signature = frozenset(row)
                if signature not in seen: break
            else: raise ValueError("Could not draw ten distinct within-control groups")
            seen.add(signature); rows.append(row)
        return rows
    controls = {"within": draws(node_population, count)}
    draws(edge_population, edge_count)
    controls["aux_initial"] = draws(node_population, count)
    draws(edge_population, edge_count)
    between_population = [node for node in movable if node not in set(selected["between"])]
    if len(between_population) < count: raise ValueError("Between-control population too small")
    between_rng = random.Random(20261026 + info["index"])
    seen, between_controls = set(), []
    for _ in range(10):
        for _attempt in range(100000):
            row = between_rng.sample(between_population, count); signature = frozenset(row)
            if signature not in seen: break
        else: raise ValueError("Could not draw ten distinct between-control groups")
        seen.add(signature); between_controls.append(row)
    controls["between"] = between_controls
    return selected, selected_edges, vectors, controls, node_population, edge_population, between_population


def finite_difference(info, objective, directions, stacks, selected, mean_rest):
    node = selected[objective][0]; signed = stacks[objective].mean(0)
    unit = signed[node] / signed[node].norm(); analytic = float(signed[node].dot(unit)); rows = []
    def score(delta):
        if objective == "between":
            return torch.stack([conditional_latent(info, delta, f).dot(directions[f]) for f in FRAMES]).mean()
        z0 = conditional_latent(info, delta, 0); values = []
        for j, frame in enumerate(FRAMES):
            base_z = conditional_latent(info, torch.zeros_like(delta), frame).detach()
            base_previous = conditional_latent(info, torch.zeros_like(delta), frame - 1).detach()
            tangent = (base_z - base_previous) / (base_z - base_previous).norm()
            values.append((conditional_latent(info, delta, frame) - z0).dot(tangent))
        return torch.stack(values).mean()
    for fraction in (.001, .002, .005):
        epsilon = fraction * mean_rest; plus = torch.zeros((len(info["atoms"]), 2), dtype=torch.float64)
        minus = plus.clone(); plus[node] = epsilon * unit; minus[node] = -epsilon * unit
        numeric = float((score(plus) - score(minus)) / (2 * epsilon))
        rows.append({"epsilon": epsilon, "analytic": analytic, "numeric": numeric,
                     "within_tolerance": abs(numeric - analytic) <= max(1e-4, .05 * abs(analytic))})
    if sum(row["within_tolerance"] for row in rows) < 2:
        raise ValueError(f"Finite difference failed {info['index']}/{objective}: {rows}")
    return rows


def recipe_moves(objective, selected, vectors, controls, radius, factor):
    for kind, trial, nodes in [("top", -1, selected[objective])] + [
            ("random", trial, row) for trial, row in enumerate(controls[objective])]:
        for polarity in ((1, -1) if objective == "between" else (-1, 1)):
            yield objective, kind, trial, polarity, [(int(node), polarity * radius * factor * vectors[objective][slot])
                                                     for slot, node in enumerate(nodes)]


def all_moves(selected, vectors, controls, radius, factors):
    yield "baseline", "baseline", -1, 0, []
    for objective in ("within", "between"):
        yield from recipe_moves(objective, selected, vectors, controls, radius, factors[objective])


def prepare():
    started = time.monotonic(); torch.set_num_threads(4)
    if (OUT / "global_freeze.json").exists() or (OUT / "frozen_inputs").exists():
        raise FileExistsError("Main engineering freeze already started")
    OUT.mkdir(parents=True, exist_ok=True)
    compatibility_path = OUT / "main_compatibility.json"
    compatibility = json.loads(compatibility_path.read_text())
    if compatibility.get("status") != "passed" or compatibility.get("trajectory_ids") != list(IDS):
        raise ValueError("All-40 main compatibility receipt is absent or incomplete")
    required_compatibility_hashes = {
        "protocol_sha256": sha(CODE / "protocol.json"),
        "common_sha256": sha(CODE / "common.py"),
        "run_sha256": sha(CODE / "run.py"),
    }
    if any(compatibility.get(key) != value for key, value in required_compatibility_hashes.items()):
        raise ValueError("All-40 compatibility receipt does not match current main sources")
    cal = calibration(); _, model_receipt = model_bundle()
    prepared = {}; code_hashes = {name: sha(CODE / name) for name in ("protocol.json", "common.py", "run.py")}
    for index in IDS:
        info = read_network(index); stacks, edge_stacks, parity, directions, nearest_id = gradients(info, cal)
        selected, selected_edges, vectors, controls, population, edge_population, between_population = select_groups(info, stacks, edge_stacks)
        radius = .05 * float(np.mean([row[2] for row in info["coeff"].values()]))
        fd = ({objective: finite_difference(info, objective, directions, stacks, selected, radius / .05)
               for objective in ("within", "between")} if index == IDS[0] else {
                   "coverage": "representative_network_00080",
                   "receipt_sha256": sha(OUT / "representative_rank_compatibility.json")})
        attempts, factors = {}, {}
        for recipe, objectives in (("within", ("within", "aux_initial")), ("between", ("between",))):
            attempts[recipe] = []; factors[recipe] = None
            for candidate in (1., .5, .25):
                failures = []
                for objective in objectives:
                    for _, kind, trial, polarity, moves in recipe_moves(
                            objective, selected, vectors, controls, radius, candidate):
                        valid, reason = GEOMETRY.feasible_fixed_sides(info, moves)
                        if not valid: failures.append([objective, kind, trial, polarity, reason])
                attempts[recipe].append({"factor": candidate, "failures": failures})
                if not failures: factors[recipe] = candidate; break
        prepared[index] = (info, selected, selected_edges, vectors, controls, population,
                           edge_population, between_population, radius, factors, parity, attempts, fd, nearest_id)
        dump(OUT / "rankings" / f"network_{index:05d}.json", {
            "trajectory_id": index, "selected": selected, "selected_edges_for_rng": selected_edges,
            "vectors": {k: v.tolist() for k, v in vectors.items()}, "uniform_controls": controls,
            "eligible_within_control_nodes": population, "eligible_within_control_edges": edge_population,
            "eligible_between_control_nodes": between_population, "auxiliary_nearest_calibration_id": nearest_id,
            "radius": radius, "geometry_factors": factors, "zero_edit_parity": parity, "finite_difference": fd,
            "geometry_attempts": attempts})
        print("RANKED", index, selected, factors, flush=True)
    inputs = OUT / "frozen_inputs"; inputs.mkdir(); designs = []; networks = {}
    for index in IDS:
        info, selected, selected_edges, vectors, controls, population, edge_population, between_population, radius, factors, parity, attempts, fd, nearest_id = prepared[index]
        networks[str(index)] = {"thermal_seed": info["thermal_seed"], "source_network_sha256": info["source_network_sha256"],
            "source_script_sha256": info["source_script_sha256"], "fixed_side_indices": {
                key: sorted(map(int, value)) for key, value in info["sides"].items()},
            "status": {key: "frozen" if value is not None and value >= .2 else "geometry_failed"
                       for key, value in factors.items()},
            "selected": selected, "selected_edges_for_rng": selected_edges, "uniform_controls": controls,
            "eligible_within_control_nodes": population, "eligible_within_control_edges": edge_population,
            "eligible_between_control_nodes": between_population, "auxiliary_nearest_calibration_id": nearest_id,
            "radius": radius, "geometry_factors": factors}
        export_factors = {key: value if value is not None and value >= .2 else 1. for key, value in factors.items()}
        for slot, (objective, kind, trial, polarity, moves) in enumerate(
                all_moves(selected, vectors, controls, radius, export_factors)):
            design_id = f"node_low_{index:05d}_{slot:03d}"; directory = inputs / design_id; directory.mkdir()
            if kind != "baseline" and networks[str(index)]["status"][objective] != "frozen":
                directory.rmdir()
                designs.append({"design_id": design_id, "trajectory_id": index, "objective": objective,
                    "kind": kind, "trial": trial, "polarity": polarity, "status": "geometry_failed",
                    "failure": f"No shared {objective} feasible factor >=0.2"})
                continue
            if kind == "baseline": data = info["network"].read_bytes(); node_changes, spring_changes = [], []
            else:
                lines, node_changes, spring_changes = EXPORT.edited_file(info, moves, [])
                data = "".join(lines).encode()
            network = directory / "network.lmp"; network.write_bytes(data)
            original_script = info["script"].read_text()
            if original_script.count("run 299800") != 1 or original_script.count("run 20000") != 1:
                raise ValueError(f"Expected exact historical full script {index}")
            script = directory / "in.compression"
            script.write_text(original_script.replace("run 299800", "run 10000"))
            designs.append({"design_id": design_id, "trajectory_id": index, "objective": objective,
                "kind": kind, "trial": trial, "polarity": polarity, "status": "frozen", "node_changes": node_changes,
                "spring_changes": spring_changes, "network_path": str(network.relative_to(OUT)),
                "network_sha256": sha(network), "script_path": str(script.relative_to(OUT)),
                "script_sha256": sha(script)})
    if len(designs) != 1800 or any(sum(d["trajectory_id"] == i for d in designs) != 45 for i in IDS):
        raise ValueError("Incomplete design matrix")
    dependency_paths = [MEASURE_SOURCE, Path(GEOMETRY.__file__), Path(EXPORT.__file__),
        ROOT / "src/lss/engineering/geometry.py", ROOT / "src/lss/engineering/planarity.py",
        ROOT / "src/lss/dynamics/spatial_jepa_lowt.py", ROOT / "src/lss/dynamics/spatial_jepa.py"]
    dump(OUT / "frozen_designs.json", {"protocol_sha256": sha(CODE / "protocol.json"),
        "code_sha256": code_hashes, "model_receipt": model_receipt, "model_checkpoint_sha256": sha(ROOT / P["model"]["checkpoint"]),
        "dependency_sha256": {str(path.relative_to(ROOT)): sha(path) for path in dependency_paths},
        "main_compatibility_sha256": sha(compatibility_path),
        "calibration_sha256": sha(OUT / "calibration.json"), "calibration_paths_sha256": sha(OUT / "calibration_paths.npz"),
        "lammps_sha256": sha(LMP),
        "script_derivation": "Exact single replacement run 299800 -> run 10000; raw source bytes remain immutable and hashed per network.",
        "networks": networks, "designs": designs})
    dump(OUT / "global_freeze.json", {"status": "globally_frozen_before_lammps",
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"), "designs_total": len(designs),
        "host": platform.node(), "environment": sys.executable, "elapsed_seconds": time.monotonic() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20})


def verify_freeze():
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    if receipt["status"] != "globally_frozen_before_lammps" or receipt["frozen_designs_sha256"] != sha(OUT / "frozen_designs.json"):
        raise ValueError("Global freeze receipt mismatch")
    if frozen["protocol_sha256"] != sha(CODE / "protocol.json") or \
       frozen["model_checkpoint_sha256"] != sha(ROOT / P["model"]["checkpoint"]) or \
       frozen["calibration_sha256"] != sha(OUT / "calibration.json") or \
       frozen["calibration_paths_sha256"] != sha(OUT / "calibration_paths.npz") or \
       frozen["main_compatibility_sha256"] != sha(OUT / "main_compatibility.json") or \
       frozen["lammps_sha256"] != sha(LMP) or len(frozen["designs"]) != 1800:
        raise ValueError("Frozen simulator/design matrix changed")
    for name, digest in frozen["code_sha256"].items():
        if sha(CODE / name) != digest: raise ValueError(f"Frozen study code changed: {name}")
    for relative, digest in frozen["dependency_sha256"].items():
        if sha(ROOT / relative) != digest: raise ValueError(f"Frozen dependency changed: {relative}")
    for index in IDS:
        source = read_network(index); recorded = frozen["networks"][str(index)]
        if source["source_network_sha256"] != recorded["source_network_sha256"] or \
           source["source_script_sha256"] != recorded["source_script_sha256"]:
            raise ValueError(f"Exact raw source changed: {index}")
    for design in frozen["designs"]:
        if design["status"] != "frozen": continue
        if sha(OUT / design["network_path"]) != design["network_sha256"] or sha(OUT / design["script_path"]) != design["script_sha256"]:
            raise ValueError(f"Frozen input changed {design['design_id']}")
    return frozen


def run_one(design, sides, freeze_sha, study_out=OUT):
    directory = study_out / "physics" / design["design_id"]
    result = {k: design[k] for k in ("condition_id", "design_id", "trajectory_id", "objective",
              "kind", "trial", "polarity", "dose") if k in design}
    result.update(status="failed", valid=False, frozen_designs_sha256=freeze_sha)
    try:
        directory.mkdir(parents=True, exist_ok=False)
        for key, name in (("network", "network.lmp"), ("script", "in.compression")):
            shutil.copyfile(study_out / design[f"{key}_path"], directory / name)
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1", "LSS_LAMMPS_THREADS": "1"}
            process = subprocess.run([str(LMP), "-screen", "none", "-in", "in.compression"], cwd=directory,
                                     stdout=stdout, stderr=stderr, timeout=600, check=False, env=environment)
        if process.returncode: raise RuntimeError(f"LAMMPS exited {process.returncode}")
        metrics, curve, positions, boxes = MEASURE(read_lammps_dump(directory / "trajectory.lammpstrj"), sides)
        if len(curve) != 51 or not np.isfinite(positions).all() or not np.isfinite(boxes).all() or \
           not np.isfinite(metrics["p_boundary_fit_10_50"]):
            raise ValueError("Invalid 51-frame physical response")
        lines = (directory / "network.lmp").read_text().splitlines(keepends=True)
        _, bonds = __import__("prepare_rc_physical").parse_lammps_data(lines)
        atoms, _ = __import__("select_rc_node_geometry").original_atoms(lines, positions.shape[1])
        lengths = boxes[:, [1, 3]] - boxes[:, [0, 2]]
        planar = PlanarConstraints(atoms, np.asarray(list(bonds), dtype=int).T, lengths[0], .05)
        bad = []
        for frame, (position, box) in enumerate(zip(positions, lengths)):
            planar.box = box; planar.shifts = np.asarray([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * box
            winding = np.round((position[planar.edges[:, 1]] - position[planar.edges[:, 0]]) / box)
            if np.any(winding != planar.images): bad.append({"frame": frame, "reason": "periodic_winding"})
            elif len(planar.violating_pairs(position, enforce_clearance=False)): bad.append({"frame": frame, "reason": "crossing_or_overlap"})
        result.update(metrics); result.update(status="completed", valid=not bad, geometry_valid=not bad,
            geometry_first_bad=bad[0] if bad else None, geometry_bad_frames=len(bad), geometry_frames_checked=51,
            trajectory_sha256=sha(directory / "trajectory.lammpstrj"))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    dump(directory / "result.json", result)
    return result


def verify():
    started = time.monotonic(); torch.set_num_threads(1); frozen = verify_freeze()
    freeze_sha = sha(OUT / "frozen_designs.json"); (OUT / "physics").mkdir(exist_ok=False)
    rows = []
    for index in IDS:
        entry = frozen["networks"][str(index)]
        sides = {key: np.asarray(value, dtype=int) for key, value in entry["fixed_side_indices"].items()}
        designs = [d for d in frozen["designs"] if d["trajectory_id"] == index and d["status"] == "frozen"]
        rows.extend({k: d[k] for k in ("design_id", "trajectory_id", "objective", "kind", "trial", "polarity", "status", "failure")}
                    | {"valid": False, "frozen_designs_sha256": freeze_sha}
                    for d in frozen["designs"] if d["trajectory_id"] == index and d["status"] != "frozen")
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(run_one, d, sides, freeze_sha) for d in designs]
            for future in concurrent.futures.as_completed(futures):
                row = future.result(); rows.append(row); print(row["design_id"], row["status"], flush=True)
        dump(OUT / f"physical_progress_{index:05d}.json", rows)
    dump(OUT / "physical_results.json", sorted(rows, key=lambda r: r["design_id"]))
    originals = {r["trajectory_id"]: r for r in rows if r["kind"] == "baseline" and r["valid"]}
    for row in rows:
        original = originals.get(row["trajectory_id"])
        row["delta_p"] = (row.get("p_boundary_fit_10_50") - original["p_boundary_fit_10_50"]
                          if row["valid"] and original else None)
    summaries = []
    for objective in ("within", "between"):
        for polarity in (-1, 1):
            guided = [r for r in rows if r["objective"] == objective and r["kind"] == "top" and r["polarity"] == polarity]
            valid = [r for r in guided if r["valid"] and r["delta_p"] is not None]
            magnitude_wins = 0; signed_wins = 0; complete_sets = 0
            available_magnitude_wins = 0; available_signed_wins = 0; available_sets = 0
            for row in valid:
                controls = [r for r in rows if r["trajectory_id"] == row["trajectory_id"] and
                    r["objective"] == objective and r["kind"] == "random" and r["polarity"] == polarity and
                    r["valid"] and r["delta_p"] is not None]
                if controls:
                    available_sets += 1; median_abs = float(np.median([abs(r["delta_p"]) for r in controls]))
                    median_signed = float(np.median([polarity * r["delta_p"] for r in controls]))
                    available_magnitude_wins += abs(row["delta_p"]) > median_abs
                    available_signed_wins += polarity * row["delta_p"] > median_signed
                    if len(controls) == 10:
                        complete_sets += 1
                        magnitude_wins += abs(row["delta_p"]) > median_abs
                        signed_wins += polarity * row["delta_p"] > median_signed
            random_rows = [r for r in rows if r["objective"] == objective and r["kind"] == "random" and
                           r["polarity"] == polarity]
            summaries.append({"objective": objective, "polarity": polarity, "guided_valid": len(valid),
                "guided_total": len(guided), "random_controls_valid": sum(r["valid"] for r in random_rows),
                "random_controls_total": len(random_rows), "complete_control_sets": complete_sets,
                "guided_beats_control_abs_median": int(magnitude_wins),
                "guided_beats_control_signed_median": int(signed_wins),
                "available_control_sets_descriptive": available_sets,
                "guided_beats_available_control_abs_median_descriptive": int(available_magnitude_wins),
                "guided_beats_available_control_signed_median_descriptive": int(available_signed_wins),
                "intended_direction_hits": sum(polarity * r["delta_p"] > 0 for r in valid)})
    dump(OUT / "physical_results.json", sorted(rows, key=lambda r: r["design_id"]))
    dump(OUT / "physical_completion.json", {"status": "completed", "valid": sum(r["valid"] for r in rows),
        "total": len(rows), "frozen_designs_sha256": freeze_sha, "results_sha256": sha(OUT / "physical_results.json"),
        "source": "node_low", "summary": summaries,
        "elapsed_seconds": time.monotonic() - started, "host": platform.node(), "environment": sys.executable})


def main(action):
    if action == "prepare": prepare()
    elif action == "verify": verify()
    elif action == "all": prepare(); verify()
    else: raise ValueError(action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("action", choices=("prepare", "verify", "all"))
    main(parser.parse_args().action)
