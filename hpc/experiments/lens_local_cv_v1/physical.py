"""Frozen low-temperature physical inputs and final-only LAMMPS verification."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NODE_RUNS = ROOT / "notebooks/results/paper_jepa_lowt_engineering_input_recovery/raw_low/mini_node_optimized_200_500/runs"
STIFF_RUNS = ROOT.parent / "lss-data/mini_temperature_200_1500frames_max2K/mixed/mini_stiff_optimized_200_1500/runs"
LMP = Path("/usr/bin/lmp")
FIT = np.arange(10, 51)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _dependencies():
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT.parent / "lss-dependencies/MetaForge/src"),
                    str(ROOT / "hpc/experiments/mini_temperature200_frames500")]
    from hpc.experiments.paper_jepa_lowt_engineering_v1 import common as C
    from hpc.experiments.paper_jepa_lowt_v1 import core as J
    from lss.engineering.geometry import boundary_constraints, local_length_scales, valid_geometry
    from lss.engineering.planarity import PlanarConstraints
    from graph_utils.box import Box
    from lss.data import normalize_dataset_coordinates, normalize_dataset_edges
    import torch
    return (C, J, boundary_constraints, local_length_scales, valid_geometry, PlanarConstraints,
            Box, normalize_dataset_coordinates, normalize_dataset_edges, torch)


def read_network(source: str, index: int) -> dict:
    if source not in ("node_low", "stiffness_low") or index not in range(80, 120):
        raise ValueError(f"Undeclared physical source/ID: {source}/{index}")
    (C, J, boundary_constraints, local_length_scales, valid_geometry, PlanarConstraints,
     Box, normalize_coordinates, normalize_edges, torch) = _dependencies()
    rows = J.load_split("forty", "evaluation")
    dataset = "mini_node" if source == "node_low" else "mini_stiff"
    sim = next(row for row in rows if row[0].source_dataset.startswith(dataset)
               and int(row[0].source_sim_id) == index)
    run = (NODE_RUNS if source == "node_low" else STIFF_RUNS) / f"network_{index:05d}"
    network = run / "network.lmp"
    if not network.is_file():
        raise FileNotFoundError(network)
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = C.parse_lammps_data(lines)
    n = int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms")))
    atoms, atom_locations = C.original_atoms(lines, n)
    lower, box = C.original_box(lines)
    cached = sim[0]
    pairs = [tuple(sorted(map(int, pair))) for pair in cached.edge_index.T.tolist()]
    if len(pairs) != len(set(pairs)) or set(pairs) != set(bonds) or n != len(cached.x):
        raise ValueError(f"Physical/cache topology mismatch: {source}/{index}")
    k = np.asarray([coeff[bonds[pair]][1] for pair in pairs])
    cached_k = cached.reference_context_edge_attr[:, 3].numpy()
    k_error = float(np.max(np.abs(k - cached_k)))
    position_error = float(np.max(np.abs(atoms - cached.reference_context_positions[:, :2].numpy())))
    cached_lower = (cached.reference_box_center - cached.reference_box_half_extent).numpy()
    cached_box = (2 * cached.reference_box_half_extent).numpy()
    box_error = float(max(np.max(np.abs(lower - cached_lower)), np.max(np.abs(box - cached_box))))
    box_tolerance = float(4 * np.finfo(np.float32).eps * max(1., np.max(np.abs(lower)),
                           np.max(np.abs(box)), np.max(np.abs(cached_lower)), np.max(np.abs(cached_box))) + 5e-6)
    # Cached positions are equilibrated frame-zero dumps at six significant
    # digits. Coordinates above 10 have 10x larger decimal rounding intervals.
    position_gap = np.abs(atoms - cached.reference_context_positions[:, :2].numpy())
    tolerance = 5e-5 + 4.5e-5*(np.abs(atoms) >= 9.99995)
    if k_error > 5.1e-7 or np.any(position_gap > tolerance) or box_error > box_tolerance:
        raise ValueError(f"Physical/cache reference mismatch {source}/{index}: "
                         f"K={k_error}, position={position_error}, box={box_error}")
    physical = cached.clone()
    physical.x = torch.as_tensor(atoms, dtype=cached.x.dtype)
    physical.box = Box(float(lower[0]), float(lower[0] + box[0]),
                       float(lower[1]), float(lower[1] + box[1]), -.1, .1)
    raw = [physical]
    normalize_edges([raw], edge_multiplicity=1, edge_vector_dim=2)
    normalize_coordinates([raw], mode="position_normalization", pos_dim=2)
    sides, fixed, _, _ = boundary_constraints(raw[0], physical)
    ref = raw[0]
    model_planar = PlanarConstraints(ref.reference_context_positions[:, :2].numpy(),
                                     ref.edge_index.numpy(), box, .05)
    physical_planar = PlanarConstraints(atoms, ref.edge_index.numpy(), box, .05)
    zero = torch.zeros((n, 2), dtype=ref.x.dtype)
    if not valid_geometry(ref, physical, torch.zeros(len(ref.edge_attr)), zero, sides,
                          model_planar, ref.reference_context_positions[:, :2]):
        raise ValueError(f"Pristine model geometry invalid {source}/{index}")
    if physical_planar.blocked_nodes(atoms, atoms).any():
        raise ValueError(f"Pristine physical geometry invalid {source}/{index}")
    seed = int(cached.thermal_seed)
    if seed != 904298 + index or float(cached.temperature_K) != 1e-7:
        raise ValueError(f"Unexpected low-T seed/temperature {source}/{index}")
    # The mixed-temperature copy supplies the identical physical graph.
    # The original per-ID low-T node script carries the established force field,
    # equilibration, compression, dump cadence, temperature, and thermal seed.
    script = NODE_RUNS / f"network_{index:05d}" / "in.compression"
    text = script.read_text()
    expected = f"velocity all create 1e-07 {seed} mom yes rot yes dist gaussian"
    if text.count("run 20000") != 1 or text.count("run 299800") != 1 or expected not in text or \
       f"fix thermostat all langevin 1e-07 1e-07 10 {seed}" not in text or \
       "bond_style harmonic" not in text or "angle_style harmonic" not in text or \
       "pair_style none" not in text or "fix f2d all enforce2d" not in text:
        raise ValueError(f"Original low-T force field or script mismatch {source}/{index}")
    if source == "stiffness_low":
        stiff_script = (run / "in.compression").read_text()
        temperature, = [line.split()[3] for line in stiff_script.splitlines()
                        if line.startswith("velocity all create ")]
        if temperature not in {"0.01", "0.05", "0.1", "0.5", "1", "2"}:
            raise ValueError(f"Unknown mixed source temperature {index}")
        expected_stiff = text.replace("1e-07", temperature)
        if stiff_script != expected_stiff:
            raise ValueError(f"Mixed stiffness source has other force-field/protocol differences {index}")
    return dict(source=source, index=index, sim=sim, network=network, script=script,
                lines=lines, coeff=coeff, bonds=bonds, pairs=pairs, k=k, atoms=atoms,
                atom_locations=atom_locations, lower=lower, box=box, sides=sides,
                fixed=np.asarray(fixed, dtype=bool), ref=ref, physical=physical,
                model_planar=model_planar, physical_planar=physical_planar,
                scales=local_length_scales(ref),
                mean_rest=float(np.mean([row[2] for row in coeff.values()])),
                thermal_seed=seed, temperature_K=1e-7, source_network_sha256=sha(network),
                source_script_sha256=sha(script), reference_position_max_abs=position_error,
                reference_box_max_abs=box_error, reference_k_max_abs=k_error)


def verification_info(info: dict) -> dict:
    """Small JSON-safe input for separate final-verification workers."""
    return {key: info[key] for key in ("source", "index", "thermal_seed", "temperature_K",
            "source_network_sha256", "source_script_sha256")} | {
        "atoms": np.asarray(info["atoms"]).tolist(), "box": np.asarray(info["box"]).tolist(),
        "bonds": [list(pair) for pair in info["bonds"]],
        "sides": {key: list(map(int, value)) for key, value in info["sides"].items()}}


def export(info: dict, folder: str | Path, dx, dlogk) -> dict:
    """Write one original-seed 51-frame design; input log-K is never recentered."""
    folder = Path(folder)
    if (folder / "network.lmp").exists() or (folder / "in.compression").exists():
        raise FileExistsError(folder)
    delta = np.asarray(dx, dtype=float)
    logk = np.asarray(dlogk, dtype=float)
    atoms = np.asarray(info["atoms"])
    pairs = info["pairs"]
    if delta.shape != atoms.shape or logk.shape != (len(pairs),) or \
       not np.isfinite(delta).all() or not np.isfinite(logk).all():
        raise ValueError("Position/log-stiffness edit shape or finiteness")
    if np.any(delta[np.asarray(info["fixed"], dtype=bool)] != 0):
        raise ValueError("Fixed boundary node moved")
    edited_atoms = atoms + delta
    lower, box = np.asarray(info["lower"]), np.asarray(info["box"])
    if np.any(edited_atoms < lower - 1e-10) or np.any(edited_atoms > lower + box + 1e-10):
        raise ValueError("Edited atom left original periodic box")
    lines = list(info["lines"])
    for node in range(len(atoms)):
        if np.any(delta[node] != 0):
            loc = info["atom_locations"][node]
            fields = lines[loc].split()
            fields[4:6] = [f"{value:.10f}" for value in edited_atoms[node]]
            lines[loc] = " ".join(fields) + "\n"
            edited_atoms[node] = [float(value) for value in fields[4:6]]
    for slot, pair in enumerate(pairs):
        bond_type = info["bonds"][pair]
        line, old_k, old_rest = info["coeff"][bond_type]
        if np.any(delta[list(pair)] != 0):
            vector = edited_atoms[pair[1]] - edited_atoms[pair[0]]
            vector -= np.round(vector / box) * box
            rest = float(np.linalg.norm(vector))
        else:
            rest = old_rest
        new_k = old_k * math.exp(float(logk[slot]))
        if not np.isfinite(new_k) or new_k <= 0 or not np.isfinite(rest) or rest <= 0:
            raise ValueError(f"Invalid physical spring {pair}")
        if np.any(delta[list(pair)] != 0) or logk[slot] != 0:
            rounded_k = round(new_k, 10)
            if rounded_k <= 0:
                raise ValueError(f"Stiffness rounded to zero {pair}")
            lines[line] = f"{bond_type:7d}{rounded_k:14.10f}{rest:14.10f}\n"
    script = Path(info["script"]).read_text()
    if script.count("run 299800") != 1:
        raise ValueError("Expected exact original long run")
    folder.mkdir(parents=True, exist_ok=True)
    network = folder / "network.lmp"
    compression = folder / "in.compression"
    network.write_text("".join(lines))
    compression.write_text(script.replace("run 299800", "run 10000"))
    return {"network_sha256": sha(network), "script_sha256": sha(compression),
            "source_network_sha256": info["source_network_sha256"],
            "source_script_sha256": info["source_script_sha256"],
            "thermal_seed": info["thermal_seed"]}


def verify(folder: str | Path, info: dict) -> dict:
    """Run final-only low-T physics after the caller has frozen every design."""
    folder = Path(folder)
    network, script = folder / "network.lmp", folder / "in.compression"
    if not network.is_file() or not script.is_file():
        raise FileNotFoundError(folder)
    if sha(network) != info["network_sha256"]:
        raise ValueError("Frozen network hash changed")
    if sha(script) != info["script_sha256"]:
        raise ValueError("Frozen script hash changed")
    sys.path[:0] = [str(ROOT.parent / "lss-dependencies/MetaForge/src"), str(ROOT / "src")]
    from auxetic.thermal import read_lammps_dump
    from lss.engineering.planarity import PlanarConstraints
    measure_source = ROOT / "hpc/experiments/mini_temperature200_rc40_early/run_physical.py"
    spec = importlib.util.spec_from_file_location("lens_lowt_measure", measure_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = {"source": info["source"], "index": int(info["index"]), "host": platform.node(),
              "environment": sys.executable, "lammps_sha256": sha(LMP),
              "network_sha256": sha(network), "script_sha256": sha(script),
              "measure_sha256": sha(measure_source)}
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
        completed = subprocess.run([str(LMP), "-screen", "none", "-in", "in.compression"],
                                   cwd=folder, stdout=stdout, stderr=stderr, env=env,
                                   timeout=600, check=False)
    if completed.returncode:
        raise RuntimeError(f"LAMMPS exited {completed.returncode}")
    frames = read_lammps_dump(folder / "trajectory.lammpstrj")
    sides = {key: np.asarray(value, dtype=int) for key, value in info["sides"].items()}
    metrics, curve, positions, boxes = module.measure(frames, sides)
    result.update(metrics)
    for name in ("box", "boundary"):
        axial = "box_lx" if name == "box" else "boundary_width"
        transverse = "box_ly" if name == "box" else "boundary_height"
        x = curve[axial].to_numpy(float)
        y = curve[transverse].to_numpy(float)
        sx = np.polyfit(FIT, x[FIT] / x[0] - 1, 1)[0]
        sy = np.polyfit(FIT, y[FIT] / y[0] - 1, 1)[0]
        if abs(-sy / sx - metrics[f"p_{name}_fit_10_50"]) > 1e-10:
            raise ValueError(f"Historical {name} estimator disagreement")
        result.update({f"{name}_axial_slope_10_50": float(sx),
                       f"{name}_transverse_slope_10_50": float(sy),
                       f"{name}_axial_span_0_50": x.tolist(),
                       f"{name}_transverse_span_0_50": y.tolist()})
    lengths = np.column_stack((curve.box_lx.to_numpy(float), curve.box_ly.to_numpy(float)))
    edges = np.asarray(info["bonds"], dtype=int).T
    planar = PlanarConstraints(np.asarray(info["atoms"], dtype=float), edges, lengths[0], .05)
    bad = []
    for frame, (position, box) in enumerate(zip(positions, lengths)):
        planar.box = box
        planar.shifts = np.asarray([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * box
        winding = np.round((position[planar.edges[:, 1]] - position[planar.edges[:, 0]]) / box)
        if np.any(winding != planar.images):
            bad.append({"frame": frame, "reason": "periodic_winding"})
        elif len(planar.violating_pairs(position, enforce_clearance=False)):
            bad.append({"frame": frame, "reason": "crossing_or_overlap"})
    result.update(status="completed", valid=not bad, geometry_valid=not bad,
                  geometry_first_bad=bad[0] if bad else None, geometry_bad_frames=len(bad),
                  geometry_frames_checked=51, trajectory_sha256=sha(folder / "trajectory.lammpstrj"))
    return result
