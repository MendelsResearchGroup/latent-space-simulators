"""Read sealed high-goal originals and export position-only low-T verification inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hpc.experiments.lens_local_cv_v1 import physical


ROOT = Path(__file__).resolve().parents[3] / "notebooks/results/lens_high_goal_v1"
SOURCES = ("node_low", "stiffness_low")


def prepare(rank: int, source: str) -> tuple[dict, dict]:
    """Return the original physical graph and its sealed position-arm result."""
    if rank not in range(1, 11) or source not in SOURCES:
        raise ValueError(f"Undeclared rank/source: {rank}/{source}")
    folder = ROOT / f"rank{rank:02d}"
    freeze_path = folder / "freeze.json"
    freeze_hash = physical.sha(freeze_path)
    if json.loads((folder / "seal.json").read_text())["sha256"] != freeze_hash:
        raise ValueError(f"Broken rank seal: {rank}")
    designs = json.loads(freeze_path.read_text())["designs"]
    selected = [d for d in designs if d["source"] == source and d["method"] == "positions"]
    if len(selected) != 1 or selected[0]["status"] != "frozen":
        raise ValueError(f"Missing frozen position design: {rank}/{source}")
    design = selected[0]
    index = int(design["index"])
    result = [r for r in json.loads((folder / "changes.json").read_text())
              if r["source"] == source and r["index"] == index and r["method"] == "positions"]
    if len(result) != 1 or result[0]["freeze_sha256"] != freeze_hash:
        raise ValueError(f"Missing sealed position result: {rank}/{source}")
    result = result[0]
    if result["status"] != "completed" or not result["valid"]:
        raise ValueError(f"Invalid sealed position result: {rank}/{source}")
    locked = design["verification"]
    network = (physical.NODE_RUNS if source == "node_low" else physical.STIFF_RUNS) / f"network_{index:05d}" / "network.lmp"
    script = physical.NODE_RUNS / f"network_{index:05d}" / "in.compression"
    if locked["source"] != source or locked["index"] != index or locked["thermal_seed"] != 904298 + index or locked["temperature_K"] != 1e-7:
        raise ValueError("Frozen source/index/thermal identity changed")
    if physical.sha(network) != locked["source_network_sha256"] or physical.sha(script) != locked["source_script_sha256"]:
        raise ValueError("Frozen network or script hash changed")
    lines = network.read_text().splitlines(keepends=True)
    n = len(locked["atoms"])
    if int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms"))) != n:
        raise ValueError("Atom count changed")
    atom_header = next(i for i, line in enumerate(lines) if line.startswith("Atoms #"))
    atom_locations = {}
    atoms = np.empty((n, 2), dtype=float)
    for line in range(atom_header + 2, atom_header + 2 + n):
        fields = lines[line].split()
        node = int(fields[0]) - 1
        if node in atom_locations or node not in range(n):
            raise ValueError("Duplicate/out-of-range atom ID")
        atom_locations[node] = line
        atoms[node] = [float(fields[4]), float(fields[5])]
    if len(atom_locations) != n:
        raise ValueError("Missing atom ID")
    def bounds(axis):
        fields = next(line.split() for line in lines if line.strip().endswith(f"{axis}lo {axis}hi"))
        return float(fields[0]), float(fields[1])
    x0, x1 = bounds("x")
    y0, y1 = bounds("y")
    lower, box = np.asarray([x0, y0]), np.asarray([x1 - x0, y1 - y0])
    def section(name):
        start = next(i for i, line in enumerate(lines) if line.startswith(name + " ")) + 2
        rows = []
        while start < len(lines) and lines[start].strip():
            rows.append((start, lines[start].split()))
            start += 1
        return rows
    coeff = {int(row[0]): (line, float(row[1]), float(row[2]))
             for line, row in section("Bond Coeffs")}
    bonds = {tuple(sorted((int(row[2]) - 1, int(row[3]) - 1))): int(row[1])
             for _, row in section("Bonds")}
    if len(coeff) != len(bonds) or set(coeff) != set(bonds.values()):
        raise ValueError("Bond type mapping changed")
    pairs = np.asarray(list(bonds), dtype=int).reshape(-1, 2)
    k = np.asarray([coeff[bonds[tuple(pair)]][1] for pair in pairs])
    if not np.array_equal(np.sort(np.asarray(design["k"])), np.sort(k)):
        raise ValueError("Frozen position arm changed stiffness")
    if not np.array_equal(np.asarray(locked["atoms"]), atoms):
        raise ValueError("Frozen atom order/positions changed")
    if not np.array_equal(np.asarray(locked["box"]), box):
        raise ValueError("Frozen box changed")
    if set(bonds) != {tuple(sorted(map(int, pair))) for pair in locked["bonds"]}:
        raise ValueError("Frozen bond indexing changed")
    sides = {key: list(map(int, value)) for key, value in locked["sides"].items()}
    fixed = np.zeros(n, dtype=bool)
    fixed[np.asarray([node for side in sides.values() for node in side], dtype=int)] = True
    text = script.read_text()
    seed = 904298 + index
    if text.count("run 299800") != 1 or text.count("run 20000") != 1 or \
       f"velocity all create 1e-07 {seed} mom yes rot yes dist gaussian" not in text or \
       f"fix thermostat all langevin 1e-07 1e-07 10 {seed}" not in text:
        raise ValueError("Low-T script changed")
    info = dict(source=source, index=index, network=network, script=script, lines=lines,
                coeff=coeff, bonds=bonds, pairs=pairs, k=k, atoms=atoms,
                atom_locations=atom_locations, lower=lower, box=box, sides=sides,
                fixed=fixed, mean_rest=float(np.mean([row[2] for row in coeff.values()])),
                thermal_seed=seed, temperature_K=1e-7,
                source_network_sha256=locked["source_network_sha256"],
                source_script_sha256=locked["source_script_sha256"])
    info["original_stem"] = f"{source}_{index:05d}"
    info["original_path"] = str(info["network"])
    info["original_sha256"] = info["source_network_sha256"]
    info["freeze_source_sha256"] = freeze_hash
    prior = dict(index=index, source=source,
                 boundary_original=float(result["boundary_original"]),
                 box_original=float(result["box_original"]),
                 ensemble_position_reduction=float(result["boundary_original"] - result["boundary_edited"]),
                 freeze_source_sha256=freeze_hash)
    return info, prior


def export(info: dict, folder: Path, dx: np.ndarray) -> dict:
    """Export an original-K position edit using the established low-T script."""
    delta = np.asarray(dx, dtype=float)
    if delta.shape != np.asarray(info["atoms"]).shape or not np.isfinite(delta).all():
        raise ValueError("Invalid position edit")
    if np.any(delta[np.asarray(info["fixed"], dtype=bool)]):
        raise ValueError("Fixed boundary moved")
    export_info = dict(info, pairs=[tuple(map(int, pair)) for pair in info["pairs"]])
    receipt = physical.export(export_info, folder, delta, np.zeros(len(info["pairs"])))
    verification = physical.verification_info(info)
    verification.update(receipt)
    return verification
