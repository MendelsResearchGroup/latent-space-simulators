"""Fresh low-temperature LENS inputs reconstructed from original LAMMPS files."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hpc.experiments.lens_local_cv_v1 import physical as prior


def load_original(source: str, index: int, folder: Path) -> dict:
    """Load a new original network and its 51-frame baseline, without a cache."""
    if source not in ("node_low", "stiffness_low") or type(index) is not int or index < 200:
        raise ValueError(f"Fresh low-T source/ID required: {source}/{index}")
    folder = Path(folder)
    network, script, trajectory = (folder / name for name in
                                   ("network.lmp", "in.compression", "trajectory.lammpstrj"))
    for path in (network, script, trajectory):
        if not path.is_file():
            raise FileNotFoundError(path)
    (C, _, boundary_constraints, local_length_scales, valid_geometry, PlanarConstraints,
     Box, normalize_coordinates, normalize_edges, torch) = prior._dependencies()
    from auxetic.thermal import read_lammps_dump
    from torch_geometric.data import Data

    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = C.parse_lammps_data(lines)
    n = int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms")))
    atoms, atom_locations = C.original_atoms(lines, n)
    lower, box = C.original_box(lines)
    pairs = sorted(bonds)
    if len(pairs) != len(bonds) or any(bonds[pair] not in coeff for pair in pairs):
        raise ValueError(f"Invalid original network topology: {source}/{index}")
    k = np.asarray([coeff[bonds[pair]][1] for pair in pairs])
    if not np.isfinite(atoms).all() or not np.isfinite(k).all() or np.any(k <= 0) or np.any(box <= 0):
        raise ValueError(f"Invalid original network coordinates or springs: {source}/{index}")

    seed = 904298 + index
    text = script.read_text()
    expected = f"velocity all create 1e-07 {seed} mom yes rot yes dist gaussian"
    if (text.count("run 20000") != 1 or text.count("run 299800") != 1 or
        expected not in text or
        f"fix thermostat all langevin 1e-07 1e-07 10 {seed}" not in text or
        "bond_style harmonic" not in text or "angle_style harmonic" not in text or
        "pair_style none" not in text or "fix f2d all enforce2d" not in text or
        "read_data network.lmp" not in text):
        raise ValueError(f"Original low-T force field or script mismatch: {source}/{index}")

    frames = read_lammps_dump(trajectory)
    if len(frames) != 51 or [int(frame["step"]) for frame in frames] != list(range(0, 10001, 200)):
        raise ValueError(f"Expected 51 baseline frames at 200-step cadence: {source}/{index}")
    edge_index = torch.as_tensor(np.asarray(pairs, dtype=np.int64).T.copy())
    stiffness = torch.as_tensor(k, dtype=torch.float32).reshape(-1, 1)
    sim = []
    for frame in frames:
        position = np.asarray(frame["positions"], dtype=float)
        xlo, xhi, ylo, yhi = map(float, frame["box"])
        lengths = np.asarray([xhi - xlo, yhi - ylo])
        if position.shape != atoms.shape or not np.isfinite(position).all() or not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError(f"Invalid baseline frame {frame['step']}: {source}/{index}")
        x = torch.as_tensor(position, dtype=torch.float32)
        vector = x[edge_index[1]] - x[edge_index[0]]
        size = torch.as_tensor(lengths, dtype=torch.float32)
        vector -= torch.round(vector / size) * size
        length = torch.linalg.vector_norm(vector, dim=1, keepdim=True)
        graph = Data(x=x, edge_index=edge_index.clone(),
                     edge_attr=torch.cat((vector, length, stiffness), dim=1),
                     box=Box(xlo, xhi, ylo, yhi, -.1, .1))
        graph.time = int(frame["step"])
        graph.temperature = graph.temperature_K = 1e-7
        graph.thermal_seed = seed
        graph.source_dataset = "mini_node" if source == "node_low" else "mini_stiff"
        graph.source_name = source
        graph.source_index = graph.source_sim_id = index
        graph.lj_active = False
        graph.lj_epsilon = graph.lj_sigma = graph.lj_cutoff = 0.0
        graph.lj_exclude_bonded = True
        sim.append(graph)
    normalize_edges([sim], edge_multiplicity=1, edge_vector_dim=2)
    normalize_coordinates([sim], mode="position_normalization", pos_dim=2)

    physical = sim[0].clone()
    physical.x = torch.as_tensor(atoms, dtype=sim[0].x.dtype)
    physical.box = Box(float(lower[0]), float(lower[0] + box[0]),
                       float(lower[1]), float(lower[1] + box[1]), -.1, .1)
    raw = [physical]
    normalize_edges([raw], edge_multiplicity=1, edge_vector_dim=2)
    normalize_coordinates([raw], mode="position_normalization", pos_dim=2)
    ref = raw[0]
    sides, fixed, _, _ = boundary_constraints(ref, physical)
    model_planar = PlanarConstraints(ref.reference_context_positions[:, :2].numpy(),
                                     ref.edge_index.numpy(), box, .05)
    physical_planar = PlanarConstraints(atoms, ref.edge_index.numpy(), box, .05)
    zero = torch.zeros((n, 2), dtype=ref.x.dtype)
    if not valid_geometry(ref, physical, torch.zeros(len(ref.edge_attr)), zero, sides,
                          model_planar, ref.reference_context_positions[:, :2]):
        raise ValueError(f"Pristine model geometry invalid: {source}/{index}")
    if physical_planar.blocked_nodes(atoms, atoms).any():
        raise ValueError(f"Pristine physical geometry invalid: {source}/{index}")
    return dict(source=source, index=index, sim=sim, network=network, script=script,
                lines=lines, coeff=coeff, bonds=bonds, pairs=pairs, k=k, atoms=atoms,
                atom_locations=atom_locations, lower=lower, box=box, sides=sides,
                fixed=np.asarray(fixed, dtype=bool), ref=ref, physical=physical,
                model_planar=model_planar, physical_planar=physical_planar,
                scales=local_length_scales(ref),
                mean_rest=float(np.mean([row[2] for row in coeff.values()])),
                thermal_seed=seed, temperature_K=1e-7,
                source_network_sha256=prior.sha(network), source_script_sha256=prior.sha(script),
                source_trajectory_sha256=prior.sha(trajectory),
                reference_position_max_abs=0.0, reference_box_max_abs=0.0,
                reference_k_max_abs=0.0)
