"""Portable inputs and exact conditional edit route for matched low-T JEPA engineering."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_jepa_lowt_engineering_v1"
REFERENCE_INPUTS = Path(os.environ.get("LSS_ENGINEERING_REFERENCE_INPUTS",
    ROOT / "notebooks/results/paper_jepa_lowt_engineering_input_recovery/raw_low/mini_node_optimized_200_500/runs"))
PINNED_METAFORGE = ROOT.parent / "lss-dependencies/MetaForge/src"
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(PINNED_METAFORGE),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10")]

from graph_utils.box import Box
from lss.data import normalize_dataset_coordinates, normalize_dataset_edges
from lss.engineering.geometry import boundary_constraints, local_length_scales, valid_geometry
from lss.engineering.planarity import PlanarConstraints
from hpc.experiments.paper_jepa_lowt_v1 import core as J
from prepare_rc_physical import parse_lammps_data
from select_rc_node_geometry import original_atoms
from prepare_rc_node_geometry import original_box
from precision_packer import batch_delta_graphs

IDS = tuple(range(80, 120))
CAL = tuple(range(60, 80))
FRAMES = (1, 5, 10, 20, 50)
LMP = Path("/usr/bin/lmp")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def model_bundle():
    ae, norm, receipt = J.load_selected("forty", 123, device="cpu")
    ae.double().eval().requires_grad_(False)
    norm = {key: value.double() if isinstance(value, torch.Tensor) else value for key, value in norm.items()}
    return {"ae": ae, "normalizers": norm,
            "params": {"node_feature_mode": "normalized_delta", "edge_mode": "compact_stored"}}, receipt


@lru_cache(maxsize=1)
def simulations():
    rows = J.load_split("forty", "calibration") + J.load_split("forty", "evaluation")
    result = {int(sim[0].source_sim_id): sim for sim in rows if sim[0].source_dataset.startswith("mini_node")}
    if set(result) != set(CAL) | set(IDS):
        raise ValueError(f"Unexpected cached node identities: {sorted(result)}")
    return result


def standard_latent(index: int, frame: int) -> torch.Tensor:
    bundle, _ = model_bundle()
    return J.unmasked_latent(bundle["ae"], bundle["normalizers"], simulations()[index], frame).detach().double().reshape(-1)


def read_network(index: int) -> dict:
    sim = simulations()[index]
    source = REFERENCE_INPUTS / f"network_{index:05d}"
    network, script = source / "network.lmp", source / "in.compression"
    if not network.is_file() or not script.is_file():
        raise FileNotFoundError(source)
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_lammps_data(lines)
    n = int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms")))
    atoms, locations = original_atoms(lines, n)
    lower, box = original_box(lines)
    cached = copy.deepcopy(sim[0])
    physical = cached.clone()
    physical.x = torch.as_tensor(atoms, dtype=cached.x.dtype)
    physical.box = Box(float(lower[0]), float(lower[0] + box[0]),
                       float(lower[1]), float(lower[1] + box[1]), -.1, .1)
    raw = [physical]
    normalize_dataset_edges([raw], edge_multiplicity=1, edge_vector_dim=2)
    normalize_dataset_coordinates([raw], mode="position_normalization", pos_dim=2)
    ref = raw[0]
    sides, fixed, lo, hi = boundary_constraints(ref, physical)
    ordered_pairs = [tuple(sorted(map(int, pair))) for pair in cached.edge_index.T.tolist()]
    topology = set(ordered_pairs)
    if len(topology) != len(ordered_pairs) or topology != set(bonds) or n != len(cached.x) or \
       any(bonds[pair] not in coeff for pair in ordered_pairs):
        raise ValueError(f"Physical/cache topology mismatch {index}")
    graph_k = cached.reference_context_edge_attr[:, 3].numpy()
    pairs = ordered_pairs
    physical_k = np.asarray([coeff[bonds[p]][1] for p in pairs])
    if np.max(np.abs(graph_k - physical_k)) > 5.1e-7:
        raise ValueError(f"Physical/cache K mismatch {index}")
    reference_position_error = float(np.max(np.abs(
        atoms - cached.reference_context_positions[:, :2].numpy())))
    cached_lower = (cached.reference_box_center - cached.reference_box_half_extent).numpy()
    cached_box = (2 * cached.reference_box_half_extent).numpy()
    box_error = float(max(np.max(np.abs(lower - cached_lower)), np.max(np.abs(box - cached_box))))
    # Historical LAMMPS data are decimal text while cached boxes are float32.
    # Bound four float32 roundings at the observed coordinate scale and one
    # half-unit in the script's last printed decimal place.
    box_scale = float(max(1., np.max(np.abs(lower)), np.max(np.abs(box)),
                          np.max(np.abs(cached_lower)), np.max(np.abs(cached_box))))
    box_tolerance = float(4 * np.finfo(np.float32).eps * box_scale + 5e-6)
    if reference_position_error > 5e-5 or box_error > box_tolerance:
        raise ValueError(f"Physical/cache reference mismatch {index}: {reference_position_error}, {box_error}")
    model_planar = PlanarConstraints(ref.reference_context_positions[:, :2].numpy(),
                                     ref.edge_index.numpy(), box, .05)
    physical_planar = PlanarConstraints(atoms, ref.edge_index.numpy(), box, .05)
    zero = torch.zeros((n, 2), dtype=ref.x.dtype)
    if not valid_geometry(ref, physical, torch.zeros(len(ref.edge_attr)), zero, sides,
                          model_planar, ref.reference_context_positions[:, :2]):
        raise ValueError(f"Pristine model geometry invalid {index}")
    if physical_planar.blocked_nodes(atoms, atoms).any():
        raise ValueError(f"Pristine physical geometry invalid {index}")
    text = script.read_text()
    thermal_seed = int(sim[0].thermal_seed)
    if text.count("run 299800") != 1 or text.count("run 20000") != 1 or \
       not any(token in text for token in (f"velocity all create 1e-07 {thermal_seed}",
                                            f"velocity all create 0.0000001 {thermal_seed}")) or \
       not any(token in text for token in ("fix thermostat all langevin 1e-07 1e-07 ",
                                            "fix thermostat all langevin 0.0000001 0.0000001 ")):
        raise ValueError(f"Original script recipe mismatch {index}")
    return {"index": index, "sim": sim, "network": network, "script": script,
            "lines": lines, "coeff": coeff, "bonds": bonds, "atoms": atoms,
            "atom_locations": locations, "lower": lower, "box": box, "ref": ref,
            "physical": physical, "sides": sides, "fixed": fixed, "lo": lo, "hi": hi,
            "model_planar": model_planar, "physical_planar": physical_planar,
            "scales": local_length_scales(ref), "thermal_seed": thermal_seed,
            "reference_position_max_abs": reference_position_error, "reference_box_max_abs": box_error,
            "reference_box_tolerance": box_tolerance,
            "source_network_sha256": sha(network), "source_script_sha256": sha(script)}


def conditional_latent(info: dict, delta: torch.Tensor, frame: int,
                       delta_k: torch.Tensor | None = None) -> torch.Tensor:
    """Widened-JEPA latent with independent position and physical-K edits."""
    bundle, _ = model_bundle()
    sim = info["sim"]
    ref = sim[0]
    pairs = ref.edge_index.long()
    move = delta.double()
    change_k = (torch.zeros(pairs.shape[1], dtype=torch.float64) if delta_k is None else delta_k.double())
    if move.shape != (len(info["atoms"]), 2) or change_k.shape != (pairs.shape[1],):
        raise ValueError("Independent edit tensor shape mismatch")
    half = ref.reference_box_half_extent.double(); physical_box = 2 * half
    source = torch.as_tensor(info["atoms"], dtype=torch.float64)
    def minimum_image(position, box):
        vector = position[pairs[1]] - position[pairs[0]]
        vector = vector - torch.round(vector / box) * box
        return vector, vector.norm(dim=1)
    _, edited_rest = minimum_image(source + move, physical_box)
    if bool((edited_rest <= 0).any()) or not bool(torch.isfinite(change_k).all()):
        raise ValueError("Invalid independent edit")
    shifted = []
    for graph in sim[:frame + 1]:
        item = copy.copy(graph); baseline = graph.x.double(); item.x = baseline.clone()
        item.x[:, :2] = baseline[:, :2] + move / half
        if hasattr(graph, "pos") and isinstance(graph.pos, torch.Tensor): item.pos = item.x[:, :2]
        vector0, length0 = minimum_image(baseline[:, :2], graph.box_tensor.double())
        vector, length = minimum_image(item.x[:, :2], graph.box_tensor.double())
        stored = graph.edge_attr.double()
        item.edge_attr = torch.cat((stored[:, :2] + vector - vector0,
            (stored[:, 2] + length - length0)[:, None], (stored[:, 3] + change_k)[:, None]), 1)
        shifted.append(item)
    stored_ref = ref.reference_context_edge_attr.double()
    vector0, length0 = minimum_image(ref.reference_context_positions[:, :2].double(), physical_box)
    reference = ref.reference_context_positions[:, :2].double() + move
    vector, length = minimum_image(reference, physical_box)
    shifted[0].reference_context_positions = reference
    shifted[0].reference_context_edge_attr = torch.cat((stored_ref[:, :2] + vector - vector0,
        (stored_ref[:, 2] + length - length0)[:, None], (stored_ref[:, 3] + change_k)[:, None]), 1)
    packed = batch_delta_graphs([shifted], [(0, frame)], pos_dim=2, device="cpu",
        node_feature_mode="normalized_delta", edge_mode="compact_stored")
    norm, ae = bundle["normalizers"], bundle["ae"]
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    ref_edge = (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h0 = ae.encode_reference_graph(packed["ref_pos"], ref_edge, packed["edge_index"])
    flag = torch.zeros((len(node), 1), dtype=node.dtype)
    states = J.SPATIAL.S.encode_nodes(ae, torch.cat((node, flag), -1), h0,
                                      edge, packed["edge_index"])
    return ae.pool(states).reshape(-1)
