"""Isolated precision audit for the frozen intra-motion ranking gate.

The double packer is compiled from the current five feature assembly functions
with only their terminal float32 casts changed to float64. Production code and
saved ranking artifacts are never modified.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hpc/experiments/mini_temperature200_ae40_intra_motion10"))
import rank
import rank_nodes_v2 as v2
from lss.dynamics import simulation

IDS = (81, 82, 85, 87)
FRACTIONS = (1e-4, 3e-4, .001, .002, .005, .01)
OUT = ROOT / "notebooks/results/mini_temperature200_ae40_intra_motion10/diagnostic_precision"


def double_packer():
    namespace = vars(simulation).copy()
    for name in ("reference_positions_for_model", "compact_edge_features",
                 "compact_reference_edge_features", "frame_node_feature", "batch_delta_graphs"):
        original = getattr(simulation, name)
        source = inspect.getsource(original)
        assert ".float()" in source, name
        exec(compile(source.replace(".float()", ".double()"),
                     f"diagnostic-double-{name}", "exec"), namespace)
    return namespace["batch_delta_graphs"]


def cosine(a, b):
    return float((a*b).sum() / (a.norm()*b.norm()))


def main(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(4)
    recipe = json.loads((rank.old.MODEL / "recipe.json").read_text())
    bundle = rank.old._load_ae_cache(rank.old.MODEL / "ae.pt", recipe["config"], device="cpu")
    bundle["ae"].eval().double()
    for parameter in bundle["ae"].parameters():
        parameter.requires_grad_(False)
    bundle["normalizers"] = {k: v.double() if isinstance(v, torch.Tensor) else v
                             for k, v in bundle["normalizers"].items()}
    manifest = json.loads(rank.old.MANIFEST.read_text())
    record = manifest["datasets"]["stiffness_low"]["records"][index]
    assert rank.old.sha(Path(record["trajectory_path"])) == record["trajectory_sha256"]
    sim = rank.old.load_one(bundle, manifest, "stiffness_low", index)[:51]
    network = rank.old.ORIGINALS / f"network_{index:05d}" / "network.lmp"
    lines = network.read_text().splitlines(keepends=True)
    atoms, _ = rank.old.original_atoms(lines, len(sim[0].x))
    coeff, bonds = rank.old.parse_lammps_data(lines)
    pairs = [tuple(sorted(map(int, p))) for p in sim[0].edge_index.T.tolist()]
    assert set(pairs) == set(bonds)
    physical_k = np.asarray([coeff[bonds[p]][1] for p in pairs])
    physical_rest = np.asarray([coeff[bonds[p]][2] for p in pairs])
    assert np.max(abs(physical_k - sim[0].reference_context_edge_attr[:, 3].numpy())) <= 5.1e-7
    original_w = torch.tensor(physical_k*physical_rest, dtype=torch.float32)
    raw = copy.deepcopy(sim[0])
    raw.x = sim[0].reference_context_positions.clone()
    raw.edge_attr = sim[0].reference_context_edge_attr.clone()
    half = sim[0].reference_box_half_extent
    center = sim[0].reference_box_center
    raw.box = rank.Box(float(center[0]-half[0]), float(center[0]+half[0]),
                       float(center[1]-half[1]), float(center[1]+half[1]), -.1, .1)
    _, fixed, _, _ = rank.old.boundary_constraints(sim[0], raw)
    assert fixed.numel() == len(atoms)
    double_latent = types.FunctionType(v2.latent.__code__,
        {**vars(v2), "batch_delta_graphs": double_packer()}, "double_latent")
    routes = {"mixed": v2.latent, "double": double_latent}
    delta = torch.zeros((len(atoms), 2), dtype=torch.float32, requires_grad=True)
    z0 = {name: latent(bundle, sim, atoms, original_w, delta, 0)
          for name, latent in routes.items()}
    parity = {}
    for frame in (0,) + rank.FRAMES:
        measured = {name: latent(bundle, sim, atoms, original_w, delta, frame).detach()
                    for name, latent in routes.items()}
        parity[str(frame)] = float((measured["mixed"]-measured["double"]).abs().max())
    assert max(parity.values()) < 1e-5, parity
    gradients = {}
    tangents = {}
    for name, latent in routes.items():
        gg = []
        tt = {}
        for frame in rank.FRAMES:
            z = latent(bundle, sim, atoms, original_w, delta, frame)
            prev = latent(bundle, sim, atoms, original_w, delta, frame-1)
            tangent = (z-prev).detach()
            tangent = tangent / tangent.norm()
            tt[frame] = tangent
            gg.append(torch.autograd.grad((z-z0[name]).dot(tangent), delta, retain_graph=True)[0].detach())
        gradients[name] = torch.stack(gg)
        tangents[name] = tt
    movable = torch.where(~fixed)[0].tolist()
    count = math.ceil(.05*len(movable))
    scores = {name: gg.norm(dim=2).mean(0) for name, gg in gradients.items()}
    selected = {name: sorted(movable, key=lambda node: (-float(score[node]), node))[:count]
                for name, score in scores.items()}
    first = selected["mixed"][0]
    direction = gradients["mixed"].mean(0)[first]
    direction = direction / direction.norm()
    frozen_tangent = tangents["mixed"][10]
    mean_rest = float(physical_rest.mean())
    ladder = {}
    for name, latent in routes.items():
        analytic = float(gradients[name][rank.FRAMES.index(10), first].dot(direction))
        rows = []
        for fraction in FRACTIONS:
            epsilon = fraction*mean_rest
            vals = []
            for sign in (1, -1):
                trial = torch.zeros_like(delta)
                trial[first] = sign*epsilon*direction
                start = latent(bundle, sim, atoms, original_w, trial, 0)
                response = latent(bundle, sim, atoms, original_w, trial, 10)
                vals.append(float((response-start).dot(frozen_tangent)))
            numeric = (vals[0]-vals[1])/(2*epsilon)
            rows.append({"fraction": fraction, "epsilon": epsilon, "analytic": analytic,
                         "numeric": numeric, "abs_error": abs(numeric-analytic),
                         "relative_error": abs(numeric-analytic)/max(abs(analytic), 1e-30),
                         "within_original_gate": abs(numeric-analytic) <= max(1e-4, .05*abs(analytic))})
        ladder[name] = rows
    g_mixed = gradients["mixed"].reshape(-1)
    g_double = gradients["double"].reshape(-1)
    per_frame_cosines = {str(frame): cosine(gradients["mixed"][i], gradients["double"][i])
                         for i, frame in enumerate(rank.FRAMES)}
    payload = {
        "index": index, "source": "stiffness_low", "model_seed": 123,
        "model_sha256": rank.old.sha(rank.old.MODEL / "ae.pt"),
        "model_recipe_sha256": rank.old.sha(rank.old.MODEL / "recipe.json"),
        "trajectory_sha256": record["trajectory_sha256"], "network_sha256": rank.old.sha(network),
        "rank_script_sha256": rank.old.sha(Path(rank.__file__)),
        "anchored_route_sha256": rank.old.sha(Path(v2.__file__)),
        "simulation_sha256": rank.old.sha(Path(simulation.__file__)),
        "diagnostic_script_sha256": rank.old.sha(Path(__file__)),
        "zero_edit_max_abs_latent_difference": parity,
        "first_mixed_node": first, "mean_original_rest_length": mean_rest,
        "top_count": count, "selected_mixed": selected["mixed"],
        "selected_double": selected["double"],
        "top5_overlap": len(set(selected["mixed"]) & set(selected["double"])),
        "all_frame_gradient_cosine": cosine(g_mixed, g_double),
        "per_frame_gradient_cosine": per_frame_cosines,
        "frame10_first_node_gradient_cosine": cosine(gradients["mixed"][2, first], gradients["double"][2, first]),
        "frozen_frame10_tangent": frozen_tangent.tolist(),
        "frozen_first_direction": direction.tolist(),
        "ladder": ladder,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"network_{index:05d}.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: payload[k] for k in ("index", "first_mixed_node", "zero_edit_max_abs_latent_difference", "top5_overlap", "all_frame_gradient_cosine", "ladder")}, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
