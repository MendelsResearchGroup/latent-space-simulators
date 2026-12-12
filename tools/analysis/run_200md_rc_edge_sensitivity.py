"""Frozen two-network physical-stiffness sensitivity pilot, stage 1."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]

from lss.dynamics.capacity import load_experiment_bundle
from lss.data import normalize_dataset_edges, normalize_dataset_coordinates, tag_simulation_source
from lss.dynamics.simulation import batch_delta_graphs
from lss.dynamics.training import encode_frame_latent

BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
MODEL = BASE / "joint_low"
OUT = ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity"
TARGETS = {"stiffness_low": 119, "node_low": 93}
FRAMES = (1, 5, 10, 20)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load_one(bundle, manifest, source, index):
    record = manifest["datasets"][source]["records"][index]
    if int(record["source_index"]) != index:
        raise ValueError(f"Manifest ID mismatch for {source}/{index}")
    sim = list(torch.load(record["trajectory_path"], map_location="cpu", weights_only=False))[:500]
    if len(sim) != 500:
        raise ValueError(f"Expected 500 frames for {source}/{index}")
    normalize_dataset_edges([sim], edge_multiplicity=int(bundle["params"].get("edge_multiplicity",1)),
                            edge_vector_dim=int(bundle["params"].get("edge_vector_dim",2)))
    normalize_dataset_coordinates([sim], mode="position_normalization", pos_dim=2)
    tag_simulation_source(sim, source)
    for graph in sim:
        graph.source_sim_id = index
    return sim


def grouped_springs(sim):
    graph = sim[0]
    groups = {}
    for i, (a, b) in enumerate(graph.edge_index.T.tolist()):
        groups.setdefault(tuple(sorted((a, b))), []).append(i)
    pairs = sorted(groups)
    physical = getattr(graph, "reference_context_edge_attr", graph.edge_attr)
    physical_k = physical[:, 3].detach().float()
    stored_k = graph.edge_attr[:, 3].detach().float()
    # Their coordinate normalizations differ, but each orientation must agree.
    for pair, indices in groups.items():
        if (physical_k[indices] - physical_k[indices[0]]).abs().max() > 1e-5:
            raise ValueError(f"Physical stiffness mismatch at {pair}")
        if (stored_k[indices] - stored_k[indices[0]]).abs().max() > 1e-5:
            raise ValueError(f"Stored stiffness mismatch at {pair}")
    directed_to_group = torch.tensor([pairs.index(tuple(sorted(pair))) for pair in graph.edge_index.T.tolist()])
    values = torch.tensor([float(physical_k[groups[p][0]]) for p in pairs])
    return pairs, directed_to_group, values


def latent_at(bundle, sim, frame, theta, group_index, physical_k):
    params, norm = bundle["params"], bundle["normalizers"]
    packed = batch_delta_graphs([sim], [(0, frame)], pos_dim=2, device="cpu",
                                node_feature_mode=params["node_feature_mode"], edge_mode=params["edge_mode"])
    if params["edge_mode"] != "compact_stored":
        raise ValueError("Protocol assumes compact_stored edge mode")
    ref = packed["ref_edge_attr"].clone()
    # Ref channel 3 is physical stiffness; current channel 3 is stretch.
    ref[:, 3] = physical_k[group_index] * torch.exp(theta[group_index])
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    ref = (ref - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    z, _ = bundle["ae"].encode(node, packed["ref_pos"], edge, ref,
                                packed["edge_index"], packed["batch"])
    return z[0]


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    bundle["ae"].eval()
    for p in bundle["ae"].parameters():
        p.requires_grad_(False)
    rows, summary = [], []
    initial_table = pd.read_csv(MODEL / "test/low_temperature_latents.csv")
    for source, index in TARGETS.items():
        sim = load_one(bundle, manifest, source, index)
        pairs, group_index, k = grouped_springs(sim)
        editable = k > 0
        theta0 = torch.zeros(len(pairs))
        z0 = latent_at(bundle, sim, 0, theta0, group_index, k).detach()
        z0_standard = encode_frame_latent(bundle["ae"], sim, 0, pos_dim=2,
                                         node_feature_mode=bundle["params"]["node_feature_mode"],
                                         normalizers=bundle["normalizers"], device="cpu").detach()
        parity_error = float((z0-z0_standard).abs().max())
        if parity_error > 1e-5:
            raise ValueError(f"Physical stiffness route disagrees with standard encoder: {parity_error}")
        frozen_match = initial_table.loc[(initial_table.source == source) &
                                         (initial_table.trajectory_id == index) &
                                         (initial_table.frame == 0)]
        if len(frozen_match) != 1:
            raise ValueError("Missing frozen frame-zero latent")
        frozen_z0 = torch.tensor(frozen_match[["z0","z1"]].iloc[0].to_numpy(float), dtype=z0.dtype)
        frozen_parity = float((z0-frozen_z0).abs().max())
        if frozen_parity > 1e-5:
            raise ValueError(f"Raw trajectory route disagrees with saved frozen latent: {frozen_parity}")
        candidates = []
        for partner_id in range(40, 80):
            match = initial_table.loc[(initial_table.source == source) &
                                      (initial_table.trajectory_id == partner_id) &
                                      (initial_table.frame == 0)]
            if len(match) != 1:
                raise ValueError(f"Expected one frozen latent for partner {source}/{partner_id}")
            zp = torch.tensor(match[["z0", "z1"]].iloc[0].to_numpy(float), dtype=z0.dtype)
            candidates.append((float(torch.linalg.vector_norm(z0-zp)), partner_id, zp))
        distance, partner_id, partner_z = min(candidates, key=lambda x: (x[0], x[1]))
        inter_vec = z0 - partner_z
        inter_vec /= torch.linalg.vector_norm(inter_vec)
        zs = {t: latent_at(bundle, sim, t, theta0, group_index, k).detach() for t in (0, *FRAMES)}
        tangent = {}
        for t in FRAMES:
            previous = latent_at(bundle, sim, t-1, theta0, group_index, k).detach()
            direction = zs[t] - previous
            tangent[t] = direction / torch.linalg.vector_norm(direction)
        theta = torch.zeros(len(pairs), requires_grad=True)
        z_ref = latent_at(bundle, sim, 0, theta, group_index, k)
        z0_grad = torch.autograd.grad(z_ref.dot(inter_vec), theta, retain_graph=True)[0].detach()
        intra_grads = []
        for t in FRAMES:
            z = latent_at(bundle, sim, t, theta, group_index, k)
            projected = (z-z_ref).dot(tangent[t])
            intra_grads.append(torch.autograd.grad(projected, theta, retain_graph=True)[0].detach())
        intra = torch.stack(intra_grads)
        scores = {"intra": intra.abs().mean(0), "inter": z0_grad.abs()}
        signed = {"intra": intra.mean(0), "inter": z0_grad}
        selected = {}
        for objective in ("intra", "inter"):
            ranked = sorted((i for i in range(len(pairs)) if editable[i]),
                            key=lambda i: (-float(scores[objective][i]), pairs[i]))
            n = math.ceil(0.01 * len(ranked))
            selected[objective] = set(ranked[:n])
            for i, pair in enumerate(pairs):
                rows.append({"source": source, "trajectory_id": index, "partner_id": partner_id,
                             "objective": objective, "node_i": pair[0], "node_j": pair[1],
                             "physical_k": float(k[i]), "editable": bool(editable[i]),
                             "score": float(scores[objective][i]), "signed_gradient": float(signed[objective][i]),
                             "selected": i in selected[objective],
                             **{f"frame{t}_gradient": float(intra[j,i]) for j,t in enumerate(FRAMES)}})
            # Check physical-log-k derivative against a central difference.
            chosen = ranked[0]
            eps = .001
            displacements = []
            for sign in (-1, 1):
                pert = theta0.clone(); pert[chosen] = sign * eps
                z_pert = latent_at(bundle, sim, 0, pert, group_index, k)
                if objective == "intra":
                    z_pert = latent_at(bundle, sim, 10, pert, group_index, k) - z_pert
                    scalar = z_pert.dot(tangent[10])
                    analytic = float(intra[FRAMES.index(10),chosen])
                else:
                    scalar = z_pert.dot(inter_vec)
                    analytic = float(z0_grad[chosen])
                displacements.append(float(scalar))
            numerical = (displacements[1]-displacements[0])/(2*eps)
            summary.append({"source": source, "trajectory_id": index, "partner_id": partner_id,
                            "partner_distance": distance, "objective": objective,
                            "standard_encoder_parity_max_abs": parity_error,
                            "saved_latent_parity_max_abs": frozen_parity,
                            "editable_springs": len(ranked), "top_count": n,
                            "top_pairs": [pairs[i] for i in ranked[:n]],
                            "finite_diff_analytic": analytic, "finite_diff_numeric": numerical,
                            "finite_diff_abs_error": abs(analytic-numerical),
                            "tangent_inter_cosine": {str(t): float(tangent[t].dot(inter_vec)) for t in FRAMES}})
        overlap = len(selected["intra"] & selected["inter"])
        for record in summary[-2:]:
            record["top_overlap"] = overlap
    pd.DataFrame(rows).to_csv(OUT / "edge_gradients.csv", index=False)
    (OUT / "selection.json").write_text(json.dumps(summary, indent=2)+"\n")
    (OUT / "provenance.json").write_text(json.dumps({
        "protocol_sha256": sha(OUT / "protocol.json"),
        "script_sha256": sha(Path(__file__)),
        "ae_sha256": sha(MODEL / "ae.pt"),
        "propagator_sha256": sha(MODEL / "propagator.pt"),
        "manifest_sha256": sha(BASE / "data_manifest.json"),
        "job_id": os.environ.get("PBS_JOBID")}, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
