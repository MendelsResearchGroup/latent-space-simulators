"""Encode the frozen physical trajectories with the frozen AE40."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"), str(ROOT / "hpc/experiments/mini_temperature200_frames500")]
from graph_utils.box import Box
from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.training import encode_frame_latent
from run_200md_rc_edge_sensitivity import grouped_springs, load_one
from prepare_rc_physical import dump, sha

OUT = ROOT / "notebooks/results/mini_temperature200_rc40_early"
MODEL = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
FRAMES = (1, 5, 10, 20, 50)


def geometry(position: torch.Tensor, box: torch.Tensor, edge_index: torch.Tensor):
    source, target = edge_index.long()
    vector = position[target] - position[source]
    vector = vector - torch.round(vector / box) * box
    return vector, torch.linalg.vector_norm(vector, dim=1)


def encoded_simulation(original, design, physical, group_index, original_k):
    with np.load(OUT / "runs" / design["design_id"] / "trajectory_0_50.npz") as data:
        positions = torch.as_tensor(data["positions"][:, :, :2].copy(), dtype=torch.float32)
        boxes = torch.as_tensor(data["boxes"][:, :4].copy(), dtype=torch.float32)
    if positions.shape != (51, original[0].x.size(0), 2) or boxes.shape != (51, 4):
        raise ValueError(f"Unexpected physical trajectory shape: {design['design_id']}")
    half = original[0].reference_box_half_extent[:2].float()
    center = original[0].reference_box_center[:2].float()
    edge_index = original[0].edge_index
    pairs, _, _ = grouped_springs(original)
    lookup = {pair: i for i, pair in enumerate(pairs)}
    stiffness = original_k.clone()
    for edit in design["changes"]:
        pair = (int(edit["node_i"]), int(edit["node_j"]))
        index = lookup[pair]
        if abs(float(stiffness[index]) - float(edit["baseline_k"])) > 2e-6:
            raise ValueError(f"Edited spring baseline mismatch: {pair}")
        stiffness[index] = float(edit["edited_k"])
    normalized = (positions - center) / half
    normalized_boxes = torch.stack(((boxes[:, 1] - boxes[:, 0]) / half[0],
                                    (boxes[:, 3] - boxes[:, 2]) / half[1]), dim=1)
    frames = []
    for frame in range(51):
        graph = copy.copy(original[frame])
        graph.x = original[frame].x.clone()
        graph.x[:, :2] = normalized[frame]
        xmin = (boxes[frame, 0] - center[0]) / half[0]
        xmax = (boxes[frame, 1] - center[0]) / half[0]
        ymin = (boxes[frame, 2] - center[1]) / half[1]
        ymax = (boxes[frame, 3] - center[1]) / half[1]
        graph.box = Box(float(xmin), float(xmax), float(ymin), float(ymax), -0.1, 0.1)
        graph.box_tensor = normalized_boxes[frame]
        vector, length = geometry(normalized[frame], normalized_boxes[frame], edge_index)
        graph.edge_attr = original[frame].edge_attr.clone()
        graph.edge_attr[:, :2] = vector
        graph.edge_attr[:, 2] = length
        frames.append(graph)
    ref = frames[0]
    physical_box = torch.stack((boxes[0, 1] - boxes[0, 0], boxes[0, 3] - boxes[0, 2]))
    physical_vector, physical_length = geometry(positions[0], physical_box, edge_index)
    ref.reference_context_positions = positions[0].clone()
    ref.reference_context_edge_attr = original[0].reference_context_edge_attr.clone()
    ref.reference_context_edge_attr[:, :2] = physical_vector
    ref.reference_context_edge_attr[:, 2] = physical_length
    ref.reference_context_edge_attr[:, 3] = stiffness[group_index]
    return frames


def main():
    torch.set_num_threads(1)
    amendment = json.loads((OUT / "ae_only_amendment.json").read_text())
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    completion = json.loads((OUT / "physical_completion.json").read_text())
    if amendment["frozen_designs_sha256"] != sha(OUT / "frozen_designs.json"):
        raise ValueError("Frozen designs changed")
    if amendment["ae_sha256"] != sha(MODEL / "ae.pt"):
        raise ValueError("AE checkpoint changed")
    if completion["conditions_total"] != 46:
        raise ValueError("Physical collection incomplete")
    recipe = json.loads((MODEL / "recipe.json").read_text())
    bundle = _load_ae_cache(MODEL / "ae.pt", recipe["config"], device="cpu")
    bundle["ae"].eval()
    manifest = json.loads(MANIFEST.read_text())
    original = load_one(bundle, manifest, "stiffness_low", 119)
    _, group_index, original_k = grouped_springs(original)
    physical = pd.read_csv(OUT / "physical_results.csv")
    valid = physical.groupby("design_id").valid.all().to_dict()
    designs = {row["design_id"]: row for row in frozen["designs"]}
    baseline_id = next(row["design_id"] for row in frozen["conditions"] if row["kind"] == "baseline")
    if not valid[baseline_id]:
        raise ValueError("Baseline physical trajectory invalid")
    routes = {}
    rows = []
    with torch.no_grad():
        for design_id, design in designs.items():
            if not valid.get(design_id, False):
                continue
            sim = encoded_simulation(original, design, physical, group_index, original_k)
            z = np.stack([encode_frame_latent(bundle["ae"], sim, t, pos_dim=2,
                node_feature_mode=bundle["params"]["node_feature_mode"],
                normalizers=bundle["normalizers"], device="cpu").detach().cpu().numpy().reshape(-1)
                for t in range(51)])
            if z.shape != (51, 2) or not np.isfinite(z).all():
                raise ValueError(f"Invalid latent route: {design_id}")
            if design_id == baseline_id:
                baseline_original = np.stack([encode_frame_latent(bundle["ae"], original, t, pos_dim=2,
                    node_feature_mode=bundle["params"]["node_feature_mode"],
                    normalizers=bundle["normalizers"], device="cpu").detach().cpu().numpy().reshape(-1)
                    for t in range(51)])
                parity = float(np.max(np.abs(z - baseline_original)))
                if parity > 1e-3:
                    ref = sim[0]
                    raise ValueError(f"Baseline encoder parity {parity}; reference position max {float((ref.reference_context_positions-original[0].reference_context_positions).abs().max())}; reference edge max {float((ref.reference_context_edge_attr-original[0].reference_context_edge_attr).abs().max())}; normalized x max {float((ref.x-original[0].x).abs().max())}; normalized edge max {float((ref.edge_attr-original[0].edge_attr).abs().max())}")
            routes[design_id] = z
            rows.extend({"design_id": design_id, "frame": t, "z0": float(z[t, 0]),
                         "z1": float(z[t, 1])} for t in range(51))
    base = routes[baseline_id]
    partner = load_one(bundle, manifest, "stiffness_low", 61)
    partner_z = encode_frame_latent(bundle["ae"], partner, 0, pos_dim=2,
        node_feature_mode=bundle["params"]["node_feature_mode"],
        normalizers=bundle["normalizers"], device="cpu").detach().cpu().numpy().reshape(-1)
    between = base[0] - partner_z
    between /= np.linalg.norm(between)
    tangent = {frame: base[frame] - base[frame - 1] for frame in FRAMES}
    tangent = {frame: direction / np.linalg.norm(direction) for frame, direction in tangent.items()}
    effects, curves = [], []
    for condition in frozen["conditions"]:
        if condition["kind"] == "baseline":
            continue
        design_id = condition["design_id"]
        row = {key: condition[key] for key in ("design_id", "objective", "kind", "trial", "polarity")}
        row["valid"] = bool(valid.get(design_id, False))
        if row["valid"]:
            z = routes[design_id]
            offset = z[0] - base[0]
            motion = (z - z[0]) - (base - base[0])
            row["initial_offset_norm"] = float(np.linalg.norm(offset))
            row["initial_offset_between_projection"] = float(offset @ between)
            row["motion_difference_rms_1_50"] = float(np.sqrt(np.mean(np.sum(motion[1:] ** 2, axis=1))))
            row["motion_difference_norm_50"] = float(np.linalg.norm(motion[50]))
            for frame in FRAMES:
                row[f"motion_tangent_projection_{frame}"] = float(motion[frame] @ tangent[frame])
            curves.extend({"design_id": design_id, "frame": t,
                "initial_offset_norm": row["initial_offset_norm"],
                "motion_difference_norm": float(np.linalg.norm(motion[t])),
                "motion_difference_z0": float(motion[t, 0]),
                "motion_difference_z1": float(motion[t, 1])} for t in range(51))
        effects.append(row)
    pd.DataFrame(rows).to_csv(OUT / "physical_latent_curves.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "physical_latent_effects.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "physical_latent_difference_curves.csv", index=False)
    dump(OUT / "physical_latent_completion.json", {
        "ae_sha256": sha(MODEL / "ae.pt"), "amendment_sha256": sha(OUT / "ae_only_amendment.json"),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
        "encoded_designs_valid": len(routes), "encoded_designs_total": len(designs),
        "encoded_arms_valid": sum(bool(row["valid"]) for row in effects),
        "encoded_arms_total": len(effects), "baseline_latent_max_abs_vs_original": parity,
        "curves_sha256": sha(OUT / "physical_latent_curves.csv"),
        "effects_sha256": sha(OUT / "physical_latent_effects.csv"),
        "encoder_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    main()
