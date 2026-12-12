"""Frozen-AE response to the saved additive stiffness-119 interventions.

Observed positions are held fixed; only physical reference stiffness is edited.
This is a model sensitivity test, not an autonomous or physical response forecast.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"), str(ROOT / "tools/analysis")]

from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.position_evaluation import _pref
from lss.dynamics.simulation import compact_reference_edge_features, reference_positions_for_model
from lss.dynamics.training import decode_latent_positions, encode_frame_latent
from run_200md_rc_edge_sensitivity import BASE, MODEL, OUT as RC_OUT, grouped_springs, load_one, sha

OUT = RC_OUT / "fast_model_edits_additive05"
FROZEN = RC_OUT / "additive_mean05"
FRAMES = tuple(range(21))


def encode(bundle, sim, frame):
    return encode_frame_latent(bundle["ae"], sim, frame, pos_dim=2,
                               node_feature_mode=bundle["params"]["node_feature_mode"],
                               normalizers=bundle["normalizers"], device="cpu").detach()


def edited_reference(sim, pairs, group_index, k, edits):
    lookup = {pair: i for i, pair in enumerate(pairs)}
    delta = torch.zeros_like(k)
    for item in edits:
        pair = (int(item["node_i"]), int(item["node_j"]))
        i = lookup[pair]
        if abs(float(k[i]) - float(item["baseline_k"])) > 2e-6:
            raise ValueError(f"Saved original K differs from trajectory for {pair}")
        delta[i] = float(item["actual_delta_k"])
        if abs(float(k[i] + delta[i]) - float(item["edited_k"])) > 2e-6:
            raise ValueError(f"Saved edited K differs from trajectory route for {pair}")
    new_k = k + delta
    if float(new_k.min()) < -2e-6:
        raise ValueError("Negative edited physical stiffness")
    new_k = new_k.clamp_min(0)
    actual_delta = new_k - k
    ref = copy.copy(sim[0])
    ref.reference_context_edge_attr = sim[0].reference_context_edge_attr.clone()
    ref.reference_context_edge_attr[:, 3] = new_k[group_index].to(ref.reference_context_edge_attr.dtype)
    edited = list(sim)
    edited[0] = ref
    return edited, actual_delta


def decoder_context(bundle, sim):
    ref, norm, ae = sim[0], bundle["normalizers"], bundle["ae"]
    ref_pos = reference_positions_for_model(ref, pos_dim=2, device="cpu")
    raw = compact_reference_edge_features(ref, pos_dim=2, device="cpu")
    edge = (raw - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h0 = ae.encode_reference_graph(ref_pos, edge, ref.edge_index.long())
    return h0.detach()


def decode(bundle, decoder, sim, z, h0):
    norm, mode = bundle["normalizers"], bundle["params"]["ae_target_mode"]
    model_ref = sim[0].x[:, :2].double()
    batch = torch.zeros(model_ref.shape[0], dtype=torch.long)
    target = decoder.decode(z.double().unsqueeze(0), h0.double(), batch)
    target = target * norm["target_std"].double() + norm["target_mean"].double()
    if mode in ("position", "positions"):
        xy = target
    elif mode in {"normalized_delta", "self_normalized_delta", "relative_delta",
                  "normalized_delta_velocity_acceleration", "displacement_velocity_acceleration",
                  "kinematic_state", "normalized_delta_velocity_history3",
                  "displacement_velocity_history3", "modular_history3"}:
        scale = (model_ref.max(0).values - model_ref.min(0).values).clamp_min(1e-6)
        xy = model_ref + target[:, :2] * scale.reshape(1, -1)
    else:
        xy = model_ref + target
    half = sim[0].reference_box_half_extent[:2].double().numpy()
    center = sim[0].reference_box_center[:2].double().numpy()
    return xy.detach().numpy() * half + center


def transverse_strain(xy, sides, height):
    return float((xy[sides["top"], 1].mean() - xy[sides["bottom"], 1].mean()) / height - 1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    frozen = json.loads((FROZEN / "frozen_designs.json").read_text())
    selection = json.loads((FROZEN / "frozen_selection.json").read_text())
    if selection["partner_id"] != 72 or len(frozen["conditions"]) != 46:
        raise ValueError("Frozen selection or condition count changed")
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    bundle["ae"].eval()
    if bundle["ae"].edge_mode != "compact_stored":
        raise ValueError("Frozen probe requires compact_stored edge mode")
    for p in bundle["ae"].parameters():
        p.requires_grad_(False)
    decoder = copy.deepcopy(bundle["ae"]).double().eval()
    sim = load_one(bundle, manifest, "stiffness_low", 119)
    pairs, group_index, k = grouped_springs(sim)
    pref, inversion_error = _pref(sim[0])
    sides = directional_side_indices_from_box(pref, quantile=.10)
    p0 = pref.x[:, :2].numpy()
    height = float(p0[sides["top"], 1].mean() - p0[sides["bottom"], 1].mean())
    design_by_id = {d["design_id"]: d for d in frozen["designs"]}
    if len(design_by_id) != 45:
        raise ValueError("Expected 45 unique frozen designs")
    curves, metrics = [], []
    with torch.no_grad():
        original_z = np.stack([encode(bundle, sim, t).numpy() for t in FRAMES])
        saved = pd.read_csv(MODEL / "test/low_temperature_latents.csv")
        saved0 = saved.loc[(saved.source == "stiffness_low") & (saved.trajectory_id == 119) & (saved.frame == 0)]
        if len(saved0) != 1:
            raise ValueError("Missing saved baseline latent")
        baseline_parity = float(np.max(np.abs(original_z[0] - saved0[["z0", "z1"]].iloc[0].to_numpy(float))))
        if baseline_parity > 1e-5:
            raise ValueError(f"Saved latent parity failure: {baseline_parity}")
        context_original = decoder_context(bundle, sim)
        baseline_xy = np.stack([decode(bundle, decoder, sim, torch.from_numpy(z), context_original) for z in original_z])
        canonical = decode_latent_positions(bundle["ae"], sim, torch.from_numpy(original_z[5]), 5,
                                            pos_dim=2, ae_target_mode=bundle["params"]["ae_target_mode"],
                                            normalizers=bundle["normalizers"], device="cpu")
        half = sim[0].reference_box_half_extent[:2].double().numpy()
        center = sim[0].reference_box_center[:2].double().numpy()
        decode_parity = float(np.max(np.abs(baseline_xy[5] - (canonical.double().numpy() * half + center))))
        if decode_parity > 1e-6:
            raise ValueError(f"Cached decoder parity failure: {decode_parity}")
        base_eps = np.asarray([transverse_strain(x, sides, height) for x in baseline_xy])
        for condition in frozen["conditions"]:
            design = design_by_id[condition["design_id"]]
            edited, delta = edited_reference(sim, pairs, group_index, k, design["changes"])
            if condition["kind"] == "baseline" and torch.any(delta != 0):
                raise ValueError("Baseline has nonzero edit")
            z = np.stack([encode(bundle, edited, t).numpy() for t in FRAMES])
            context_edited = decoder_context(bundle, edited)
            if condition["kind"] == "baseline" and float(np.max(np.abs(z-original_z))) > 1e-6:
                raise ValueError("Zero-edit latent route changed")
            path = (z-z[0])-(original_z-original_z[0])
            for mode, context in (("fixed_context", context_original), ("edited_context", context_edited)):
                xy = np.stack([decode(bundle, decoder, sim, torch.from_numpy(v), context) for v in z])
                eps = np.asarray([transverse_strain(x, sides, height) for x in xy])
                if not np.isfinite(xy).all() or not np.isfinite(z).all():
                    raise ValueError(f"Nonfinite output for {condition['design_id']}")
                tag = {key: condition[key] for key in ("design_id", "kind", "objective", "trial", "polarity")}
                metrics.append({**tag, "mode": mode, "initial_latent_shift": float(np.linalg.norm(z[0]-original_z[0])),
                                "latent_path_rms": rms(np.linalg.norm(path, axis=1)),
                                "position_rms": rms(np.linalg.norm(xy-baseline_xy, axis=2)),
                                "transverse_strain_rms": rms(eps-base_eps),
                                "edit_l2_k": float(torch.linalg.vector_norm(delta)),
                                "zeroed_springs": int(torch.sum((k>0)&(k+delta<=0)).item())})
                for frame in FRAMES:
                    curves.append({**tag, "mode": mode, "frame": frame,
                                   "z0": float(z[frame,0]), "z1": float(z[frame,1]),
                                   "baseline_z0": float(original_z[frame,0]), "baseline_z1": float(original_z[frame,1]),
                                   "epsilon_y": float(eps[frame]), "baseline_epsilon_y": float(base_eps[frame]),
                                   "delta_ly": float((eps[frame]-base_eps[frame])*height)})
            print(condition["design_id"], condition["objective"], condition["polarity"], flush=True)
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False)
    paired = (pd.DataFrame(metrics).query("kind != 'baseline'")
              .groupby(["objective", "kind", "trial", "mode"], as_index=False)
              [["initial_latent_shift", "latent_path_rms", "position_rms", "transverse_strain_rms", "edit_l2_k"]].mean())
    paired.to_csv(OUT / "paired.csv", index=False)
    summary = {"model": "joint_low AE20 seed123", "source": "stiffness_low", "trajectory_id": 119,
               "partner_id": 72, "frames": [0,20], "conditions": len(frozen["conditions"]),
               "unique_designs": len(design_by_id), "saved_latent_parity_max_abs": baseline_parity,
               "canonical_decoder_parity_physical_max_abs": decode_parity,
               "physical_inversion_error": inversion_error,
               "frozen_designs_sha256": sha(FROZEN / "frozen_designs.json"),
               "frozen_selection_sha256": sha(FROZEN / "frozen_selection.json"),
               "ae_sha256": sha(MODEL / "ae.pt"), "script_sha256": sha(Path(__file__)),
               "job_id": os.environ.get("PBS_JOBID")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
