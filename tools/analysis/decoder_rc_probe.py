"""Frozen, finite-difference decoder response to two local latent directions."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"), str(ROOT / "tools/analysis")]

from graph_utils import calc_p_ratio_rollout_sides, directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent
from lss.dynamics.position_evaluation import _pref, physical
from lss.dynamics.simulation import compact_reference_edge_features, reference_positions_for_model
from run_200md_rc_edge_sensitivity import BASE, MODEL, OUT as RC_OUT, load_one, sha

OUT = ROOT / "notebooks/results/mini_temperature200_decoder_rc_probe/float64_decoder"
FRAMES = (1, 5, 10, 20)
TARGETS = {"node_low": (93, 48), "stiffness_low": (119, 72)}


def encode(bundle, sim, frame):
    return encode_frame_latent(bundle["ae"], sim, frame, pos_dim=2,
                               node_feature_mode=bundle["params"]["node_feature_mode"],
                               normalizers=bundle["normalizers"], device="cpu").detach()


def make_decoder(bundle, sim):
    """Keep canonical float32 reference encoding; decode with frozen double weights."""
    ae, ref, norm = bundle["ae"], sim[0], bundle["normalizers"]
    if ae.edge_mode != "compact_stored":
        raise ValueError("This frozen probe requires the compact_stored AE")
    ref_pos = reference_positions_for_model(ref, pos_dim=2, device="cpu")
    edge = compact_reference_edge_features(ref, pos_dim=2, device="cpu")
    edge = (edge - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h0 = ae.encode_reference_graph(ref_pos, edge, ref.edge_index.long()).detach().double()
    decoder = copy.deepcopy(ae).double().eval()
    return decoder, h0, ref.x[:, :2].float().double()


def decoded_xy(bundle, sim, z, frame, decoder_state):
    decoder, h0, model_ref = decoder_state
    norm = bundle["normalizers"]
    batch = torch.zeros(len(model_ref), dtype=torch.long)
    target = decoder.decode(z.double().unsqueeze(0), h0, batch)
    target = target * norm["target_std"].double() + norm["target_mean"].double()
    mode = bundle["params"]["ae_target_mode"]
    if mode in ("position", "positions"):
        xy = target
    elif mode in {"normalized_delta", "self_normalized_delta", "relative_delta",
                  "normalized_delta_velocity_acceleration", "displacement_velocity_acceleration",
                  "kinematic_state", "normalized_delta_velocity_history3",
                  "displacement_velocity_history3", "modular_history3"}:
        scale = (model_ref.max(dim=0).values - model_ref.min(dim=0).values).clamp_min(1e-6)
        xy = model_ref + target[:, :2] * scale.reshape(1, -1)
    else:
        xy = model_ref + target
    half = sim[0].reference_box_half_extent.detach().cpu().double()[:2]
    center = sim[0].reference_box_center.detach().cpu().double()[:2]
    result = xy.detach().cpu().numpy() * half.numpy() + center.numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite decoded positions")
    return result


def endpoint_p(reference, template, positions, sides):
    graph = physical(template, reference)
    graph.x[:, :2] = torch.as_tensor(positions, dtype=torch.float64)
    value = float(calc_p_ratio_rollout_sides([_pref(reference)[0], graph], -1, side_idx=sides))
    return value if math.isfinite(value) else None


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    selections = json.loads((RC_OUT / "selection.json").read_text())
    for source, (own_id, partner_id) in TARGETS.items():
        if not any(r["source"] == source and r["trajectory_id"] == own_id and
                   r["partner_id"] == partner_id for r in selections):
            raise ValueError("Target/partner differs from frozen RC selection")
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    bundle["ae"].eval()
    for parameter in bundle["ae"].parameters():
        parameter.requires_grad_(False)
    rows = []
    with torch.no_grad():
        for source, (own_id, partner_id) in TARGETS.items():
            own = load_one(bundle, manifest, source, own_id)
            partner = load_one(bundle, manifest, source, partner_id)
            decoder_state = make_decoder(bundle, own)
            pref, inversion_error = _pref(own[0])
            sides = directional_side_indices_from_box(pref, quantile=.10)
            z_own0, z_partner0 = encode(bundle, own, 0), encode(bundle, partner, 0)
            old_direction = z_own0 - z_partner0
            old_direction /= torch.linalg.vector_norm(old_direction)
            reference_xy = pref.x[:, :2].numpy()
            pairs = np.unique(np.sort(own[0].edge_index.detach().cpu().numpy().T, axis=1), axis=0)
            payload = {"reference_xy": reference_xy, "edges": pairs,
                       "reference_box_half_extent": own[0].reference_box_half_extent.detach().cpu().numpy()[:2],
                       "reference_box_center": own[0].reference_box_center.detach().cpu().numpy()[:2]}
            for frame in FRAMES:
                z = encode(bundle, own, frame)
                previous = encode(bundle, own, frame - 1)
                partner_z = encode(bundle, partner, frame)
                along_vec = z - previous
                between_vec = partner_z - z
                step_norm = float(torch.linalg.vector_norm(along_vec))
                between_norm = float(torch.linalg.vector_norm(between_vec))
                if min(step_norm, between_norm) <= 0:
                    raise ValueError(f"Degenerate direction {source} frame {frame}")
                h = .1 * min(step_norm, between_norm)
                directions = {"along": along_vec / step_norm,
                              "between": between_vec / between_norm}
                baseline = decoded_xy(bundle, own, z, frame, decoder_state)
                canonical = decode_latent_to_graph(bundle["ae"], own, z, frame, pos_dim=2,
                                                   ae_target_mode=bundle["params"]["ae_target_mode"],
                                                   normalizers=bundle["normalizers"], device="cpu")
                canonical_xy = physical(canonical, own[0]).x[:, :2].numpy()
                parity = float(np.max(np.abs(baseline - canonical_xy)))
                if parity > 1e-6:
                    raise ValueError(f"Canonical decoder parity failed: {parity}")
                fields = {}
                for name, direction in directions.items():
                    d = direction.detach().cpu().numpy()
                    payload[f"{frame}_{name}_direction"] = d
                    for scale, tag in ((1., "h"), (.5, "half")):
                        shift = h * scale
                        plus = decoded_xy(bundle, own, z.double() + shift * direction.double(), frame, decoder_state)
                        minus = decoded_xy(bundle, own, z.double() - shift * direction.double(), frame, decoder_state)
                        field = (plus - minus) / (2 * shift)
                        if not np.isfinite(field).all():
                            raise ValueError("Nonfinite response field")
                        payload[f"{frame}_{name}_{tag}_plus_xy"] = plus
                        payload[f"{frame}_{name}_{tag}_minus_xy"] = minus
                        payload[f"{frame}_{name}_{tag}_field"] = field
                        fields[(name, tag)] = field
                    field = fields[(name, "h")]
                    smaller = fields[(name, "half")]
                    rows.append({"source": source, "trajectory_id": own_id,
                                 "partner_id": partner_id, "frame": frame, "direction": name,
                                 "z_own": z.tolist(), "z_partner_same_frame": partner_z.tolist(),
                                 "step_norm": step_norm, "between_norm": between_norm,
                                 "h": h, "actual_latent_shift": float(torch.linalg.vector_norm(h * direction)),
                                 "actual_latent_shift_half": float(torch.linalg.vector_norm(.5 * h * direction)),
                                 "rms_response_per_unit_latent": float(np.sqrt(np.mean(np.sum(field**2, axis=1)))),
                                 "rms_response_half": float(np.sqrt(np.mean(np.sum(smaller**2, axis=1)))),
                                 "relative_field_h_half_difference": float(np.linalg.norm(field-smaller) / max(np.linalg.norm(smaller), 1e-15)),
                                 "baseline_decoder_parity_max_abs": parity,
                                 "physical_reference_inversion_error": inversion_error,
                                 "baseline_p_endpoint": endpoint_p(own[0], own[frame], baseline, sides),
                                 "plus_p_endpoint": endpoint_p(own[0], own[frame], payload[f"{frame}_{name}_h_plus_xy"], sides),
                                 "minus_p_endpoint": endpoint_p(own[0], own[frame], payload[f"{frame}_{name}_h_minus_xy"], sides),
                                 "cosine_with_old_frame0_between": float(torch.dot(direction, old_direction))})
                a, b = fields[("along", "h")], fields[("between", "h")]
                norms = [np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)]
                top_n = math.ceil(.1 * len(a))
                top = [set(np.argsort(-v, kind="stable")[:top_n].tolist()) for v in norms]
                comparison = {"source": source, "frame": frame,
                              "field_cosine": float(np.sum(a*b) / (np.linalg.norm(a)*np.linalg.norm(b))),
                              "top10_count": top_n, "top10_overlap": len(top[0] & top[1]),
                              "top10_overlap_fraction": len(top[0] & top[1]) / top_n}
                old_plus = decoded_xy(bundle, own, z.double() + h * old_direction.double(), frame, decoder_state)
                old_minus = decoded_xy(bundle, own, z.double() - h * old_direction.double(), frame, decoder_state)
                old_field = (old_plus - old_minus) / (2 * h)
                old_top = set(np.argsort(-np.linalg.norm(old_field, axis=1), kind="stable")[:top_n].tolist())
                comparison["same_frame_between_vs_old_frame0_top10_overlap"] = len(top[1] & old_top)
                comparison["same_frame_between_vs_old_frame0_top10_fraction"] = len(top[1] & old_top) / top_n
                payload[f"{frame}_old_frame0_between_field"] = old_field
                for row in rows[-2:]:
                    row.update(comparison)
                payload[f"{frame}_baseline_xy"] = baseline
                payload[f"{frame}_own_z"] = z.detach().cpu().numpy()
                payload[f"{frame}_partner_z"] = partner_z.detach().cpu().numpy()
            np.savez_compressed(OUT / f"{source}_{own_id}_partner_{partner_id}.npz", **payload)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "provenance.json").write_text(json.dumps({"job_id": os.environ.get("PBS_JOBID"),
        "script_sha256": sha(Path(__file__)), "ae_sha256": sha(MODEL / "ae.pt"),
        "propagator_sha256": sha(MODEL / "propagator.pt"),
        "manifest_sha256": sha(BASE / "data_manifest.json"),
        "selection_sha256": sha(RC_OUT / "selection.json"),
        "frames": FRAMES, "target_partner": TARGETS,
        "step_rule": "0.1 * min(own frame-step norm, same-frame between-network distance)",
        "decoder_context": "own frame-zero reference graph throughout",
        "precision": "canonical float32 reference embedding, frozen decoder copied to float64",
        "p_ratio_method": "physical endpoint, fixed frame-zero sides quantile 0.10"}, indent=2) + "\n")
    print(json.dumps([{k: r[k] for k in ("source", "frame", "direction", "field_cosine", "top10_overlap_fraction", "rms_response_per_unit_latent", "relative_field_h_half_difference")} for r in rows], indent=2))


if __name__ == "__main__":
    main()
