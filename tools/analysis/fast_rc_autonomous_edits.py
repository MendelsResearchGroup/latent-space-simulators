"""Autonomous frozen-model rollout of the preselected stiffness-119 edits.

Only the edited frame-zero graph is passed to the encoder and propagator.
No edited physical trajectory or later observed frame is an input.
"""
from __future__ import annotations

import copy
import json
import math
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
from lss.dynamics.training import encode_reference_context, latent_step
from run_200md_rc_edge_sensitivity import BASE, MODEL, OUT as RC_OUT, grouped_springs, load_one, sha
from fast_rc_model_edits import decoder_context, decode, edited_reference, encode

OUT = RC_OUT / "autonomous_additive05"
FROZEN = RC_OUT / "additive_mean05"
HORIZONS = (20, 50, 100, 199)


def strain(xy, sides, width, height):
    current_width = xy[sides["right"], 0].mean() - xy[sides["left"], 0].mean()
    current_height = xy[sides["top"], 1].mean() - xy[sides["bottom"], 1].mean()
    return float(current_width / width - 1), float(current_height / height - 1)


def ratio(ex, ey):
    if abs(ex) < 1e-12:
        return float("nan")
    return float(-ey / ex)


def fit_ratio(curve):
    frames = np.arange(30, 200, dtype=float)
    bx = np.polyfit(frames, curve[30:200, 0], 1)[0]
    by = np.polyfit(frames, curve[30:200, 1], 1)[0]
    return ratio(bx, by)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def rollout(bundle, decoder, frame0, sides, width, height):
    """Use only a singleton edited frame-zero graph to prevent future leakage."""
    singleton = [frame0]
    ae, dyn = bundle["ae"], bundle["dyn"]
    context = encode_reference_context(ae, singleton, pos_dim=2,
                                       normalizers=bundle["normalizers"], device="cpu",
                                       include_temperature=False, include_source_id=False,
                                       pool_mode="mean")
    h0 = decoder_context(bundle, singleton)
    z = encode(bundle, singleton, 0)
    latents, positions, curves = [], [], []
    for frame in range(200):
        if frame:
            z = latent_step(dyn, z, bundle["latent_stats"], context=context,
                            loss_mode="delta").detach()
        xy = decode(bundle, decoder, singleton, z, h0)
        if not np.isfinite(xy).all() or not torch.isfinite(z).all():
            raise ValueError(f"Nonfinite autonomous output at frame {frame}")
        latents.append(z.numpy())
        positions.append(xy)
        curves.append(strain(xy, sides, width, height))
    return np.stack(latents), np.stack(positions), np.asarray(curves)


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    frozen = json.loads((FROZEN / "frozen_designs.json").read_text())
    selection = json.loads((FROZEN / "frozen_selection.json").read_text())
    if selection["partner_id"] != 72 or len(frozen["conditions"]) != 46:
        raise ValueError("Frozen selection changed")
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    if bundle["ae"].edge_mode != "compact_stored":
        raise ValueError("Frozen AE edge mode changed")
    for model in (bundle["ae"], bundle["dyn"]):
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    decoder = copy.deepcopy(bundle["ae"]).double().eval()
    observed = load_one(bundle, manifest, "stiffness_low", 119)
    frame0 = observed[0]
    del observed
    original = [frame0]
    pairs, group_index, k = grouped_springs(original)
    pref, inversion_error = _pref(frame0)
    sides = directional_side_indices_from_box(pref, quantile=.10)
    p0 = pref.x[:, :2].numpy()
    width = float(p0[sides["right"], 0].mean() - p0[sides["left"], 0].mean())
    height = float(p0[sides["top"], 1].mean() - p0[sides["bottom"], 1].mean())
    design_by_id = {design["design_id"]: design for design in frozen["designs"]}
    if len(design_by_id) != 45:
        raise ValueError("Expected 45 frozen unique designs")
    all_rows, metric_rows = [], []
    with torch.no_grad():
        baseline_z, baseline_xy, baseline_curve = rollout(bundle, decoder, frame0, sides, width, height)
        saved = pd.read_csv(MODEL / "test/low_temperature_latents.csv")
        saved0 = saved.loc[(saved.source == "stiffness_low") &
                           (saved.trajectory_id == 119) & (saved.frame == 0)]
        if len(saved0) != 1:
            raise ValueError("Missing frozen initial latent")
        parity = float(np.max(np.abs(baseline_z[0] - saved0[["z0", "z1"]].iloc[0].to_numpy(float))))
        if parity > 1e-5:
            raise ValueError(f"Frozen latent mismatch: {parity}")
        for condition in frozen["conditions"]:
            design = design_by_id[condition["design_id"]]
            edited, delta = edited_reference(original, pairs, group_index, k, design["changes"])
            if len(edited) != 1:
                raise ValueError("Future-frame leakage")
            if condition["kind"] == "baseline":
                z, xy, curve = baseline_z, baseline_xy, baseline_curve
            else:
                z, xy, curve = rollout(bundle, decoder, edited[0], sides, width, height)
            tag = {key: condition[key] for key in ("design_id", "kind", "objective", "trial", "polarity")}
            path = (z-z[0])-(baseline_z-baseline_z[0])
            motion = (xy-xy[0])-(baseline_xy-baseline_xy[0])
            transverse_motion = (curve[:, 1]-curve[0, 1])-(baseline_curve[:, 1]-baseline_curve[0, 1])
            for frame in range(200):
                all_rows.append({**tag, "frame": frame, "z0": float(z[frame, 0]), "z1": float(z[frame, 1]),
                                 "baseline_z0": float(baseline_z[frame, 0]),
                                 "baseline_z1": float(baseline_z[frame, 1]),
                                 "epsilon_x": float(curve[frame, 0]), "epsilon_y": float(curve[frame, 1]),
                                 "baseline_epsilon_x": float(baseline_curve[frame, 0]),
                                 "baseline_epsilon_y": float(baseline_curve[frame, 1]),
                                 "delta_ly": float((curve[frame, 1]-baseline_curve[frame, 1])*height),
                                 "delta_ly_motion": float(transverse_motion[frame]*height)})
            full_fit = fit_ratio(curve)
            base_fit = fit_ratio(baseline_curve)
            for horizon in HORIZONS:
                span = slice(0, horizon+1)
                metric_rows.append({**tag, "horizon": horizon, "initial_latent_shift": float(np.linalg.norm(z[0]-baseline_z[0])),
                                    "latent_path_rms": rms(np.linalg.norm(path[span], axis=1)),
                                    "position_rms": rms(np.linalg.norm(xy[span]-baseline_xy[span], axis=2)),
                                    "decoded_motion_rms": rms(np.linalg.norm(motion[span], axis=2)),
                                    "transverse_strain_rms": rms(curve[span, 1]-baseline_curve[span, 1]),
                                    "transverse_motion_strain_rms": rms(transverse_motion[span]),
                                    "initial_reconstruction_position_rms": rms(np.linalg.norm(xy[0]-baseline_xy[0], axis=1)),
                                    "predicted_endpoint_p": ratio(*curve[horizon]),
                                    "baseline_endpoint_p": ratio(*baseline_curve[horizon]),
                                    "predicted_fit_p_30_199": full_fit if horizon == 199 else float("nan"),
                                    "baseline_fit_p_30_199": base_fit if horizon == 199 else float("nan"),
                                    "edit_l2_k": float(torch.linalg.vector_norm(delta)),
                                    "zeroed_springs": int(torch.sum((k>0)&(k+delta<=0)).item())})
            print(condition["design_id"], condition["objective"], condition["polarity"], flush=True)
    metrics = pd.DataFrame(metric_rows)
    curves = pd.DataFrame(all_rows)
    if len(metrics) != 46*4 or len(curves) != 46*200:
        raise ValueError("Incomplete autonomous condition matrix")
    if not np.isfinite(metrics["predicted_endpoint_p"]).all() or not np.isfinite(metrics["predicted_fit_p_30_199"].dropna()).all():
        raise ValueError("Invalid predicted response")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    curves.to_csv(OUT / "curves.csv", index=False)
    paired = (metrics.query("kind != 'baseline'").groupby(["objective", "kind", "trial", "horizon"], as_index=False)
              [["initial_latent_shift", "latent_path_rms", "position_rms", "decoded_motion_rms",
                "transverse_strain_rms", "transverse_motion_strain_rms",
                "initial_reconstruction_position_rms", "edit_l2_k"]].mean())
    paired.to_csv(OUT / "paired.csv", index=False)
    summary = {"model": "joint_low AE20 and delta propagator seed123", "source": "stiffness_low",
               "trajectory_id": 119, "partner_id": 72, "conditions": 46, "unique_designs": 45,
               "horizons": list(HORIZONS), "valid_endpoints": int(np.isfinite(metrics["predicted_endpoint_p"]).sum()),
               "total_endpoints": len(metrics), "valid_fit_30_199": int(np.isfinite(metrics["predicted_fit_p_30_199"]).sum()),
               "total_fit_30_199": 46, "saved_latent_parity_max_abs": parity,
               "physical_inversion_error": inversion_error,
               "frozen_designs_sha256": sha(FROZEN / "frozen_designs.json"),
               "frozen_selection_sha256": sha(FROZEN / "frozen_selection.json"),
               "ae_sha256": sha(MODEL / "ae.pt"), "propagator_sha256": sha(MODEL / "propagator.pt"),
               "script_sha256": sha(Path(__file__)), "job_id": os.environ.get("PBS_JOBID")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
