"""Evaluate frozen model responses to the preselected log-stiffness edits."""
from __future__ import annotations

import copy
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

from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.training import (decode_latent_positions, encode_frame_latent,
                                   encode_reference_context, latent_step)
from lss.dynamics.position_evaluation import _pref, physical

from run_200md_rc_edge_sensitivity import BASE, MODEL, OUT, TARGETS, grouped_springs, load_one, sha

HORIZON = 199
WINDOW = np.arange(30, 200)
EPSILON = .05
RANDOM_SEED = 123
RANDOM_COUNT = 10


def modified_simulation(sim, group_index, original_k, theta):
    """Tie both orientations on every frame and the physical reference context."""
    multiplier = torch.exp(theta[group_index])
    result = []
    for graph in sim:
        edited = copy.copy(graph)
        edited.edge_attr = graph.edge_attr.clone()
        edited.edge_attr[:, 3] = graph.edge_attr[:, 3] * multiplier
        if hasattr(graph, "reference_context_edge_attr"):
            edited.reference_context_edge_attr = graph.reference_context_edge_attr.clone()
            edited.reference_context_edge_attr[:, 3] = original_k[group_index] * multiplier
        result.append(edited)
    return result


def physical_strains(xy, half, center, sides, initial_width, initial_height):
    pos = xy.detach().cpu().double().numpy() * half + center
    width = pos[sides["right"], 0].mean() - pos[sides["left"], 0].mean()
    height = pos[sides["top"], 1].mean() - pos[sides["bottom"], 1].mean()
    return (float(width / initial_width - 1), float(height / initial_height - 1))


def summarize_curve(curve):
    x = np.asarray([row[0] for row in curve], dtype=float)
    y = np.asarray([row[1] for row in curve], dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return float("nan")
    time = WINDOW.astype(float)
    bx = np.polyfit(time, x[WINDOW], 1)[0]
    by = np.polyfit(time, y[WINDOW], 1)[0]
    return float(-by / bx) if abs(bx) > 1e-12 else float("nan")


def evaluate_variant(bundle, sim, source, trajectory_id, objective, kind, trial, polarity,
                     theta, group_index, k, sides, half, center, w0, h0, baseline_z0):
    edited = modified_simulation(sim, group_index, k, theta)
    ae, dyn = bundle["ae"], bundle["dyn"]
    norm, params, stats = bundle["normalizers"], bundle["params"], bundle["latent_stats"]
    contexts = encode_reference_context(ae, edited, pos_dim=2, normalizers=norm, device="cpu",
                                        include_temperature=False, include_source_id=False, pool_mode="mean")
    z = encode_frame_latent(ae, edited, 0, pos_dim=2,
                            node_feature_mode=params["node_feature_mode"], normalizers=norm, device="cpu")
    initial_z = z.detach().numpy().copy()
    curves = {"conditional_ae": [], "autonomous_rollout": []}
    latent_curves = {"conditional_ae": [], "autonomous_rollout": []}
    for frame in range(HORIZON + 1):
        if frame:
            z = latent_step(dyn, z, stats, context=contexts, loss_mode="delta")
        z_ae = encode_frame_latent(ae, edited, frame, pos_dim=2,
                                   node_feature_mode=params["node_feature_mode"],
                                   normalizers=norm, device="cpu")
        for mode, latent in (("conditional_ae", z_ae), ("autonomous_rollout", z)):
            xy = decode_latent_positions(ae, edited, latent, frame, pos_dim=2,
                                         ae_target_mode=params["ae_target_mode"],
                                         normalizers=norm, device="cpu")
            curves[mode].append(physical_strains(xy, half, center, sides, w0, h0))
            latent_curves[mode].append(latent.detach().numpy().copy())
    records, transients = [], []
    for mode in curves:
        strain = curves[mode]
        p_fit = summarize_curve(strain)
        x199, y199 = strain[199]
        p199 = float(-y199 / x199) if abs(x199) > 1e-12 else float("nan")
        records.append({"source": source, "trajectory_id": trajectory_id,
                        "objective": objective, "kind": kind, "trial": trial,
                        "polarity": polarity, "mode": mode,
                        "p_fit_30_199": p_fit, "p_endpoint_199": p199,
                        "p_fit_valid": math.isfinite(p_fit), "p_endpoint_valid": math.isfinite(p199),
                        "latent_initial_shift": float(np.linalg.norm(latent_curves[mode][0]-baseline_z0)),
                        "initial_z0":float(initial_z[0]), "initial_z1":float(initial_z[1]),
                        "latent_motion_20": float(np.linalg.norm(latent_curves[mode][20]-latent_curves[mode][0])),
                        "latent_motion_199": float(np.linalg.norm(latent_curves[mode][199]-latent_curves[mode][0]))})
        for frame in range(1, 21):
            x, y = strain[frame]
            p = float(-y / x) if abs(x) > 1e-12 else float("nan")
            transients.append({"source": source, "trajectory_id": trajectory_id,
                               "objective": objective, "kind": kind, "trial": trial,
                               "polarity": polarity, "mode": mode, "frame": frame,
                               "p": p, "p_valid": math.isfinite(p),
                               "epsilon_x": x, "epsilon_y": y,
                               "z0": float(latent_curves[mode][frame][0]),
                               "z1": float(latent_curves[mode][frame][1])})
    return records, transients


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    protocol = json.loads((OUT / "protocol.json").read_text())
    if protocol["random_controls"] != RANDOM_COUNT:
        raise ValueError("Random-control count differs from frozen protocol")
    gradients = pd.read_csv(OUT / "edge_gradients.csv")
    selection = json.loads((OUT / "selection.json").read_text())
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    bundle["ae"].eval(); bundle["dyn"].eval()
    for model in (bundle["ae"], bundle["dyn"]):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    rows, transient_rows, trial_rows = [], [], []
    with torch.no_grad():
        for source, index in TARGETS.items():
            sim = load_one(bundle, manifest, source, index)
            pairs, group_index, k = grouped_springs(sim)
            pref, inversion_error = _pref(sim[0])
            sides = directional_side_indices_from_box(pref, quantile=.10)
            half = sim[0].reference_box_half_extent.detach().cpu().double().numpy()[:2]
            center = sim[0].reference_box_center.detach().cpu().double().numpy()[:2]
            p0 = pref.x[:, :2].numpy()
            w0 = p0[sides["right"],0].mean()-p0[sides["left"],0].mean()
            h0 = p0[sides["top"],1].mean()-p0[sides["bottom"],1].mean()
            truth = [physical_strains(graph.x[:,:2], half, center, sides, w0, h0) for graph in sim[:200]]
            truth_fit = summarize_curve(truth)
            truth_endpoint = float(-truth[199][1]/truth[199][0])
            baseline_z0 = encode_frame_latent(bundle["ae"], sim, 0, pos_dim=2,
                                              node_feature_mode=bundle["params"]["node_feature_mode"],
                                              normalizers=bundle["normalizers"], device="cpu").detach().numpy()
            for objective in ("intra", "inter"):
                g = gradients.loc[(gradients.source==source)&(gradients.objective==objective)].copy()
                lookup = {(int(row.node_i),int(row.node_j)): row for row in g.itertuples()}
                if len(lookup) != len(pairs):
                    raise ValueError("Gradient/physical spring mismatch")
                editable = np.asarray([bool(lookup[p].editable) for p in pairs])
                n = next(record["top_count"] for record in selection if record["source"]==source and record["objective"]==objective)
                chosen = np.asarray([i for i,p in enumerate(pairs) if bool(lookup[p].selected)], dtype=int)
                if len(chosen) != n:
                    raise ValueError("Selection size mismatch")
                rng = np.random.default_rng(RANDOM_SEED + (0 if source=="node_low" else 1000) + (0 if objective=="intra" else 100))
                candidates = [("baseline", -1, np.asarray([],dtype=int)), ("top", 0, chosen)]
                pool = np.flatnonzero(editable)
                candidates.extend(("random", trial, rng.choice(pool,size=n,replace=False)) for trial in range(RANDOM_COUNT))
                for kind, trial, selected in candidates:
                    polarities = (0,) if kind=="baseline" else (-1,1)
                    signed = np.zeros(len(pairs))
                    for i in selected:
                        value = float(lookup[pairs[int(i)]].signed_gradient)
                        signed[int(i)] = 1 if value >= 0 else -1
                    for polarity in polarities:
                        theta = torch.from_numpy(EPSILON*polarity*signed).float()
                        rec, tr = evaluate_variant(bundle, sim, source, index, objective, kind, trial,
                                                   polarity, theta, group_index, k, sides, half, center,
                                                   w0, h0, baseline_z0)
                        for row in rec:
                            row.update({"truth_fit_30_199": truth_fit, "truth_endpoint_199": truth_endpoint,
                                        "physical_inversion_error": inversion_error,
                                        "edited_count": len(selected), "logk_l2": float(torch.linalg.vector_norm(theta))})
                        rows.extend(rec); transient_rows.extend(tr)
                        trial_rows.append({"source":source,"trajectory_id":index,"objective":objective,
                                           "kind":kind,"trial":trial,"polarity":polarity,
                                           "pairs":[pairs[int(i)] for i in selected],
                                           "signed_logk":[float(theta[int(i)]) for i in selected]})
                        print(source, objective, kind, trial, polarity, flush=True)
            pd.DataFrame(rows).to_csv(OUT / "model_effects.csv",index=False)
            pd.DataFrame(transient_rows).to_csv(OUT / "transient_curves.csv",index=False)
            (OUT / "interventions.json").write_text(json.dumps(trial_rows,indent=2)+"\n")
    (OUT / "effect_provenance.json").write_text(json.dumps({
        "protocol_sha256":sha(OUT/"protocol.json"),"selection_sha256":sha(OUT/"selection.json"),
        "gradient_sha256":sha(OUT/"edge_gradients.csv"),"script_sha256":sha(Path(__file__)),
        "ae_sha256":sha(MODEL/"ae.pt"),"propagator_sha256":sha(MODEL/"propagator.pt"),
        "manifest_sha256":sha(BASE/"data_manifest.json"),"job_id":os.environ.get("PBS_JOBID")},indent=2)+"\n")


if __name__ == "__main__":
    main()
