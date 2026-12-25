"""Frozen, paired AE40 node/edge diagnostics on calibration and development IDs.

The calibration responses define descriptive axes only. No checkpoint or design
is selected here, and the reserved final-test partition is never loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from hpc.experiments.paper_jepa_lowt_v1 import core as J
from hpc.experiments.paper_jepa_lowt_rollout_v1 import propagate as R
from hpc.experiments.lens_roll40_k_v1 import metric as M


ROOT = Path(__file__).resolve().parents[3]
FRAMES = (0, 1, 5, 10, 20, 50, 199)
SOURCES = ("node_low", "stiffness_low")
SEEDS = (123, 456, 1024, 2048)
ARMS = ("node", "edge")
OUT = ROOT / "notebooks/results/lens_edge_v1"


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    if vector.shape != (2,) or not np.isfinite(length) or length <= 0:
        raise ValueError("Undefined calibration axis")
    return vector / length


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
        return {"r": None, "valid": int(valid.sum()), "total": len(x)}
    return {"r": float(np.corrcoef(x[valid], y[valid])[0, 1]),
            "valid": int(valid.sum()), "total": len(x)}


def r2(rows):
    valid = [row for row in rows if row["valid"]]
    result = {"valid": len(valid), "total": len(rows), "r2": None}
    if len(valid) == len(rows) and len(valid) >= 2:
        true = np.array([row["true_p"] for row in valid])
        pred = np.array([row["predicted_p"] for row in valid])
        denominator = np.square(true - true.mean()).sum()
        if denominator > 0:
            result["r2"] = float(1 - np.square(pred - true).sum() / denominator)
    return result


def physical_positions(sim, network, count=200):
    return np.stack([(frame.x[:, :2].detach().cpu().double() * network.half + network.center).numpy()
                     for frame in sim[:count]])


@torch.inference_mode()
def decoded_positions(prepared, index, latents):
    network = prepared.networks[index]
    if latents.shape != (200, 2):
        raise ValueError("Expected 200 latent frames")
    pieces = []
    for first in range(0, 200, 25):
        z = latents[first:first + 25]
        batch = torch.arange(len(z), dtype=torch.long).repeat_interleave(network.nodes)
        decoded = prepared.ae.decode(z, network.context.repeat(len(z), 1), batch)
        target = decoded * prepared.target_std + prepared.target_mean
        normalized = network.reference[None] + target.reshape(len(z), network.nodes, 2) * network.scale
        pieces.append((normalized.double() * network.half + network.center).numpy())
    return np.concatenate(pieces)


def boundary_p(positions, sides, last):
    if positions.shape[0] <= last or not np.isfinite(positions[:last + 1]).all():
        return None, "nonfinite_positions"
    width = positions[:, sides["right"], 0].mean(1) - positions[:, sides["left"], 0].mean(1)
    height = positions[:, sides["top"], 1].mean(1) - positions[:, sides["bottom"], 1].mean(1)
    if abs(width[0]) <= 1e-12 or abs(height[0]) <= 1e-12:
        return None, "degenerate_frame_zero_boundary"
    fit = np.arange(10, last + 1)
    axial = (width / width[0] - 1)[fit]
    transverse = (height / height[0] - 1)[fit]
    ax = float(np.polyfit(fit, axial, 1)[0])
    tr = float(np.polyfit(fit, transverse, 1)[0])
    if not np.isfinite([ax, tr]).all() or abs(ax) <= 1e-12:
        return None, "undefined_axial_fit"
    value = -tr / ax
    return (float(value), None) if np.isfinite(value) else (None, "nonfinite_p")


def progress(sim):
    lengths = np.array([float(g.box.x2 - g.box.x1) for g in sim[:201]])
    return 1 - lengths / lengths[0]


def boundary_strains(positions, sides):
    width = positions[:, sides["right"], 0].mean(1) - positions[:, sides["left"], 0].mean(1)
    height = positions[:, sides["top"], 1].mean(1) - positions[:, sides["bottom"], 1].mean(1)
    return width / width[0] - 1, height / height[0] - 1


def interpolate(path_progress, path_z, target):
    observed = np.asarray(path_progress, float)
    if np.any(np.diff(observed) < -1e-9):
        raise ValueError("Nonmonotone calibration compression")
    unique, first = np.unique(observed, return_index=True)
    if target < unique[0] - 1e-9 or target > unique[-1] + 1e-9:
        raise ValueError("Target compression outside calibration path")
    target = float(np.clip(target, unique[0], unique[-1]))
    return np.array([np.interp(target, unique, path_z[first, j]) for j in range(2)])


def errors(true, pred, sim):
    delta = pred - true
    node = np.square(delta).mean(axis=(1, 2))
    edges = sim[0].edge_index.detach().cpu().numpy()
    # Same reference winding for both endpoints, so the box translation cancels.
    edge = np.square(delta[:, edges[1]] - delta[:, edges[0]]).mean(axis=(1, 2))
    return node, edge


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(seed: int, arm: str):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError("Undeclared seed or arm")
    from . import api

    torch.set_num_threads(2)
    ae, norm, receipt = api.load(seed, arm)
    parameter = next(ae.parameters())
    if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
        raise ValueError("Expected frozen CPU float32 AE")
    prop_path = Path(api.prop_path(seed, arm))
    selection_path = prop_path.parent / "selection.json"
    selection = json.loads(selection_path.read_text())
    J.checked(prop_path, selection["selected_propagator_sha256"])
    state = torch.load(prop_path, map_location="cpu", weights_only=False)
    if state["epoch"] != selection["selected_epoch"]:
        raise ValueError("Propagator selection receipt mismatch")
    model = R.DeltaLatentDynamicsMLP(2, 64, context_dim=16, graph_context_dim=16,
                                     context_include_temperature=False, context_pool_mode="mean")
    model.load_state_dict(state["model_state_dict"])
    model.eval().requires_grad_(False)
    sims = J.load_split("forty", "calibration") + J.load_split("forty", "evaluation")
    identities = [(s[0].source_name, int(s[0].source_sim_id)) for s in sims]
    expected = ([(source, i) for source in SOURCES for i in range(60, 80)] +
                [(source, i) for source in SOURCES for i in range(80, 120)])
    if identities != expected:
        raise ValueError("Calibration/evaluation identity or order changed")
    # One extra encoded frame brackets the frame-199 target compression.
    with patch.multiple(R, FRAMES=201, TRANSITIONS=200):
        cache = R.cache_latents(ae, norm, [s[:201] for s in sims])
    with patch.multiple(R, FRAMES=200, TRANSITIONS=199):
        rollout = R.rollout_latents(model, dict(cache, z=cache["z"][:, :1]), state["stats"], "cpu")
    if cache["identity"] != identities or not torch.isfinite(rollout).all():
        raise ValueError("Latent identity or finite rollout check failed")
    target = M.prepare(ae, norm, sims)
    z = cache["z"].numpy().astype(np.float64)
    predicted_z = rollout.numpy().astype(np.float64)
    by_identity = {key: i for i, key in enumerate(identities)}
    p_truth = {}
    cal_progress = {}
    true_positions = {}
    for i, sim in enumerate(sims):
        physical = physical_positions(sim, target.networks[i])
        true_positions[identities[i]] = physical
        p, failure = boundary_p(physical, target.networks[i].sides, 50)
        if failure:
            raise ValueError(f"Invalid calibration/development truth {identities[i]}: {failure}")
        if abs(p - target.networks[i].true_p) > 1e-8:
            raise ValueError(f"Historical boundary estimator parity failed {identities[i]}")
        p_truth[identities[i]] = p
        if identities[i][1] < 80:
            cal_progress[identities[i]] = progress(sim)
    calibrations = {}
    for source in SOURCES:
        ordered = sorted(range(60, 80), key=lambda j: (p_truth[source, j], j))
        calibrations[source] = {"low": ordered[:5], "high": ordered[-5:]}
    pair_axis = unit(z[by_identity["node_low", 70], 0] - z[by_identity["node_low", 73], 0])

    folder = OUT / f"{arm}_s{seed}" / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    paths_folder = folder / "paths"
    paths_folder.mkdir(exist_ok=True)
    response_rows, error_rows, projection_rows, paths = [], [], [], []
    axes = {source: [] for source in SOURCES}
    for i, sim in enumerate(sims):
        source, network_id = identities[i]
        if network_id < 80:
            continue
        network = target.networks[i]
        true = true_positions[source, network_id]
        reconstructed = decoded_positions(target, i, cache["z"][i,:200])
        autonomous = decoded_positions(target, i, rollout[i])
        encoded_node, encoded_edge = errors(true, reconstructed, sim)
        rollout_node, rollout_edge = errors(true, autonomous, sim)
        target_progress = progress(sim)
        axial, transverse = boundary_strains(true, network.sides)
        for mode, trajectory in (("ae",z[i,:200]),("rollout",predicted_z[i])):
            for last in (20,50,199):
                part=trajectory[:last+1]-trajectory[0]
                along=part@unit(part[-1])
                across=part@unit(np.array([-part[-1,1],part[-1,0]]))
                paths.append(dict(source=source,network_id=network_id,mode=mode,last=last,
                    along_vs_compression=pearson(along,-axial[:last+1])["r"],
                    along_vs_transverse=pearson(along,transverse[:last+1])["r"],
                    max_relative_bend=float(np.max(np.abs(across))/np.linalg.norm(part[-1]))))
        for frame in FRAMES:
            def mean(ids):
                return np.mean([interpolate(cal_progress[source, j],
                                            z[by_identity[source, j]], target_progress[frame])
                                for j in ids], axis=0)
            axis = unit(mean(calibrations[source]["high"]) - mean(calibrations[source]["low"]))
            if network_id == 80:
                axes[source].append(axis.tolist())
            perpendicular = np.array([-axis[1], axis[0]])
            for mode, latent in (("ae", z), ("rollout", predicted_z)):
                initial = latent[i, 0]
                current = latent[i, frame]
                motion = current - initial
                projection_rows.append(dict(source=source, network_id=network_id, frame=frame,
                    mode=mode, true_p=p_truth[source, network_id],
                    axial_strain=float(axial[frame]), transverse_strain=float(transverse[frame]),
                    between=float(np.dot(current, axis)), within=float(np.dot(motion, axis)),
                    transverse=float(np.dot(motion, perpendicular)),
                    initial=float(np.dot(initial, axis)), shared_73_to_70=float(np.dot(current, pair_axis)),
                    shared_motion=float(np.dot(motion, pair_axis))))
            error_rows.append(dict(source=source, network_id=network_id, frame=frame,
                                   ae_node_mse=float(encoded_node[frame]),
                                   ae_edge_vector_mse=float(encoded_edge[frame]),
                                   rollout_node_mse=float(rollout_node[frame]),
                                   rollout_edge_vector_mse=float(rollout_edge[frame])))
        for last in (50, 199):
            actual, failure = boundary_p(true, network.sides, last)
            if failure:
                raise ValueError(f"Invalid true p {source}/{network_id}/{last}: {failure}")
            for mode, physical in (("ae", reconstructed), ("rollout", autonomous)):
                predicted, reason = boundary_p(physical, network.sides, last)
                response_rows.append(dict(source=source, network_id=network_id, horizon=last,
                                          mode=mode, true_p=actual, predicted_p=predicted,
                                          valid=reason is None, failure=reason or ""))
        np.savez_compressed(paths_folder / f"{source}_{network_id:03d}.npz",
                            observed_z=z[i,:200], predicted_z=predicted_z[i],
                            true_positions=true, ae_positions=reconstructed,
                            rollout_positions=autonomous)
    write_csv(folder / "within_paths.csv", paths)
    write_csv(folder / "responses.csv", response_rows)
    write_csv(folder / "position_errors.csv", error_rows)
    write_csv(folder / "projections.csv", projection_rows)
    scores = {}
    for source in SOURCES:
        scores[source] = {}
        for horizon in (50, 199):
            scores[source][str(horizon)] = {mode: r2([row for row in response_rows if
                row["source"] == source and row["horizon"] == horizon and row["mode"] == mode])
                for mode in ("ae", "rollout")}
    associations = {}
    for source in SOURCES:
        associations[source] = {}
        for mode in ("ae", "rollout"):
            associations[source][mode] = {}
            for frame in FRAMES:
                subset = [row for row in projection_rows if row["source"] == source
                          and row["mode"] == mode and row["frame"] == frame]
                associations[source][mode][str(frame)] = {
                    key: pearson([row[key] for row in subset], [row["true_p"] for row in subset])
                    for key in ("between", "within", "transverse", "initial", "shared_73_to_70", "shared_motion")}
                associations[source][mode][str(frame)]["within_vs_axial_strain"] = pearson(
                    [row["within"] for row in subset], [row["axial_strain"] for row in subset])
                associations[source][mode][str(frame)]["within_vs_transverse_strain"] = pearson(
                    [row["within"] for row in subset], [row["transverse_strain"] for row in subset])
    geometry = {source: {"axis_by_frame": axes[source],
                         "angle_initial_to_late_deg": angle(axes[source][0], axes[source][-1]),
                         "bend_degrees": [angle(axes[source][j], axes[source][j + 1])
                                          for j in range(len(FRAMES) - 1)]} for source in SOURCES}
    summary = dict(seed=seed, arm=arm, host=platform.node(), python=sys.executable,
                   pid=os.getpid(), torch=torch.__version__, receipt=receipt,
                   checkpoint_sha256=J.sha(prop_path), selection_sha256=J.sha(selection_path),
                   diagnostics_sha256=J.sha(Path(__file__)),
                   split={"training": "0–19,40–59 per source", "validation": "20–39 per source",
                          "calibration": "60–79 per source", "development": "80–119 per source",
                          "final_test": "unopened"},
                   estimator="Fixed frame-zero q=.1 boundary groups, physical-coordinate inversion, separate intercept OLS slopes over 10–50 or 10–199, p=-transverse/axial; all 40 required for R2",
                   calibration=calibrations, shared_axis_73_to_70=pair_axis.tolist(),
                   frames=list(FRAMES), geometry=geometry, associations=associations,
                   physical_p_r2=scores, count={"calibration_per_source": 20,
                                                "development_per_source": 40,
                                                "paths_saved": 80},
                   raw_files=["responses.csv", "position_errors.csv", "projections.csv", "paths/"])
    J.dump(folder / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    main(args.seed, args.arm)
