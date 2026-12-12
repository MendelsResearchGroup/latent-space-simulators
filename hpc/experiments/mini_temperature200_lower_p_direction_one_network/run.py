#!/usr/bin/env python3
"""Frozen one-network AE stiffness Jacobian and model-only signed edits."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"])
sys.path.insert(0, str(FROZEN_SRC))
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
from lss.dynamics.training import encode_frame_latent

OUT = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def section_rows(path, section):
    lines = Path(path).read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.split(" #")[0].strip() == section)
    rows = []
    for line in lines[at + 1:]:
        tokens = line.split("#")[0].split()
        if not tokens:
            if rows:
                break
            continue
        rows.append(tokens)
    return rows


def original_geometry(path):
    text = Path(path).read_text().splitlines()
    bounds = np.array([[float(line.split()[0]), float(line.split()[1])]
                       for line in text if line.strip().endswith(("xlo xhi", "ylo yhi"))], dtype=float)
    if bounds.shape != (2, 2):
        raise ValueError("Missing planar LAMMPS box")
    atoms = section_rows(path, "Atoms")
    xy = np.full((len(atoms), 2), np.nan)
    for row in atoms:
        xy[int(row[0]) - 1] = [float(row[4]), float(row[5])]
    coeff = {int(row[0]): (float(row[1]), float(row[2])) for row in section_rows(path, "Bond Coeffs")}
    bonds = {}
    for row in section_rows(path, "Bonds"):
        pair = tuple(sorted((int(row[2]) - 1, int(row[3]) - 1)))
        if pair in bonds:
            raise ValueError(f"Duplicate LAMMPS pair {pair}")
        bonds[pair] = coeff[int(row[1])]
    if not np.isfinite(xy).all():
        raise ValueError("Incomplete LAMMPS atoms")
    return xy, bounds, bonds


def score(z, mean_z, pc, mean_p, slope):
    return float(mean_p + slope * np.dot(pc, np.asarray(z) - mean_z))


def main():
    start = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    checkpoint = ROOT / protocol["model"]["checkpoint"]
    if sha(checkpoint) != protocol["model"]["sha256"]:
        raise ValueError("Frozen checkpoint checksum mismatch")
    source = protocol["source"]
    target_id = int(protocol["target"]["id"])
    if (source, target_id) != ("stiffness_low", 81):
        raise ValueError("Unexpected frozen target")
    table = pd.read_csv(checkpoint.parent / "initial_latents.csv")
    table = table.loc[table.source.eq(source)].copy()
    table.rename(columns={"final_endpoint_p_ratio": "physical_p_ratio"}, inplace=True)
    if set(table.trajectory_id) != set(range(40, 120)) or table.trajectory_id.duplicated().any():
        raise ValueError("Wrong frozen latent development set")
    table = table.sort_values("trajectory_id")
    cal = table.loc[table.trajectory_id.between(40, 79)].copy()
    ev = table.loc[table.trajectory_id.between(80, 119)].copy()
    zcal = cal[["z0", "z1"]].to_numpy(float)
    mean_z = zcal.mean(0)
    centered = zcal - mean_z
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    pc = vt[0].copy()
    projected = centered @ pc
    mean_p = float(cal.physical_p_ratio.mean())
    slope = float(np.dot(projected, cal.physical_p_ratio.to_numpy(float) - mean_p) / np.dot(projected, projected))
    if slope < 0:
        pc *= -1
        slope *= -1
    for df, split in ((cal, "calibration_40_79"), (ev, "heldout_80_119")):
        df["pc1"] = (df[["z0", "z1"]].to_numpy(float) - mean_z) @ pc
        df["proxy_p_ratio"] = mean_p + slope * df.pc1
        df["source"] = source
        if split.startswith("heldout"):
            df["split"] = split
    cal.to_csv(OUT / "calibration.csv", index=False)
    ev.to_csv(OUT / "evaluation.csv", index=False)
    target = ev.loc[ev.trajectory_id.eq(target_id)].iloc[0]
    if not np.isclose(target.physical_p_ratio, protocol["target"]["recorded_original_p_ratio"], atol=1e-9):
        raise ValueError("Target response differs from frozen protocol")
    manifest_path = BASE / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    record = manifest["datasets"][source]["records"][target_id]
    if int(record["source_index"]) != target_id:
        raise ValueError("Manifest ID mismatch")
    trajectory = Path(record["trajectory_path"])
    network = trajectory.parent.parent / "runs" / f"network_{target_id:05d}" / "network.lmp"
    for file in (trajectory, network):
        if not file.is_file():
            raise FileNotFoundError(file)
    if sha(trajectory) != record["trajectory_sha256"]:
        raise ValueError("Target trajectory hash differs from data manifest")
    sim = load_trajectory(trajectory, source=source, index=target_id)
    pairs, group_index, physical_k = grouped_springs(sim)
    node_xy, box_xy, bonds = original_geometry(network)
    if set(pairs) != set(bonds):
        raise ValueError("Raw graph and network.lmp pair sets differ")
    k_lmp = np.array([bonds[p][0] for p in pairs])
    l0 = np.array([bonds[p][1] for p in pairs])
    k = physical_k.numpy().astype(float)
    if np.max(np.abs(k - k_lmp)) > 2e-5:
        raise ValueError("Graph K and original LAMMPS K differ")
    if np.any(l0 <= 0) or np.any(k <= 0):
        raise ValueError("Nonpositive original K or L0")
    np.savez_compressed(OUT / "geometry.npz", node_xy=node_xy, box_xy=box_xy,
                        pairs=np.asarray(pairs, dtype=int))
    f32 = restore_ae(checkpoint, dtype=torch.float32)
    z32 = encode_with_k(f32, sim, frame=0, group_index=group_index, physical_k=physical_k).detach().numpy()
    canonical_z = encode_frame_latent(f32["ae"], sim, 0, pos_dim=2,
                                      node_feature_mode=f32["params"]["node_feature_mode"],
                                      normalizers=f32["normalizers"], device="cpu").detach().reshape(-1).numpy()
    canonical_parity = float(np.max(np.abs(canonical_z - z32)))
    if canonical_parity > 1e-5:
        raise ValueError(f"Canonical float32 encoder parity failed: {canonical_parity}")
    saved_z = target[["z0", "z1"]].to_numpy(float)
    parity = float(np.max(np.abs(z32 - saved_z)))
    if parity > 1e-5:
        raise ValueError(f"Frozen float32 latent parity failed: {parity}")
    f64 = restore_ae(checkpoint, dtype=torch.float64)
    k64 = physical_k.to(torch.float64).detach().requires_grad_(True)
    z = encode_with_k(f64, sim, frame=0, group_index=group_index, physical_k=k64)
    z64 = z.detach().numpy()
    precision_shift = float(np.max(np.abs(z64 - z32)))
    jac = np.stack([torch.autograd.grad(z[i], k64, retain_graph=True)[0].detach().numpy()
                    for i in range(2)])
    gk = slope * (pc @ jac)
    gw = gk / l0
    glogk = gk * k
    w = k * l0
    if np.any(w < -1e-6) or np.any(w > 1 + 1e-6):
        raise ValueError("Original w outside [0,1]")
    signed_step = np.where(gw > 0, -np.minimum(.01, w), np.minimum(.01, 1 - w))
    decrease = -gw * signed_step
    raw_order = sorted(range(len(pairs)), key=lambda i: (-abs(gw[i]), pairs[i]))
    feasible_order = sorted(range(len(pairs)), key=lambda i: (-decrease[i], pairs[i]))
    raw_rank = {i: rank + 1 for rank, i in enumerate(raw_order)}
    feasible_rank = {i: rank + 1 for rank, i in enumerate(feasible_order)}
    top = feasible_order[:4]
    edge_rows = []
    for i, pair in enumerate(pairs):
        edge_rows.append({"node_i": pair[0], "node_j": pair[1], "K": k[i], "L0": l0[i], "w": w[i],
                          "dz0_dK": jac[0, i], "dz1_dK": jac[1, i], "gK": gk[i], "gw": gw[i],
                          "glogK": glogk[i], "feasible_dw_at_01": signed_step[i],
                          "predicted_proxy_decrease": decrease[i], "raw_rank": raw_rank[i],
                          "feasible_rank": feasible_rank[i], "top4": i in top})
    pd.DataFrame(edge_rows).to_csv(OUT / "edge_gradients.csv", index=False)
    # The central ladder audits the unconstrained derivative; it does not define an editable design.
    fd_rows = []
    for i in feasible_order[:8]:
        for eps in (1e-5, 1e-4, 1e-3):
            values = []
            for sign in (-1, 1):
                pert = k64.detach().clone()
                pert[i] += sign * eps / l0[i]
                values.append(score(encode_with_k(f64, sim, frame=0, group_index=group_index,
                                                  physical_k=pert).detach().numpy(), mean_z, pc, mean_p, slope))
            numeric = (values[1] - values[0]) / (2 * eps)
            fd_rows.append({"node_i": pairs[i][0], "node_j": pairs[i][1], "rank": feasible_rank[i],
                            "epsilon_w": eps, "analytic_gw": gw[i], "numeric_gw": numeric,
                            "absolute_error": abs(numeric - gw[i]),
                            "relative_error": abs(numeric - gw[i]) / max(abs(gw[i]), 1e-12)})
    fd = pd.DataFrame(fd_rows)
    fd.to_csv(OUT / "finite_difference.csv", index=False)
    if not np.isfinite(fd[["numeric_gw", "analytic_gw"]].to_numpy()).all() or fd.loc[fd.epsilon_w.eq(1e-3), "relative_error"].max() > .05:
        raise ValueError("Float64 gradient finite-difference check failed")
    budgets = protocol["model_only_edits"]["budgets_delta_w"]
    edited_rows, design_rows = [], []
    base_proxy = score(z64, mean_z, pc, mean_p, slope)
    for budget in budgets:
        new_w = w.copy()
        for i in top:
            new_w[i] = np.clip(w[i] - np.sign(gw[i]) * budget, 0, 1)
            design_rows.append({"budget": budget, "design_id": "top4_collective", "node_i": pairs[i][0],
                                "node_j": pairs[i][1], "old_K": k[i], "old_w": w[i],
                                "new_K": new_w[i] / l0[i], "new_w": new_w[i], "delta_w": new_w[i] - w[i]})
        new_k = torch.tensor(new_w / l0, dtype=torch.float64)
        new_z = encode_with_k(f64, sim, frame=0, group_index=group_index, physical_k=new_k).detach().numpy()
        new_proxy = score(new_z, mean_z, pc, mean_p, slope)
        linear_change = float(np.dot(gw, new_w - w))
        movement = new_z - z64
        alignment = float(np.dot(movement, -pc) / np.linalg.norm(movement)) if np.linalg.norm(movement) else np.nan
        edited_rows.append({"budget": budget, "design_id": "top4_collective", "z0": new_z[0], "z1": new_z[1],
                            "proxy_p_ratio": new_proxy, "linear_proxy_p_ratio": base_proxy + linear_change,
                            "proxy_change": new_proxy - base_proxy, "linear_proxy_change": linear_change,
                            "alignment": alignment})
    pd.DataFrame(edited_rows).to_csv(OUT / "edited_latents.csv", index=False)
    pd.DataFrame(design_rows).to_csv(OUT / "designs.csv", index=False)
    def metrics(df):
        actual = df.physical_p_ratio.to_numpy(float)
        pred = df.proxy_p_ratio.to_numpy(float)
        return {"pearson_r": float(np.corrcoef(actual, pred)[0, 1]),
                "r2": float(1 - np.sum((actual - pred)**2) / np.sum((actual - actual.mean())**2)),
                "valid": int(np.isfinite(actual * pred).sum()), "total": int(len(df))}
    result = {
        "status": "completed", "scope": "frozen AE-only directional surrogate; no edited physical verification",
        "fit": {"mean_z": mean_z.tolist(), "pc": pc.tolist(), "mean_p": mean_p, "slope": slope,
                "pc_variance_fraction": float(singular[0]**2 / np.sum(singular**2))},
        "calibration": metrics(cal), "evaluation": metrics(ev),
        "target": {"source": source, "trajectory_id": target_id, "z0": float(target.z0), "z1": float(target.z1),
                   "physical_p_ratio": float(target.physical_p_ratio), "proxy_p_ratio": float(target.proxy_p_ratio)},
        "top4": [{"node_i": pairs[i][0], "node_j": pairs[i][1], "gw": float(gw[i]),
                  "predicted_proxy_decrease_at_01": float(decrease[i])} for i in top],
        "validation": {"saved_latent_parity_max_abs": parity, "float64_latent_shift_max_abs": precision_shift,
                       "canonical_encoder_parity_max_abs": canonical_parity,
                       "max_fd_relative_error_eps_1e_3": float(fd.loc[fd.epsilon_w.eq(1e-3), "relative_error"].max())},
        "gradient_sign_counts": {"positive_gw": int(np.sum(gw > 0)), "negative_gw": int(np.sum(gw < 0)),
                                 "zero_gw": int(np.sum(gw == 0))},
        "sha256": {"protocol": sha(protocol_path), "checkpoint": sha(checkpoint), "manifest": sha(manifest_path),
                   "target_trajectory": sha(trajectory), "network_lmp": sha(network),
                   "initial_latents": sha(checkpoint.parent / "initial_latents.csv"),
                   "recipe": sha(checkpoint.parent / "recipe.json"),
                   "completed": sha(checkpoint.parent / "completed.json"),
                   "runner": sha(Path(__file__)), "latent_direction": sha(FROZEN_SRC / "lss/engineering/latent_direction.py")},
        "job_id": os.environ.get("PBS_JOBID"), "seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "failure.json").write_text(json.dumps({"status": "failed", "error": repr(error),
                                                     "job_id": os.environ.get("PBS_JOBID")}, indent=2) + "\n")
        raise
