"""Freeze the declared full-two-coordinate AE20 weak-restoration follow-up."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
FROZEN_SRC = PARENT / "code_snapshot/src"
sys.path[:0] = [str(FROZEN_SRC), str(Path(__file__).parent)]
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
from prepare import (finite_difference_rows, initial_model_scores, network_inputs,
                     replace_four, sha)
sys.path.insert(0, str(FROZEN_SRC))

OUT = PARENT / "ae20_full_latent_followup"
PROTOCOL = OUT / "protocol.json"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def readout(protocol: dict) -> tuple[dict, pd.DataFrame]:
    path = PARENT / "ae20_calibration.csv"
    if sha(path) != protocol["readout"]["calibration_sha256"]:
        raise ValueError("Original AE20 calibration encoding changed")
    cal = pd.read_csv(path).sort_values("trajectory_id")
    if cal.source.unique().tolist() != ["stiffness_low"] or cal.trajectory_id.tolist() != list(range(40, 80)):
        raise ValueError("AE20 calibration split changed")
    z = cal[["z0", "z1"]].to_numpy(float)
    p = cal.physical_p_ratio.to_numpy(float)
    mean_z, mean_p = z.mean(0), float(p.mean())
    beta = np.linalg.lstsq(z - mean_z, p - mean_p, rcond=None)[0]
    norm = float(np.linalg.norm(beta))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Full two-coordinate OLS direction undefined")
    prediction = mean_p + (z - mean_z) @ beta
    r2 = float(1 - np.square(prediction-p).sum()/np.square(p-mean_p).sum())
    fit = {"mean_z": mean_z.tolist(), "mean_p": mean_p, "beta": beta.tolist(),
           "pc": (beta/norm).tolist(), "slope": norm, "calibration_r2": r2,
           "calibration_valid": 40, "calibration_total": 40,
           "calibration_ids": [40, 79], "calibration_sha256": sha(path),
           "checkpoint_sha256": protocol["checkpoint_sha256"],
           "estimator": "full two-coordinate centered OLS on original stiffness_low frame499 endpoint p"}
    return fit, cal


def snapshot() -> list[dict]:
    directory = OUT / "code_snapshot"
    directory.mkdir()
    parent_src = PARENT / "code_snapshot/src"
    shutil.copytree(parent_src, directory / "src")
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in (".py", ".pbs"):
            shutil.copy2(path, directory / path.name)
    return [{"path": str(path.relative_to(directory)), "sha256": sha(path)}
            for path in sorted(directory.rglob("*")) if path.is_file()]


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    if any((OUT / name).exists() for name in ("readout.json", "selection.json", "frozen_designs.json",
                                             "source_manifest.json", "frozen_inputs", "code_snapshot")):
        raise FileExistsError("Follow-up preparation already started")
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["status"] != "declared_before_followup_preparation_or_physics" or protocol["cohort_ids"] != [100, 119, 86]:
        raise ValueError("Follow-up protocol changed")
    if protocol["arms"] != ["ae20_full_initial_gradient", "ae20_full_initial_abs_gradient",
                             "ae20_full_finite_restoration"]:
        raise ValueError("Follow-up ranking arms changed")
    model = ROOT / protocol["checkpoint"]
    if sha(model) != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen AE20 checkpoint changed")
    parent_frozen_path = PARENT / "frozen_designs.json"
    if sha(PARENT / "protocol.json") != protocol["parent_protocol_sha256"] or \
       sha(parent_frozen_path) != protocol["parent_frozen_designs_sha256"]:
        raise ValueError("Parent protocol or frozen matrix changed")
    parent = json.loads(parent_frozen_path.read_text())
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    if sha(Path(__file__).parent / "prepare.py") != parent_manifest["prepare_sha256"]:
        raise ValueError("Imported parent preparation math changed")
    manifest = json.loads(MANIFEST.read_text())
    fit, cal = readout(protocol)
    dump(OUT / "readout.json", {"fit": fit, "protocol_sha256": sha(PROTOCOL),
        "scope": "Downstream response-calibrated initial latent readout; no edited physical labels"})
    bundle32, bundle64 = restore_ae(model), restore_ae(model, dtype=torch.float64)
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    parent_designs = {row["design_id"]: row for row in parent["designs"]}
    existing = {(int(row["trajectory_id"]), tuple(tuple(pair) for pair in row["pairs"])): row["design_id"]
                for row in parent["conditions"]}
    designs, conditions, selections, edge_rows, fd_rows = [], [], [], [], []

    for index in protocol["cohort_ids"]:
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Original trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        pairs, group_index, graph_k = grouped_springs(sim)
        network, _, lines, coeff, bonds, physical_k, rest = network_inputs(index, pairs, graph_k.numpy())
        w = physical_k * rest
        weak = [i for i in range(len(pairs)) if w[i] <= .01]
        original = next(row for row in parent["originals"] if int(row["trajectory_id"]) == index)
        if len(weak) != original["weak_count"] or sha(network) != original["original_network_sha256"]:
            raise ValueError(f"Parent original/weak pool changed: {index}")
        canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
            node_feature_mode=bundle32["params"]["node_feature_mode"],
            normalizers=bundle32["normalizers"], device="cpu").detach().reshape(-1).numpy()
        encoded = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                                physical_k=graph_k).detach().numpy()
        parity = float(np.max(np.abs(canonical - encoded)))
        if parity > 1e-5:
            raise ValueError(f"AE20 initial encoder parity failed: {index}")
        k64, z64, base_proxy, gw, finite = initial_model_scores(
            bundle64, sim, group_index, physical_k, rest, weak, fit)
        scores = {
            "ae20_full_initial_gradient": {i: float(gw[i] * (1-w[i])) for i in weak},
            "ae20_full_initial_abs_gradient": {i: float(abs(gw[i]) * (1-w[i])) for i in weak},
            "ae20_full_finite_restoration": {i: float(finite[i]) for i in weak},
        }
        top = {arm: tuple(sorted((pairs[i] for i in sorted(weak,
                    key=lambda i: (-values[i], pairs[i]))[:4])))
               for arm, values in scores.items()}
        fd_rows.extend(finite_difference_rows("ae20_full_2d", index, tuple(protocol["arms"]), top,
            pairs, weak, gw, k64, rest, bundle64, sim, group_index, fit))
        pair_index = {pair: i for i, pair in enumerate(pairs)}
        joint = {}
        for arm, group in top.items():
            edited_k = k64.detach().clone()
            for pair in group:
                edited_k[pair_index[pair]] = 1/rest[pair_index[pair]]
            edited_z = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                     physical_k=edited_k).detach().numpy()
            joint[arm] = float(fit["mean_p"] + fit["slope"] * np.dot(fit["pc"], edited_z-fit["mean_z"]) - base_proxy)
        baseline = next(row for row in parent["conditions"] if int(row["trajectory_id"]) == index
                        and row["arm"] == "baseline")
        baseline_script = PARENT / parent_designs[baseline["design_id"]]["script_path"]
        if sha(baseline_script) != parent_designs[baseline["design_id"]]["script_sha256"]:
            raise ValueError(f"Frozen parent physical script changed: {index}")
        for arm, group in top.items():
            key = index, group
            if key in existing:
                design_id = existing[key]
                origin = "parent" if design_id in parent_designs else "followup"
            else:
                design_id, origin = f"ae20_full_{index:05d}_{len(designs):03d}", "followup"
                edited, changes = replace_four(lines, coeff, bonds, group)
                directory = inputs / design_id
                directory.mkdir()
                network_path, script_path = directory / "network.lmp", directory / "in.compression"
                network_path.write_text("".join(edited))
                shutil.copy2(baseline_script, script_path)
                designs.append({"design_id": design_id, "source": "stiffness_low", "trajectory_id": index,
                    "network_path": str(network_path.relative_to(OUT)), "network_sha256": sha(network_path),
                    "script_path": str(script_path.relative_to(OUT)), "script_sha256": sha(script_path),
                    "changes": changes})
                existing[key] = design_id
            conditions.append({"source": "stiffness_low", "trajectory_id": index,
                "arm": arm, "trial": -1, "pairs": [list(pair) for pair in group],
                "origin": origin, "design_id": design_id})
        for i in weak:
            edge_rows.append({"source": "stiffness_low", "trajectory_id": index,
                "node_i": pairs[i][0], "node_j": pairs[i][1], "old_k": physical_k[i],
                "rest_length": rest[i], "old_w": w[i], "restoration_delta_w": 1-w[i],
                "full_dp_dw": gw[i], "signed_score": scores["ae20_full_initial_gradient"][i],
                "abs_score": scores["ae20_full_initial_abs_gradient"][i],
                "single_restoration_proxy_delta": finite[i]})
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "canonical_encoder_parity_max_abs": parity,
            "float64_physical_k_latent_shift_max_abs": float(np.max(np.abs(z64-encoded))),
            "baseline_proxy": base_proxy,
            "top_pairs": {arm: [list(pair) for pair in group] for arm, group in top.items()},
            "joint_four_proxy_delta": joint})

    if len(conditions) != 9 or len(fd_rows) != 9:
        raise ValueError("Declared follow-up condition or FD matrix changed")
    pd.DataFrame(edge_rows).to_csv(OUT / "weak_edge_scores.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT / "finite_difference.csv", index=False)
    dump(OUT / "selection.json", {"protocol_sha256": sha(PROTOCOL),
        "readout_sha256": sha(OUT / "readout.json"), "networks": selections,
        "weak_edge_scores_sha256": sha(OUT / "weak_edge_scores.csv"),
        "finite_difference_sha256": sha(OUT / "finite_difference.csv")})
    files = snapshot()
    dump(OUT / "source_manifest.json", {"snapshot_root": "code_snapshot", "files": files,
        "prepare_sha256": sha(Path(__file__)), "parent_prepare_sha256": parent_manifest["prepare_sha256"],
        "parent_source_manifest_sha256": sha(PARENT / "source_manifest.json"),
        "parent_frozen_designs_sha256": sha(parent_frozen_path),
        "protocol_sha256": sha(PROTOCOL), "checkpoint_sha256": sha(model),
        "data_manifest_sha256": sha(MANIFEST), "elapsed_seconds": time.monotonic()-started})
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(PROTOCOL), "parent_frozen_designs_sha256": sha(parent_frozen_path),
        "readout_sha256": sha(OUT / "readout.json"), "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "new_physical_designs": len(designs),
                      "reused_parent_conditions": sum(row["origin"] == "parent" for row in conditions),
                      "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
