"""Freeze response-blind latent-importance restorations on a broader original cohort."""
from __future__ import annotations

import json
import importlib.util
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
OUT = PARENT / "latent_broad_followup"
FROZEN_PARENT = PARENT / "code_snapshot"
LATENT_SNAPSHOT = PARENT / "latent_norm_followup/code_snapshot"
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
sys.path[:0] = [str(FROZEN_PARENT / "src"), str(Path(__file__).parent), str(LATENT_SNAPSHOT)]
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
helper_spec = importlib.util.spec_from_file_location(
    "prepare_rc_physical", FROZEN_PARENT / "prepare_rc_physical.py")
helper = importlib.util.module_from_spec(helper_spec)
sys.modules["prepare_rc_physical"] = helper
helper_spec.loader.exec_module(helper)
from prepare import network_inputs, replace_four, freeze_script, sha
latent_spec = importlib.util.spec_from_file_location(
    "prepare_latent_norm", LATENT_SNAPSHOT / "prepare_latent_norm.py")
latent = importlib.util.module_from_spec(latent_spec)
sys.modules["prepare_latent_norm"] = latent
latent_spec.loader.exec_module(latent)
from prepare_latent_norm import vector_scores, audit_fd

MAIN_IDS = [80, 84, 90, 94, 95, 96, 97, 98, 99, 101, 104, 106, 107, 108, 109, 115]
ANCILLARY_IDS = [92]
ARMS = ("ae20_initial_latent_jacobian_norm", "ae20_initial_latent_finite_norm",
        "ae1_initial_latent_jacobian_norm", "ae1_initial_latent_finite_norm")
MODEL_PATHS = {
    "ae20": ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/ae.pt",
    "ae1": ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/ae.pt",
}
RANDOM_COUNT = 20


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def assert_protocol(protocol: dict) -> None:
    if protocol["cohort_ids"] != MAIN_IDS or protocol["ancillary_ids"] != ANCILLARY_IDS:
        raise ValueError("Declared original cohort changed")
    if tuple(protocol["arms"]) != ARMS or protocol["random_count"] != RANDOM_COUNT:
        raise ValueError("Declared arm or random matrix changed")
    declared = {row["name"]: row for row in protocol["models"]}
    if set(declared) != set(MODEL_PATHS):
        raise ValueError("Declared AE models changed")
    for name, path in MODEL_PATHS.items():
        if declared[name]["checkpoint"] != str(path.relative_to(ROOT)) or \
                declared[name]["checkpoint_sha256"] != sha(path):
            raise ValueError(f"Frozen AE checkpoint changed: {name}")
    if protocol["source"] != "stiffness_low":
        raise ValueError("Declared source changed")


def snapshot() -> list[dict]:
    directory = OUT / "code_snapshot"
    shutil.copytree(FROZEN_PARENT / "src", directory / "src")
    for name in ("prepare.py", "prepare_rc_physical.py", "run_physical.py"):
        shutil.copy2(FROZEN_PARENT / name, directory / name)
    shutil.copy2(LATENT_SNAPSHOT / "prepare_latent_norm.py", directory / "prepare_latent_norm.py")
    for name in ("prepare_latent_broad.py", "run_latent_broad.py",
                 "collect_latent_broad.py",
                 "latent_broad.pbs", "submit_latent_broad.py"):
        path = Path(__file__).parent / name
        if not path.is_file():
            raise FileNotFoundError(f"Required broad study source absent: {path}")
        shutil.copy2(path, directory / name)
    return [{"path": str(path.relative_to(directory)), "sha256": sha(path)}
            for path in sorted(directory.rglob("*")) if path.is_file()]


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("frozen_inputs", "selection.json", "frozen_designs.json",
                 "source_manifest.json", "code_snapshot"):
        if (OUT / name).exists():
            raise FileExistsError(f"Broad preparation already started: {name}")
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    assert_protocol(protocol)
    parent_source = json.loads((PARENT / "source_manifest.json").read_text())
    for name in ("prepare.py", "prepare_rc_physical.py", "run_physical.py"):
        expected = next(row["sha256"] for row in parent_source["files"] if row["path"] == name)
        if sha(FROZEN_PARENT / name) != expected:
            raise ValueError(f"Immutable parent source changed: {name}")
    if sha(Path(__file__).parent / "prepare.py") != parent_source["prepare_sha256"]:
        raise ValueError("Runtime-path-aware parent preparation differs from frozen math")
    latent_source = json.loads((PARENT / "latent_norm_followup/source_manifest.json").read_text())
    expected_latent = next(row["sha256"] for row in latent_source["files"]
                           if row["path"] == "prepare_latent_norm.py")
    if sha(LATENT_SNAPSHOT / "prepare_latent_norm.py") != expected_latent:
        raise ValueError("Frozen latent-vector score math changed")
    if protocol["status"] != "declared_before_preparation_and_physical_verification" or \
       sha(PARENT / "source_manifest.json") != protocol["parent_source_manifest_sha256"] or \
       sha(FROZEN_PARENT / "run_physical.py") != protocol["parent_runner_sha256"]:
        raise ValueError("Declared status or parent recipe changed")
    if sha(DATA_MANIFEST) != parent_source["data_manifest_sha256"]:
        raise ValueError("Frozen data manifest changed")
    inventory_path = ROOT / protocol["inventory_path"]
    if sha(inventory_path) != protocol["inventory_sha256"]:
        raise ValueError("Structural inventory changed")
    inventory = pd.read_csv(inventory_path)
    eligible = inventory.loc[inventory.source.eq("stiffness_low") &
        inventory.trajectory_id.between(80, 119) & inventory.weak_count.ge(7),
        "trajectory_id"].tolist()
    if sorted(set(eligible) - {86, 100, 119}) != MAIN_IDS:
        raise ValueError("Structurally eligible main cohort changed")
    manifest = json.loads(DATA_MANIFEST.read_text())
    bundles = {name: (restore_ae(path), restore_ae(path, dtype=torch.float64))
               for name, path in MODEL_PATHS.items()}
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    originals, designs, conditions, selections, edge_rows, fd_rows = [], [], [], [], [], []
    for index in MAIN_IDS + ANCILLARY_IDS:
        print(f"freezing original {index}", flush=True)
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Original trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        pairs, group_index, graph_k = grouped_springs(sim)
        network, script, lines, coeff, bonds, physical_k, rest = network_inputs(
            index, pairs, graph_k.numpy())
        w = physical_k * rest
        weak = [i for i in range(len(pairs)) if w[i] <= .01]
        zero = [i for i in range(len(pairs)) if physical_k[i] == 0]
        if (index in MAIN_IDS and len(weak) < 7) or (index == 92 and len(weak) != 4):
            raise ValueError(f"Declared weak pool invalid: {index}/{len(weak)}")
        script_text = freeze_script(script.read_text(), 904298 + index)
        originals.append({"source": "stiffness_low", "trajectory_id": index,
            "original_network_path": str(network), "original_network_sha256": sha(network),
            "original_script_path": str(script), "original_script_sha256": sha(script),
            "original_trajectory_path": str(trajectory),
            "original_trajectory_sha256": sha(trajectory),
            "thermal_seed": 904298 + index, "spring_count": len(pairs),
            "weak_count": len(weak), "exact_zero_k_count": len(zero)})
        top_all, parity, model_results, joint = {}, {}, {}, {}
        if index in MAIN_IDS:
            for model, (bundle32, bundle64) in bundles.items():
                canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
                    node_feature_mode=bundle32["params"]["node_feature_mode"],
                    normalizers=bundle32["normalizers"], device="cpu").detach().reshape(-1).numpy()
                encoded = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                                        physical_k=graph_k).detach().numpy()
                parity[model] = float(np.max(np.abs(canonical - encoded)))
                if parity[model] > 1e-5:
                    raise ValueError(f"Canonical encoder parity failed: {model}/{index}")
                k64, z0, jac_w, finite = vector_scores(bundle64, sim, group_index,
                                                         physical_k, rest, weak)
                scores = {
                    f"{model}_initial_latent_jacobian_norm": {
                        i: float(np.linalg.norm(jac_w[:, i]) * (1-w[i])) for i in weak},
                    f"{model}_initial_latent_finite_norm": {
                        i: float(np.linalg.norm(finite[i])) for i in weak},
                }
                top = {arm: tuple(sorted(pairs[i] for i in sorted(
                    weak, key=lambda i: (-values[i], pairs[i]))[:4]))
                    for arm, values in scores.items()}
                fd_rows.extend(audit_fd(model, index, pairs, weak, top, k64, rest,
                                        jac_w, bundle64, sim, group_index, 1e-4))
                for arm, group in top.items():
                    edited = k64.detach().clone()
                    for pair in group:
                        j = pairs.index(pair)
                        edited[j] = 1/rest[j]
                    new_z = encode_with_k(bundle64, sim, frame=0,
                        group_index=group_index, physical_k=edited).detach().numpy()
                    joint[arm] = {"delta_z": (new_z-z0).tolist(),
                                  "latent_displacement_norm": float(np.linalg.norm(new_z-z0))}
                for i in weak:
                    edge_rows.append({"model": model, "source": "stiffness_low",
                        "trajectory_id": index, "node_i": pairs[i][0], "node_j": pairs[i][1],
                        "old_k": float(physical_k[i]), "new_k": float(1/rest[i]),
                        "rest_length": float(rest[i]), "old_w": float(w[i]),
                        "delta_w": float(1-w[i]), "z0": json.dumps(z0.tolist()),
                        "dz0_dw": json.dumps(jac_w[:, i].tolist()),
                        "single_restoration_delta_z": json.dumps(finite[i].tolist()),
                        "jacobian_norm_score": scores[f"{model}_initial_latent_jacobian_norm"][i],
                        "finite_norm_score": scores[f"{model}_initial_latent_finite_norm"][i]})
                model_results[model] = {"z0": z0.tolist(),
                    "fp64_vs_fp32_initial_latent_shift_max_abs": float(np.max(np.abs(z0-encoded)))}
                top_all.update(top)
            if set(top_all) != set(ARMS):
                raise ValueError("Latent importance arms differ from protocol")
        rng = random.Random(20261004 + index)
        control_groups, seen = [], set()
        if index in MAIN_IDS:
            while len(control_groups) < RANDOM_COUNT:
                group = tuple(sorted(pairs[i] for i in rng.sample(weak, 4)))
                if group not in seen:
                    seen.add(group)
                    control_groups.append(group)
        groups = [("baseline", -1, tuple())]
        groups += [(arm, -1, top_all[arm]) for arm in ARMS] if index in MAIN_IDS else [
            ("ancillary_all_weak", -1, tuple(sorted(pairs[i] for i in weak)))]
        groups += [("random", trial, group) for trial, group in enumerate(control_groups)]
        by_group = {}
        for arm, trial, group in groups:
            if group not in by_group:
                design_id = f"stiffness_low_{index:05d}_{len(by_group):03d}"
                directory = inputs / design_id
                directory.mkdir()
                edited, changes = (lines, []) if not group else replace_four(lines, coeff, bonds, group)
                net_path, script_path = directory / "network.lmp", directory / "in.compression"
                net_path.write_text("".join(edited))
                script_path.write_text(script_text)
                if not group and sha(net_path) != sha(network):
                    raise ValueError(f"Baseline network bytes changed: {index}")
                designs.append({"design_id": design_id, "source": "stiffness_low",
                    "trajectory_id": index, "network_path": str(net_path.relative_to(OUT)),
                    "network_sha256": sha(net_path),
                    "script_path": str(script_path.relative_to(OUT)),
                    "script_sha256": sha(script_path), "changes": changes})
                by_group[group] = design_id
            conditions.append({"source": "stiffness_low", "trajectory_id": index,
                "arm": arm, "trial": trial, "pairs": [list(pair) for pair in group],
                "design_id": by_group[group]})
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "spring_count": len(pairs), "exact_zero_k_count": len(zero),
            "weak_w_le_0p01_count": len(weak), "float32_encoder_parity_max_abs": parity,
            "models": model_results,
            "top_pairs": {arm: [list(pair) for pair in group] for arm, group in top_all.items()},
            "joint_four_latent_displacement": joint,
            "random_pairs": [[list(pair) for pair in group] for group in control_groups]})
    if len(conditions) != 402 or len(fd_rows) != 192:
        raise ValueError("Broad condition or vector FD matrix changed")
    pd.DataFrame(edge_rows).to_csv(OUT / "weak_edge_scores.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT / "finite_difference.csv", index=False)
    dump(OUT / "selection.json", {"protocol_sha256": sha(protocol_path),
        "networks": selections, "weak_edge_scores_sha256": sha(OUT / "weak_edge_scores.csv"),
        "finite_difference_sha256": sha(OUT / "finite_difference.csv")})
    files = snapshot()
    source_manifest = {"snapshot_root": "code_snapshot", "files": files,
        "prepare_sha256": sha(Path(__file__)),
        "parent_source_manifest_sha256": sha(PARENT / "source_manifest.json"),
        "parent_prepare_sha256": sha(FROZEN_PARENT / "prepare.py"),
        "latent_norm_prepare_sha256": sha(LATENT_SNAPSHOT / "prepare_latent_norm.py"),
        "protocol_sha256": sha(protocol_path),
        "model_sha256": {name: sha(path) for name, path in MODEL_PATHS.items()},
        "data_manifest_sha256": sha(DATA_MANIFEST),
        "lammps_wrapper_sha256": parent_source["lammps_wrapper_sha256"],
        "lammps_binary_sha256": parent_source["lammps_binary_sha256"],
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_seconds": time.monotonic()-started}
    dump(OUT / "source_manifest.json", source_manifest)
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(protocol_path),
        "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "originals": originals, "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "physical_designs": len(designs),
        "finite_difference_component_rows": len(fd_rows),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
