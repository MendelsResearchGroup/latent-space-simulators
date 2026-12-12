"""Freeze p-readout-free initial-latent weak-spring restoration rankings."""
from __future__ import annotations

import json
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
OUT = PARENT / "latent_norm_followup"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
FROZEN_SRC = PARENT / "code_snapshot/src"
sys.path[:0] = [str(FROZEN_SRC), str(Path(__file__).parent)]
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
from prepare import network_inputs, replace_four, sha
sys.path.insert(0, str(FROZEN_SRC))

MODEL_PATHS = {
    "ae20": ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/ae.pt",
    "ae1": ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/ae.pt",
}
ARMS = ("ae20_initial_latent_jacobian_norm", "ae20_initial_latent_finite_norm",
        "ae1_initial_latent_jacobian_norm", "ae1_initial_latent_finite_norm")


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def vector_scores(bundle64: dict, sim: list, group_index: torch.Tensor,
                  physical_k: np.ndarray, rest: np.ndarray, weak: list[int]):
    k64 = torch.as_tensor(physical_k, dtype=torch.float64).detach().requires_grad_(True)
    z = encode_with_k(bundle64, sim, frame=0, group_index=group_index, physical_k=k64)
    jac_k = np.stack([torch.autograd.grad(z[j], k64, retain_graph=True)[0].detach().numpy()
                      for j in range(z.numel())])
    jac_w = jac_k / rest.reshape(1, -1)
    base = z.detach().numpy()
    finite = {}
    for i in weak:
        edited = k64.detach().clone()
        edited[i] = 1/rest[i]
        new = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                            physical_k=edited).detach().numpy()
        finite[i] = new-base
    if not np.isfinite(jac_w).all() or not np.isfinite(base).all() or \
       not all(np.isfinite(value).all() for value in finite.values()):
        raise ValueError("Nonfinite initial latent sensitivity")
    return k64, base, jac_w, finite


def audit_fd(model: str, index: int, pairs: list[tuple[int, int]], weak: list[int],
             top: dict, k64: torch.Tensor, rest: np.ndarray, jac_w: np.ndarray,
             bundle64: dict, sim: list, group_index: torch.Tensor,
             threshold: float) -> list[dict]:
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    representatives = []
    for arm in top:
        first = min(top[arm], key=lambda pair: (-np.linalg.norm(jac_w[:, pair_index[pair]]), pair))
        if first not in representatives:
            representatives.append(first)
    for pair in sorted((pairs[i] for i in weak),
                       key=lambda pair: (-np.linalg.norm(jac_w[:, pair_index[pair]]), pair)):
        if len(representatives) == 3:
            break
        if pair not in representatives:
            representatives.append(pair)
    rows = []
    for pair in representatives:
        i, eps = pair_index[pair], .001
        values = []
        for sign in (-1, 1):
            probe = k64.detach().clone()
            probe[i] += sign * eps/rest[i]
            values.append(encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                        physical_k=probe).detach().numpy())
        numeric = (values[1]-values[0])/(2*eps)
        vector_relative = float(np.linalg.norm(numeric-jac_w[:, i]) /
                                max(np.linalg.norm(jac_w[:, i]), 1e-10))
        if not np.isfinite(vector_relative) or vector_relative > threshold:
            raise ValueError(f"Vector Jacobian finite difference failed: {model}/{index}/{pair}: {vector_relative}")
        for component in range(len(numeric)):
            analytic = float(jac_w[component, i])
            relative = abs(float(numeric[component])-analytic)/max(abs(analytic), 1e-10)
            rows.append({"model": model, "trajectory_id": index, "pair": list(pair),
                         "latent_component": component, "epsilon_w": eps,
                         "analytic_dz_dw": analytic, "numeric_dz_dw": float(numeric[component]),
                         "relative_error": relative, "vector_relative_error": vector_relative})
    return rows


def snapshot() -> list[dict]:
    directory = OUT / "code_snapshot"
    shutil.copytree(FROZEN_SRC, directory / "src")
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in (".py", ".pbs"):
            shutil.copy2(path, directory / path.name)
    return [{"path": str(path.relative_to(directory)), "sha256": sha(path)}
            for path in sorted(directory.rglob("*")) if path.is_file()]


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("selection.json", "frozen_designs.json", "source_manifest.json",
                 "frozen_inputs", "code_snapshot"):
        if (OUT / name).exists():
            raise FileExistsError(f"Latent norm preparation already started: {name}")
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "declared_before_followup_preparation_or_physics" or \
       protocol["cohort_ids"] != [100, 119, 86] or tuple(protocol["arms"]) != ARMS:
        raise ValueError("Latent-norm protocol cohort or arms changed")
    declared_models = {row["name"]: row for row in protocol["models"]}
    if set(declared_models) != set(MODEL_PATHS):
        raise ValueError("Declared frozen AE model set changed")
    for model, path in MODEL_PATHS.items():
        if str(path.relative_to(ROOT)) != declared_models[model]["checkpoint"] or \
           sha(path) != declared_models[model]["checkpoint_sha256"]:
            raise ValueError(f"Frozen AE changed: {model}")
    prior_dirs = {"parent": PARENT, "ae20_full": PARENT/"ae20_full_latent_followup",
                  "autonomous": PARENT/"autonomous_followup"}
    prior = {}
    for origin, directory in prior_dirs.items():
        path = directory/"frozen_designs.json"
        declared = next(row for row in protocol["prior_studies"] if PARENT/row["directory"] == directory)
        if sha(path) != declared["frozen_designs_sha256"] or \
           sha(directory/"physical_results.csv") != declared["physical_results_sha256"]:
            raise ValueError(f"Prior frozen matrix changed: {origin}")
        prior[origin] = json.loads(path.read_text())
    parent_manifest = json.loads((PARENT/"source_manifest.json").read_text())
    if sha(Path(__file__).parent/"prepare.py") != parent_manifest["prepare_sha256"]:
        raise ValueError("Imported frozen preparation math changed")
    manifest = json.loads(MANIFEST.read_text())
    bundles = {name: (restore_ae(path), restore_ae(path, dtype=torch.float64))
               for name, path in MODEL_PATHS.items()}
    reused = {}
    prior_designs = {}
    for origin, directory in prior_dirs.items():
        prior_designs[origin] = {row["design_id"]: row for row in prior[origin]["designs"]}
        for row in prior[origin]["conditions"]:
            if row["arm"] == "baseline":
                continue
            key = (int(row["trajectory_id"]), tuple(tuple(pair) for pair in row["pairs"]))
            mapped_origin = "parent" if row.get("origin") == "parent" else origin
            reused.setdefault(key, (mapped_origin, row["design_id"]))
    inputs = OUT/"frozen_inputs"
    inputs.mkdir()
    designs, conditions, selections, edge_rows, fd_rows = [], [], [], [], []
    for index in protocol["cohort_ids"]:
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Original trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        pairs, group_index, graph_k = grouped_springs(sim)
        network, _, lines, coeff, bonds, physical_k, rest = network_inputs(index, pairs, graph_k.numpy())
        w = physical_k*rest
        weak = [i for i in range(len(pairs)) if w[i] <= .01]
        exact_zero = [i for i in range(len(pairs)) if physical_k[i] == 0]
        original = next(row for row in prior["parent"]["originals"] if int(row["trajectory_id"]) == index)
        if len(weak) != original["weak_count"] or sha(network) != original["original_network_sha256"]:
            raise ValueError(f"Parent original weak pool changed: {index}")
        baseline = next(row for row in prior["parent"]["conditions"] if int(row["trajectory_id"]) == index
                        and row["arm"] == "baseline")
        base_design = prior_designs["parent"][baseline["design_id"]]
        baseline_script = PARENT/base_design["script_path"]
        if sha(baseline_script) != base_design["script_sha256"]:
            raise ValueError(f"Parent baseline physical script changed: {index}")
        model_results = {}
        top_all = {}
        joint = {}
        parities = {}
        for model, (bundle32, bundle64) in bundles.items():
            canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
                node_feature_mode=bundle32["params"]["node_feature_mode"],
                normalizers=bundle32["normalizers"], device="cpu").detach().reshape(-1).numpy()
            encoded = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                                    physical_k=graph_k).detach().numpy()
            parity = float(np.max(np.abs(canonical-encoded)))
            if parity > 1e-5:
                raise ValueError(f"Initial latent encoder parity failed: {model}/{index}")
            parities[model] = parity
            k64, z0, jac_w, finite = vector_scores(bundle64, sim, group_index, physical_k, rest, weak)
            scores = {
                f"{model}_initial_latent_jacobian_norm": {i: float(np.linalg.norm(jac_w[:, i])*(1-w[i])) for i in weak},
                f"{model}_initial_latent_finite_norm": {i: float(np.linalg.norm(finite[i])) for i in weak},
            }
            top = {arm: tuple(sorted(pairs[i] for i in sorted(weak,
                        key=lambda i: (-values[i], pairs[i]))[:4])) for arm, values in scores.items()}
            fd_rows.extend(audit_fd(model, index, pairs, weak, top, k64, rest, jac_w,
                                    bundle64, sim, group_index, 1e-4))
            for arm, group in top.items():
                edited = k64.detach().clone()
                for pair in group:
                    i = pairs.index(pair)
                    edited[i] = 1/rest[i]
                new_z = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                      physical_k=edited).detach().numpy()
                joint[arm] = {"delta_z": (new_z-z0).tolist(),
                              "latent_displacement_norm": float(np.linalg.norm(new_z-z0))}
            for i in weak:
                edge_rows.append({"model": model, "source": "stiffness_low", "trajectory_id": index,
                    "node_i": pairs[i][0], "node_j": pairs[i][1], "old_k": float(physical_k[i]),
                    "new_k": float(1/rest[i]), "rest_length": float(rest[i]),
                    "old_w": float(w[i]), "delta_w": float(1-w[i]),
                    "z0": json.dumps(z0.tolist()),
                    "dz0_dw": json.dumps(jac_w[:, i].tolist()),
                    "single_restoration_delta_z": json.dumps(finite[i].tolist()),
                    "jacobian_norm_score": scores[f"{model}_initial_latent_jacobian_norm"][i],
                    "finite_norm_score": scores[f"{model}_initial_latent_finite_norm"][i]})
            model_results[model] = {"z0": z0.tolist(), "fp64_vs_fp32_initial_latent_shift_max_abs": float(np.max(np.abs(z0-encoded)))}
            top_all.update(top)
        if set(top_all) != set(ARMS):
            raise ValueError("Frozen latent norm arms differ from protocol")
        for arm in ARMS:
            group = top_all[arm]
            key = index, group
            if key in reused:
                origin, design_id = reused[key]
            else:
                origin, design_id = "followup", f"latent_norm_{index:05d}_{len(designs):03d}"
                edited, changes = replace_four(lines, coeff, bonds, group)
                directory = inputs/design_id
                directory.mkdir()
                network_path, script_path = directory/"network.lmp", directory/"in.compression"
                network_path.write_text("".join(edited))
                shutil.copy2(baseline_script, script_path)
                designs.append({"design_id": design_id, "source": "stiffness_low", "trajectory_id": index,
                    "network_path": str(network_path.relative_to(OUT)), "network_sha256": sha(network_path),
                    "script_path": str(script_path.relative_to(OUT)), "script_sha256": sha(script_path),
                    "changes": changes})
                reused[key] = origin, design_id
            conditions.append({"source": "stiffness_low", "trajectory_id": index,
                "arm": arm, "trial": -1, "pairs": [list(pair) for pair in group],
                "origin": origin, "design_id": design_id})
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "spring_count": len(pairs), "exact_zero_k_count": len(exact_zero),
            "weak_w_le_0p01_count": len(weak), "float32_encoder_parity_max_abs": parities,
            "models": model_results,
            "top_pairs": {arm: [list(pair) for pair in group] for arm, group in top_all.items()},
            "joint_four_latent_displacement": joint})
    if len(conditions) != 12 or len(fd_rows) != 36:
        raise ValueError("Latent norm condition or vector FD matrix changed")
    pd.DataFrame(edge_rows).to_csv(OUT/"weak_edge_scores.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT/"finite_difference.csv", index=False)
    dump(OUT/"selection.json", {"protocol_sha256": sha(protocol_path), "networks": selections,
        "weak_edge_scores_sha256": sha(OUT/"weak_edge_scores.csv"),
        "finite_difference_sha256": sha(OUT/"finite_difference.csv")})
    files = snapshot()
    dump(OUT/"source_manifest.json", {"snapshot_root": "code_snapshot", "files": files,
        "prepare_sha256": sha(Path(__file__)), "parent_source_manifest_sha256": sha(PARENT/"source_manifest.json"),
        "prior_frozen_designs_sha256": {name: sha(path/"frozen_designs.json") for name, path in prior_dirs.items()},
        "prior_physical_results_sha256": {name: sha(path/"physical_results.csv") for name, path in prior_dirs.items()},
        "protocol_sha256": sha(protocol_path),
        "model_sha256": {name: sha(path) for name, path in MODEL_PATHS.items()},
        "data_manifest_sha256": sha(MANIFEST), "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_seconds": time.monotonic()-started})
    dump(OUT/"frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(protocol_path),
        "prior_frozen_designs_sha256": {name: sha(path/"frozen_designs.json") for name, path in prior_dirs.items()},
        "prior_physical_results_sha256": {name: sha(path/"physical_results.csv") for name, path in prior_dirs.items()},
        "selection_sha256": sha(OUT/"selection.json"),
        "source_manifest_sha256": sha(OUT/"source_manifest.json"),
        "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "new_physical_designs": len(designs),
        "reused_conditions": sum(row["origin"] != "followup" for row in conditions),
        "frozen_designs_sha256": sha(OUT/"frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
