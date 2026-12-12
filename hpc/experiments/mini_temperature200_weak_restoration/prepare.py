"""Freeze weak-spring restoration rankings and physical inputs before verification."""
from __future__ import annotations

import hashlib
import json
import random
import re
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500")]
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
from prepare_rc_physical import parse_lammps_data

OUT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
PROTOCOL = OUT / "protocol.json"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
INVENTORY = ROOT / "notebooks/results/mini_temperature200_along_weak_audit/structural_inventory.csv"
EVALUATION = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network/evaluation.csv"
ORIGINALS = ROOT.parent / "MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def proxy(z: np.ndarray, fit: dict) -> float:
    return float(fit["mean_p"] + fit["slope"] * np.dot(fit["pc"], z - fit["mean_z"]))


def fit_ae20_readout(protocol: dict, manifest: dict, bundle: dict) -> tuple[dict, list[dict]]:
    """Fit the declared downstream proxy on original calibration ID40..79 only."""
    labels_path = ROOT / protocol["models"]["initial_proxy_ae20"]["calibration_responses"]
    labels = pd.read_csv(labels_path)
    labels = labels.loc[labels.source.eq("stiffness_low")].sort_values("trajectory_id")
    if labels.trajectory_id.tolist() != list(range(40, 80)):
        raise ValueError("AE20 readout calibration split changed")
    rows = []
    for row in labels.itertuples():
        index = int(row.trajectory_id)
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        path = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(path) != record["trajectory_sha256"]:
            raise ValueError(f"AE20 calibration trajectory changed: {index}")
        sim = load_trajectory(path, source="stiffness_low", index=index, frames=1)
        z = encode_frame_latent(bundle["ae"], sim, 0, pos_dim=2,
            node_feature_mode=bundle["params"]["node_feature_mode"],
            normalizers=bundle["normalizers"], device="cpu").detach().reshape(-1).numpy()
        rows.append({"source": "stiffness_low", "trajectory_id": index,
                     "z0": float(z[0]), "z1": float(z[1]),
                     "physical_p_ratio": float(row.physical_p_ratio),
                     "trajectory_sha256": sha(path)})
    z = np.asarray([[row["z0"], row["z1"]] for row in rows])
    p = np.asarray([row["physical_p_ratio"] for row in rows])
    mean_z, mean_p = z.mean(0), float(p.mean())
    centered = z - mean_z
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    pc = vt[0].copy()
    projection = centered @ pc
    slope = float(np.dot(projection, p - mean_p) / np.dot(projection, projection))
    if slope < 0:
        pc *= -1
        slope *= -1
    if slope <= 0 or not np.isfinite(slope):
        raise ValueError("AE20 downstream PC/OLS readout undefined")
    fit = {"mean_z": mean_z.tolist(), "mean_p": mean_p, "pc": pc.tolist(),
           "slope": slope, "pc_variance_fraction": float(singular[0]**2 / np.sum(singular**2)),
           "calibration_ids": [40, 79], "calibration_count": 40,
           "labels_path": str(labels_path),
           "labels_sha256": sha(labels_path),
           "checkpoint_sha256": sha(ROOT / protocol["models"]["initial_proxy_ae20"]["checkpoint"]),
           "estimator": "existing physical frame499 fixed-side endpoint p; PC1/OLS on original ID40..79 initial latents"}
    return fit, rows


def initial_model_scores(bundle64: dict, sim: list, group_index: torch.Tensor,
                         physical_k: np.ndarray, rest: np.ndarray, weak: list[int],
                         fit: dict):
    k64 = torch.as_tensor(physical_k, dtype=torch.float64).detach().requires_grad_(True)
    z64 = encode_with_k(bundle64, sim, frame=0, group_index=group_index, physical_k=k64)
    base_proxy = proxy(z64.detach().numpy(), fit)
    score_t = fit["slope"] * torch.dot(torch.as_tensor(fit["pc"], dtype=torch.float64), z64)
    gw = torch.autograd.grad(score_t, k64)[0].detach().numpy() / rest
    if not np.isfinite(gw).all():
        raise ValueError("Nonfinite calibrated initial proxy derivative")
    finite_delta = {}
    for i in weak:
        edited_k = k64.detach().clone()
        edited_k[i] = 1 / rest[i]
        edited_z = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                 physical_k=edited_k).detach().numpy()
        finite_delta[i] = proxy(edited_z, fit) - base_proxy
    return k64, z64.detach().numpy(), base_proxy, gw, finite_delta


def finite_difference_rows(model: str, index: int, arms: tuple[str, ...], top: dict,
                           pairs: list[tuple[int, int]], weak: list[int],
                           gw: np.ndarray, k64: torch.Tensor, rest: np.ndarray,
                           bundle64: dict, sim: list, group_index: torch.Tensor,
                           fit: dict) -> list[dict]:
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    representative = []
    for arm in arms:
        first = min(top[arm], key=lambda p: (-abs(gw[pair_index[p]]), p))
        if first not in representative and len(representative) < 3:
            representative.append(first)
    for pair in sorted((pairs[i] for i in weak), key=lambda p: (-abs(gw[pair_index[p]]), p)):
        if len(representative) == 3:
            break
        if pair not in representative:
            representative.append(pair)
    rows = []
    for pair in representative:
        i, eps = pair_index[pair], .001
        values = []
        for sign in (-1, 1):
            probe = k64.detach().clone()
            probe[i] += sign * eps / rest[i]
            values.append(proxy(encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                              physical_k=probe).detach().numpy(), fit))
        numeric = (values[1] - values[0]) / (2 * eps)
        relative = abs(numeric - gw[i]) / max(abs(gw[i]), 1e-10)
        if not np.isfinite(relative) or relative > 1e-4:
            raise ValueError(f"Finite-difference gradient check failed: {model}/{index}/{pair}")
        rows.append({"model": model, "trajectory_id": index, "pair": list(pair),
                     "epsilon_w": eps, "analytic_dp_dw": float(gw[i]),
                     "numeric_dp_dw": numeric, "relative_error": relative})
    return rows


def assert_recipe(protocol: dict) -> None:
    if protocol["status"] != "declared_before_preparation_and_physical_verification":
        raise ValueError("Protocol was not frozen before preparation")
    if protocol["source"] != "stiffness_low" or protocol["cohort"]["ids"] != [100, 119, 86]:
        raise ValueError("Unexpected declared cohort")
    if protocol["intervention"]["count"] != 4 or protocol["controls"]["count_per_network"] != 20:
        raise ValueError("Unexpected edit/control count")
    if protocol["physical"]["compression_steps"] != 99800 or protocol["physical"]["frames"] != 500:
        raise ValueError("Unexpected physical horizon")
    for model in protocol["models"].values():
        if sha(ROOT / model["checkpoint"]) != model["sha256"]:
            raise ValueError("Frozen checkpoint changed")
    along = protocol["models"]["along_motion"]
    initial = protocol["models"]["initial_proxy"]
    if sha(ROOT / along["scores"]) != along["scores_sha256"]:
        raise ValueError("Frozen AE40 gradient artifact changed")
    if sha(ROOT / initial["readout_path"]) != initial["readout_sha256"]:
        raise ValueError("Frozen response readout changed")
    ae20 = protocol["models"]["initial_proxy_ae20"]
    if sha(ROOT / ae20["calibration_responses"]) != ae20["calibration_responses_sha256"]:
        raise ValueError("Frozen AE20 calibration labels changed")
    if protocol["controls"]["conditions_total"] != 84 or len(protocol["intervention"]["rankings"]) != 7:
        raise ValueError("Unexpected amended condition matrix")


def freeze_script(original: str, thermal_seed: int) -> str:
    velocity = f"velocity all create 1e-07 {thermal_seed} mom yes rot yes dist gaussian"
    if original.count(velocity) != 1 or original.count("run 299800\n") != 1:
        raise ValueError("Original thermal seed or compression command changed")
    dump_line = "dump_modify trajectory first yes\n"
    if original.count(dump_line) != 1 or "dump_modify trajectory format float" in original:
        raise ValueError("Original dump command changed")
    edited = original.replace("run 299800\n", "run 99800\n").replace(
        dump_line, dump_line + "dump_modify trajectory format float %.17g\n")
    if edited.count("run 99800\n") != 1 or edited.count("dump_modify trajectory format float %.17g\n") != 1:
        raise ValueError("Physical script edit failed")
    return edited


def network_inputs(index: int, pairs: list[tuple[int, int]], k: np.ndarray):
    directory = ORIGINALS / f"network_{index:05d}"
    network, script = directory / "network.lmp", directory / "in.compression"
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_lammps_data(lines)
    if set(pairs) != set(bonds) or len(pairs) != len(coeff) or len(set(bonds.values())) != len(bonds):
        raise ValueError(f"Original topology or bond typing differs: {index}")
    physical_k = np.asarray([coeff[bonds[p]][1] for p in pairs], dtype=float)
    rest = np.asarray([coeff[bonds[p]][2] for p in pairs], dtype=float)
    if np.max(np.abs(physical_k - k)) > 5.1e-7 or np.any(physical_k <= 0) or np.any(rest <= 0):
        raise ValueError(f"Original physical/graph coefficients differ: {index}")
    return network, script, lines, coeff, bonds, physical_k, rest


def replace_four(lines: list[str], coeff: dict, bonds: dict, group: tuple[tuple[int, int], ...]):
    edited = lines.copy()
    changes = []
    for pair in group:
        bond_type = bonds[pair]
        line_idx, old_k, rest = coeff[bond_type]
        new_k = 1.0 / rest
        match = re.fullmatch(r"(\s*\d+\s+)(\S+)(.*\n)", lines[line_idx])
        if match is None or new_k <= old_k:
            raise ValueError(f"Cannot restore original weak bond {pair}")
        edited[line_idx] = match.group(1) + format(new_k, ".17g") + match.group(3)
        changes.append({"pair": list(pair), "bond_type": bond_type, "old_k": old_k,
                        "new_k": new_k, "old_w": old_k * rest, "new_w": new_k * rest,
                        "rest_length": rest})
    changed = [i for i, (a, b) in enumerate(zip(lines, edited)) if a != b]
    if len(changed) != 4 or len(lines) != len(edited):
        raise ValueError("Restoration changed anything other than four K lines")
    return edited, changes


def snapshot_sources() -> tuple[Path, list[dict]]:
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/lss", snapshot / "src/lss", ignore=ignore)
    shutil.copytree(ROOT.parent / "MetaForge/src/auxetic", snapshot / "src/auxetic", ignore=ignore)
    graph_utils = ROOT.parent / "DL-course-project/.venv/lib/python3.10/site-packages/graph_utils"
    shutil.copytree(graph_utils, snapshot / "src/graph_utils", ignore=ignore)
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix not in (".py", ".pbs"):
            continue
        shutil.copy2(path, snapshot / path.name)
    helper = ROOT / "hpc/experiments/mini_temperature200_frames500/prepare_rc_physical.py"
    shutil.copy2(helper, snapshot / helper.name)
    files = [{"path": str(path.relative_to(snapshot)), "sha256": sha(path)}
             for path in sorted(snapshot.rglob("*")) if path.is_file()]
    return snapshot, files


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    if any((OUT / name).exists() for name in ("frozen_inputs", "selection.json", "frozen_designs.json", "source_manifest.json", "code_snapshot")):
        raise FileExistsError("Preparation already started; preserve existing artifacts")
    protocol = json.loads(PROTOCOL.read_text())
    assert_recipe(protocol)
    manifest = json.loads(MANIFEST.read_text())
    inventory = pd.read_csv(INVENTORY).set_index("trajectory_id")
    evaluation = pd.read_csv(EVALUATION).set_index("trajectory_id")
    expected_ids = sorted(inventory.loc[inventory.weak_count.ge(4)].index,
                          key=lambda i: (evaluation.loc[i, "physical_p_ratio"], int(i)))[:3]
    if expected_ids != protocol["cohort"]["ids"]:
        raise ValueError(f"Response-selected development cohort changed: {expected_ids}")
    gradients = pd.read_csv(ROOT / protocol["models"]["along_motion"]["scores"])
    readout = json.loads((ROOT / protocol["models"]["initial_proxy"]["readout_path"]).read_text())
    fit = readout["fit"]
    if len(fit["mean_z"]) != 2 or len(fit["pc"]) != 2 or fit["slope"] <= 0:
        raise ValueError("Frozen PC/OLS readout changed")
    model_path = ROOT / protocol["models"]["initial_proxy"]["checkpoint"]
    f32, f64 = restore_ae(model_path), restore_ae(model_path, dtype=torch.float64)
    saved_latents = pd.read_csv(model_path.parent / "initial_latents.csv")
    ae20_path = ROOT / protocol["models"]["initial_proxy_ae20"]["checkpoint"]
    ae20_f32, ae20_f64 = restore_ae(ae20_path), restore_ae(ae20_path, dtype=torch.float64)
    ae20_fit, ae20_calibration = fit_ae20_readout(protocol, manifest, ae20_f32)
    pd.DataFrame(ae20_calibration).to_csv(OUT / "ae20_calibration.csv", index=False)
    dump(OUT / "ae20_readout.json", {"fit": ae20_fit,
        "calibration_encoding_sha256": sha(OUT / "ae20_calibration.csv"),
        "protocol_sha256": sha(PROTOCOL),
        "source": "stiffness_low", "split": "original_ids_40_79",
        "claim": "Post-fit response-calibrated initial latent readout, not autonomous position prediction"})
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    originals, selections, designs, conditions, all_edges, fd_rows = [], [], [], [], [], []

    for index in protocol["cohort"]["ids"]:
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if record["source_index"] != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Cached original trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        pairs, group_index, graph_k = grouped_springs(sim)
        network, script, lines, coeff, bonds, physical_k, rest = network_inputs(index, pairs, graph_k.numpy())
        w = physical_k * rest
        weak = [i for i in range(len(pairs)) if w[i] <= .01]
        if len(weak) != int(inventory.loc[index, "weak_count"]) or len(weak) < 4:
            raise ValueError(f"Weak pool changed: {index}")
        if abs(float(evaluation.loc[index, "physical_p_ratio"]) -
               protocol["cohort"]["original_recorded_endpoint_p"][protocol["cohort"]["ids"].index(index)]) > 5e-7:
            raise ValueError(f"Recorded original endpoint changed: {index}")
        canonical = encode_frame_latent(f32["ae"], sim, 0, pos_dim=2,
            node_feature_mode=f32["params"]["node_feature_mode"],
            normalizers=f32["normalizers"], device="cpu").detach().reshape(-1).numpy()
        encoded32 = encode_with_k(f32, sim, frame=0, group_index=group_index,
                                   physical_k=graph_k).detach().numpy()
        saved = saved_latents.loc[(saved_latents.source == "stiffness_low") &
                                  (saved_latents.trajectory_id == index)]
        if len(saved) != 1:
            raise ValueError(f"Saved latent identity missing: {index}")
        saved_z = saved[["z0", "z1"]].iloc[0].to_numpy(float)
        canonical_parity = float(np.max(np.abs(encoded32 - canonical)))
        saved_parity = float(np.max(np.abs(encoded32 - saved_z)))
        if max(canonical_parity, saved_parity) > 1e-5:
            raise ValueError(f"Frozen initial latent parity failed: {index}")
        k64, z64, base_proxy, gw, finite_delta = initial_model_scores(
            f64, sim, group_index, physical_k, rest, weak, fit)
        ae20_canonical = encode_frame_latent(ae20_f32["ae"], sim, 0, pos_dim=2,
            node_feature_mode=ae20_f32["params"]["node_feature_mode"],
            normalizers=ae20_f32["normalizers"], device="cpu").detach().reshape(-1).numpy()
        ae20_encoded32 = encode_with_k(ae20_f32, sim, frame=0, group_index=group_index,
                                       physical_k=graph_k).detach().numpy()
        ae20_canonical_parity = float(np.max(np.abs(ae20_canonical - ae20_encoded32)))
        if ae20_canonical_parity > 1e-5:
            raise ValueError(f"AE20 canonical encoder parity failed: {index}")
        ae20_k64, ae20_z64, ae20_base_proxy, ae20_gw, ae20_finite_delta = initial_model_scores(
            ae20_f64, sim, group_index, physical_k, rest, weak, ae20_fit)
        prior = gradients.loc[gradients.trajectory_id.eq(index)]
        by_pair = {(int(row.node_i), int(row.node_j)): row for row in prior.itertuples()}
        if set(by_pair) != set(pairs):
            raise ValueError(f"Existing AE40 score topology mismatch: {index}")
        scores = {
            "along_motion": {i: float(by_pair[pairs[i]].mean_abs_dscalar_dw * (1 - w[i])) for i in weak},
            "initial_gradient": {i: float(gw[i] * (1 - w[i])) for i in weak},
            "initial_abs_gradient": {i: float(abs(gw[i]) * (1 - w[i])) for i in weak},
            "finite_restoration": {i: float(finite_delta[i]) for i in weak},
            "ae20_initial_gradient": {i: float(ae20_gw[i] * (1 - w[i])) for i in weak},
            "ae20_initial_abs_gradient": {i: float(abs(ae20_gw[i]) * (1 - w[i])) for i in weak},
            "ae20_finite_restoration": {i: float(ae20_finite_delta[i]) for i in weak},
        }
        top = {arm: tuple(sorted((pairs[i] for i in sorted(weak,
                    key=lambda i: (-values[i], pairs[i]))[:4])))
               for arm, values in scores.items()}
        if set(top) != set(protocol["intervention"]["rankings"]):
            raise ValueError("Ranking arms differ from frozen protocol")
        pair_index = {pair: i for i, pair in enumerate(pairs)}
        fd_rows.extend(finite_difference_rows("initial_proxy_seed456", index,
            ("initial_gradient", "initial_abs_gradient", "finite_restoration"),
            top, pairs, weak, gw, k64, rest, f64, sim, group_index, fit))
        fd_rows.extend(finite_difference_rows("initial_proxy_ae20_seed123", index,
            ("ae20_initial_gradient", "ae20_initial_abs_gradient", "ae20_finite_restoration"),
            top, pairs, weak, ae20_gw, ae20_k64, rest, ae20_f64, sim,
            group_index, ae20_fit))
        rng = random.Random(20261004 + index)
        control_groups, seen = [], set()
        while len(control_groups) < 20:
            group = tuple(sorted(pairs[i] for i in rng.sample(weak, 4)))
            if group in seen:
                continue
            seen.add(group)
            control_groups.append(group)
        groups = [("baseline", -1, tuple())]
        groups += [(arm, -1, top[arm]) for arm in protocol["intervention"]["rankings"]]
        groups += [("random", trial, group) for trial, group in enumerate(control_groups)]
        thermal = 904298 + index
        edited_script = freeze_script(script.read_text(), thermal)
        by_group = {}
        for arm, trial, group in groups:
            if group not in by_group:
                design_id = f"stiffness_low_{index:05d}_{len(by_group):03d}"
                folder = inputs / design_id
                folder.mkdir()
                edited, changes = (lines, []) if not group else replace_four(lines, coeff, bonds, group)
                net_path, script_path = folder / "network.lmp", folder / "in.compression"
                net_path.write_text("".join(edited))
                script_path.write_text(edited_script)
                if not group and sha(net_path) != sha(network):
                    raise ValueError(f"Baseline network bytes changed: {index}")
                designs.append({"design_id": design_id, "source": "stiffness_low",
                                "trajectory_id": index, "network_path": str(net_path.relative_to(OUT)),
                                "network_sha256": sha(net_path),
                                "script_path": str(script_path.relative_to(OUT)),
                                "script_sha256": sha(script_path), "changes": changes})
                by_group[group] = design_id
            conditions.append({"source": "stiffness_low", "trajectory_id": index,
                               "arm": arm, "trial": trial, "pairs": [list(p) for p in group],
                               "design_id": by_group[group]})
        joint = {}
        for arm, group in top.items():
            is_ae20 = arm.startswith("ae20_")
            edited_k = (ae20_k64 if is_ae20 else k64).detach().clone()
            for pair in group:
                edited_k[pair_index[pair]] = 1 / rest[pair_index[pair]]
            arm_bundle, arm_fit = (ae20_f64, ae20_fit) if is_ae20 else (f64, fit)
            joint[arm] = proxy(encode_with_k(arm_bundle, sim, frame=0,
                group_index=group_index, physical_k=edited_k).detach().numpy(), arm_fit) - (
                    ae20_base_proxy if is_ae20 else base_proxy)
        for i in weak:
            all_edges.append({"source": "stiffness_low", "trajectory_id": index,
                "node_i": pairs[i][0], "node_j": pairs[i][1], "old_k": physical_k[i],
                "rest_length": rest[i], "old_w": w[i], "restoration_delta_w": 1-w[i],
                "along_motion_score": scores["along_motion"][i],
                "initial_dp_dw": gw[i], "initial_gradient_score": scores["initial_gradient"][i],
                "initial_abs_gradient_score": scores["initial_abs_gradient"][i],
                "single_restoration_proxy_delta": finite_delta[i],
                "ae20_initial_dp_dw": ae20_gw[i],
                "ae20_initial_gradient_score": scores["ae20_initial_gradient"][i],
                "ae20_initial_abs_gradient_score": scores["ae20_initial_abs_gradient"][i],
                "ae20_single_restoration_proxy_delta": ae20_finite_delta[i]})
        originals.append({"source": "stiffness_low", "trajectory_id": index,
            "original_network_path": str(network), "original_network_sha256": sha(network),
            "original_script_path": str(script), "original_script_sha256": sha(script),
            "original_trajectory_path": str(trajectory),
            "original_trajectory_sha256": sha(trajectory), "thermal_seed": thermal,
            "spring_count": len(pairs), "weak_count": len(weak)})
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "recorded_original_endpoint_p": float(evaluation.loc[index, "physical_p_ratio"]),
            "saved_latent_parity_max_abs": saved_parity,
            "canonical_encoder_parity_max_abs": canonical_parity,
            "float64_physical_k_latent_shift_max_abs": float(np.max(np.abs(z64 - encoded32))),
            "fp64_initial_proxy": base_proxy,
            "ae20_canonical_encoder_parity_max_abs": ae20_canonical_parity,
            "ae20_float64_physical_k_latent_shift_max_abs": float(np.max(np.abs(ae20_z64 - ae20_encoded32))),
            "ae20_fp64_initial_proxy": ae20_base_proxy,
            "top_pairs": {arm: [list(p) for p in group] for arm, group in top.items()},
            "joint_four_proxy_delta": joint,
            "random_pairs": [[list(p) for p in group] for group in control_groups]})

    if len(conditions) != 84 or any(len([c for c in conditions if c["trajectory_id"] == i]) != 28
                                 for i in protocol["cohort"]["ids"]):
        raise ValueError("Declared condition matrix count changed")
    pd.DataFrame(all_edges).to_csv(OUT / "weak_edge_scores.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT / "finite_difference.csv", index=False)
    dump(OUT / "selection.json", {"protocol_sha256": sha(PROTOCOL), "networks": selections,
        "weak_edge_scores_sha256": sha(OUT / "weak_edge_scores.csv"),
        "finite_difference_sha256": sha(OUT / "finite_difference.csv")})
    snapshot, files = snapshot_sources()
    source_manifest = {"snapshot_root": str(snapshot.relative_to(OUT)), "files": files,
        "protocol_sha256": sha(PROTOCOL), "prepare_sha256": sha(Path(__file__)),
        "data_manifest_sha256": sha(MANIFEST), "structural_inventory_sha256": sha(INVENTORY),
        "endpoint_evaluation_sha256": sha(EVALUATION),
        "seed456_saved_latents_sha256": sha(model_path.parent / "initial_latents.csv"),
        "ae20_readout_sha256": sha(OUT / "ae20_readout.json"),
        "ae20_calibration_sha256": sha(OUT / "ae20_calibration.csv"),
        "prepare_elapsed_seconds": time.monotonic() - started,
        "prepare_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "model_sha256": {name: sha(ROOT / value["checkpoint"]) for name, value in protocol["models"].items()},
        "lammps_wrapper_sha256": sha(LMP), "lammps_binary_sha256": sha(BINARY),
        "originals": originals}
    dump(OUT / "source_manifest.json", source_manifest)
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(PROTOCOL), "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "originals": originals, "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "unique_designs": len(designs),
                      "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
