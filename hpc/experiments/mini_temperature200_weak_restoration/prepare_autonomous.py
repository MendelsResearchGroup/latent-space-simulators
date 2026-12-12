"""Freeze AE20 autonomous position-response gradients and four-spring designs.

The only observed model input is the original frame-zero graph. Physical p is
computed from 500 autonomously decoded positions, never used for model fitting.
Run this only after the autonomous follow-up protocol is frozen and reviewed.
"""
from __future__ import annotations

import copy
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
OUT = PARENT / "autonomous_followup"
MODEL = ROOT / "notebooks/results/mini_temperature200_frames500/joint_low"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
FROZEN_SRC = PARENT / "code_snapshot/src"
sys.path[:0] = [str(FROZEN_SRC), str(ROOT.parent / "MetaForge/src"), str(Path(__file__).parent)]

from lss.dynamics.canonical import make_canonical_propagator
from lss.dynamics.position_evaluation import _pref
from lss.dynamics.simulation import batch_delta_graphs
from lss.dynamics.training import (decode_latent_positions, encode_frame_latent,
                                   encode_reference_context, latent_step, LatentNormalizer)
from lss.engineering.latent_direction import grouped_springs, load_trajectory, restore_ae
from prepare import network_inputs, replace_four, sha
sys.path.insert(0, str(FROZEN_SRC))


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def double_bundle(bundle: dict) -> dict:
    """Keep every learned path and saved normalization constant in FP64."""
    bundle["ae"] = bundle["ae"].double().eval()
    bundle["dyn"] = bundle["dyn"].double().eval()
    for model in (bundle["ae"], bundle["dyn"]):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    bundle["normalizers"] = {key: value.double() for key, value in bundle["normalizers"].items()}
    stats = bundle["latent_stats"]
    for key, value in vars(stats).items():
        if isinstance(value, torch.Tensor):
            setattr(stats, key, value.double())
    return bundle


def restore_autonomous(checkpoint: Path, recipe: dict) -> dict:
    """Restore only frozen model states and statistics, without resolving datasets."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    params, cfg, stats = saved["params"], recipe["config"], saved["stats"]
    exact = {"propagator_model": "delta_mlp", "propagator_loss": "delta",
             "propagator_use_static_context": True, "propagator_context_pool": "mean",
             "propagator_context_include_temperature": False,
             "propagator_context_include_source_id": False,
             "graph_context_dim": 16, "latent_dim": 2, "propagator_hidden_size": 64}
    for key, value in exact.items():
        configured = cfg["ae_config"]["latent_dim"] if key == "latent_dim" else cfg[key]
        if params[key] != value or configured != value:
            raise ValueError(f"Frozen propagator architecture changed: {key}")
    if params["ae_target_mode"] != "normalized_delta":
        raise ValueError("Frozen AE target mode changed")
    ae_bundle = restore_ae(checkpoint)
    dyn = make_canonical_propagator()
    dyn.load_state_dict(saved["dyn_state_dict"], strict=True)
    dyn.eval()
    latent_keys = ("z_mean", "z_std", "dz_mean", "dz_std", "z_next_mean",
                   "z_next_std", "context_mean", "context_std")
    latent_stats = LatentNormalizer.from_dict({key: stats[key] for key in latent_keys if key in stats})
    return {**ae_bundle, "dyn": dyn, "latent_stats": latent_stats}


def prepare_frame(bundle: dict, reference, group_index: torch.Tensor) -> dict:
    packed = batch_delta_graphs([[reference]], [(0, 0)], pos_dim=2, device="cpu",
        node_feature_mode=bundle["params"]["node_feature_mode"],
        edge_mode=bundle["params"]["edge_mode"])
    if bundle["ae"].edge_mode != "compact_stored" or bundle["params"]["ae_target_mode"] != "normalized_delta":
        raise ValueError("Frozen AE graph/target modes changed")
    if packed["ref_edge_attr"].shape[0] != group_index.numel():
        raise ValueError("Directed spring count changed")
    dtype = next(bundle["ae"].parameters()).dtype
    return {key: value.to(dtype) if value.is_floating_point() else value
            for key, value in packed.items()}


def rollout_p(bundle: dict, reference, packed: dict, group_index: torch.Tensor,
              k: torch.Tensor, sides: dict,
              *, return_curve: bool = False, return_positions: bool = False):
    """Differentiate K through initial encoding, static context and decoding."""
    norm, ae, dyn = bundle["normalizers"], bundle["ae"], bundle["dyn"]
    ref = packed["ref_edge_attr"].clone()
    ref[:, 3] = k[group_index]
    ref = (ref - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    h0 = ae.encode_reference_graph(packed["ref_pos"], ref, packed["edge_index"])
    context = h0.mean(dim=0)
    z, _ = ae.encode(node, packed["ref_pos"], edge, ref,
                     packed["edge_index"], packed["batch"])
    z = z[0]
    reference_xy = reference.x[:, :2].to(k.dtype)
    scale = (reference_xy.max(dim=0).values - reference_xy.min(dim=0).values).clamp_min(1e-6)
    half = reference.reference_box_half_extent[:2].double()
    center = reference.reference_box_center[:2].double()
    frame_ids = torch.arange(30, 500, dtype=torch.float64)
    centered_time = frame_ids - frame_ids.mean()
    denominator = (centered_time * centered_time).sum()
    ex, ey, positions = [], [], []
    initial_width = initial_height = None
    for frame in range(500):
        if frame:
            z = latent_step(dyn, z, bundle["latent_stats"], context=context, loss_mode="delta")
        if k.requires_grad:
            target = checkpoint(ae.decode, z.unsqueeze(0), h0, packed["batch"],
                                use_reentrant=False)
        else:
            target = ae.decode(z.unsqueeze(0), h0, packed["batch"])
        target = target * norm["target_std"] + norm["target_mean"]
        xy = (reference_xy + target[:, :2] * scale).double() * half + center
        if not torch.isfinite(xy).all() or not torch.isfinite(z).all():
            raise ValueError(f"Nonfinite autonomous position/latent at frame {frame}")
        if frame == 0:
            initial_width = xy[sides["right"], 0].mean() - xy[sides["left"], 0].mean()
            initial_height = xy[sides["top"], 1].mean() - xy[sides["bottom"], 1].mean()
            if initial_width <= 0 or initial_height <= 0:
                raise ValueError("Invalid autonomous frame-zero widths")
        if return_positions:
            positions.append(xy.detach().numpy())
        if frame >= 30:
            ex.append((xy[sides["right"], 0].mean() - xy[sides["left"], 0].mean()) / initial_width - 1)
            ey.append((xy[sides["top"], 1].mean() - xy[sides["bottom"], 1].mean()) / initial_height - 1)
    ex_t, ey_t = torch.stack(ex), torch.stack(ey)
    slope_x = torch.dot(centered_time, ex_t) / denominator
    slope_y = torch.dot(centered_time, ey_t) / denominator
    if not torch.isfinite(slope_x) or not torch.isfinite(slope_y) or abs(float(slope_x.detach())) < 1e-12:
        raise ValueError("Undefined autonomous boundary-strain p fit")
    p = -slope_y / slope_x
    if return_curve:
        result = (p, torch.stack((ex_t, ey_t), dim=1).detach().numpy(), {
            "slope_x": float(slope_x.detach()), "slope_y": float(slope_y.detach()),
            "decoded_frame0_width": float(initial_width.detach()),
            "decoded_frame0_height": float(initial_height.detach())})
        return (*result, np.stack(positions)) if return_positions else result
    return p


def canonical_positions(bundle: dict, reference) -> np.ndarray:
    """Established float32 route with only the observed frame-zero graph."""
    singleton = [reference]
    ae, dyn = bundle["ae"], bundle["dyn"]
    context = encode_reference_context(ae, singleton, pos_dim=2,
        normalizers=bundle["normalizers"], device="cpu", include_temperature=False,
        include_source_id=False, pool_mode="mean")
    z = encode_frame_latent(ae, singleton, 0, pos_dim=2,
        node_feature_mode=bundle["params"]["node_feature_mode"],
        normalizers=bundle["normalizers"], device="cpu")
    half = reference.reference_box_half_extent[:2].double().numpy()
    center = reference.reference_box_center[:2].double().numpy()
    positions = []
    for frame in range(500):
        if frame:
            z = latent_step(dyn, z, bundle["latent_stats"], context=context, loss_mode="delta")
        normalized = decode_latent_positions(ae, singleton, z, 0, pos_dim=2,
            ae_target_mode=bundle["params"]["ae_target_mode"],
            normalizers=bundle["normalizers"], device="cpu")
        positions.append(normalized.double().numpy() * half + center)
    return np.stack(positions)


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("selection.json", "frozen_designs.json", "source_manifest.json", "frozen_inputs"):
        if (OUT / name).exists():
            raise FileExistsError(f"Autonomous preparation already started: {name}")
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "declared_before_followup_preparation_or_physics" or \
       protocol["cohort_ids"] != [100, 119, 86] or protocol["arms"] != [
            "autonomous_initial_gradient", "autonomous_initial_abs_gradient"]:
        raise ValueError("Autonomous follow-up cohort or arms changed")
    recipe_path = MODEL / "propagator_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    if recipe["config"]["propagator_context_pool"] != "mean" or recipe["config"]["propagator_loss"] != "delta":
        raise ValueError("Frozen propagator context/loss changed")
    checkpoint = MODEL / "propagator.pt"
    if protocol["model"]["checkpoint"] != str(checkpoint.relative_to(ROOT)) or \
       protocol["model"]["recipe_path"] != str(recipe_path.relative_to(ROOT)):
        raise ValueError("Frozen model paths changed")
    if sha(checkpoint) != protocol["model"]["checkpoint_sha256"] or \
       sha(recipe_path) != protocol["model"]["recipe_sha256"] or \
       sha(MODEL / "ae.pt") != protocol["model"]["ae_checkpoint_sha256"]:
        raise ValueError("Frozen propagator or recipe changed")
    parent_path = PARENT / "frozen_designs.json"
    if sha(parent_path) != protocol["parent_frozen_designs_sha256"] or \
       sha(PARENT / "protocol.json") != protocol["parent_protocol_sha256"]:
        raise ValueError("Parent designs changed")
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    if sha(Path(__file__).parent / "prepare.py") != parent_manifest["prepare_sha256"]:
        raise ValueError("Imported parent preparation math changed")
    parent = json.loads(parent_path.read_text())
    parent_batch_path = PARENT / "run_batch.json"
    parent_batch = json.loads(parent_batch_path.read_text())
    parent_designs = {row["design_id"]: row for row in parent["designs"]}
    existing = {(int(row["trajectory_id"]), tuple(tuple(pair) for pair in row["pairs"])): row["design_id"]
                for row in parent["conditions"]}
    manifest = json.loads(MANIFEST.read_text())
    bundle32 = restore_autonomous(checkpoint, recipe)
    for model in (bundle32["ae"], bundle32["dyn"]):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    bundle = double_bundle({**bundle32, "ae": copy.deepcopy(bundle32["ae"]),
                            "dyn": copy.deepcopy(bundle32["dyn"]),
                            "latent_stats": copy.deepcopy(bundle32["latent_stats"]),
                            "normalizers": dict(bundle32["normalizers"])})
    designs, conditions, selections, edge_rows, fd_rows = [], [], [], [], []
    inputs = OUT / "frozen_inputs"
    inputs.mkdir(parents=True)
    for index in protocol["cohort_ids"]:
        print(f"autonomous preparation {index}: original, parity, gradient, FD, joint edits", flush=True)
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Original trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        reference = sim[0]
        pairs, group_index, graph_k = grouped_springs(sim)
        network, _, lines, coeff, bonds, physical_k, rest = network_inputs(index, pairs, graph_k.numpy())
        w = physical_k * rest
        weak = [i for i in range(len(pairs)) if w[i] <= .01]
        original = next(row for row in parent["originals"] if int(row["trajectory_id"]) == index)
        if len(weak) != original["weak_count"] or sha(network) != original["original_network_sha256"]:
            raise ValueError(f"Parent weak pool/original changed: {index}")
        pref, inversion_error = _pref(reference)
        sides = {name: torch.as_tensor(parent_batch["fixed_side_indices"][str(index)][name], dtype=torch.long)
                 for name in ("left", "right", "top", "bottom")}
        if any(indices.numel() == 0 or int(indices.max()) >= len(pref.x)
               for indices in sides.values()):
            raise ValueError(f"Invalid frozen parent side indices: {index}")
        packed = prepare_frame(bundle, reference, group_index)
        packed32 = prepare_frame(bundle32, reference, group_index)
        k0 = torch.as_tensor(physical_k, dtype=torch.float64)
        with torch.no_grad():
            base_p, curve, slopes, xy64 = rollout_p(bundle, reference, packed, group_index, k0,
                sides, return_curve=True, return_positions=True)
            _, _, _, xy32 = rollout_p(bundle32, reference, packed32, group_index, graph_k,
                sides, return_curve=True, return_positions=True)
            canonical_xy = canonical_positions(bundle32, reference)
        canonical_error = float(np.max(np.abs(xy32-canonical_xy)))
        precision_shift = float(np.max(np.abs(xy64-xy32)))
        if not np.isfinite(canonical_error) or canonical_error > 1e-5:
            raise ValueError(f"Canonical autonomous zero-edit parity failed: {index}/{canonical_error}")
        kgrad = k0.clone().requires_grad_(True)
        p = rollout_p(bundle, reference, packed, group_index, kgrad, sides)
        gw = (torch.autograd.grad(p, kgrad)[0] / torch.as_tensor(rest)).detach().numpy()
        if not np.isfinite(gw).all() or abs(float(p.detach()) - float(base_p)) > 1e-10:
            raise ValueError(f"Autonomous baseline/gradient invalid: {index}")
        scores = {"autonomous_initial_gradient": {i: float(gw[i] * (1-w[i])) for i in weak},
                  "autonomous_initial_abs_gradient": {i: float(abs(gw[i]) * (1-w[i])) for i in weak}}
        top = {arm: tuple(sorted(pairs[i] for i in sorted(weak,
                    key=lambda i: (-values[i], pairs[i]))[:4])) for arm, values in scores.items()}
        representative = []
        for arm in protocol["arms"]:
            for pair in top[arm]:
                if pair not in representative:
                    representative.append(pair)
                    break
        for pair in sorted((pairs[i] for i in weak), key=lambda pair: (-abs(gw[pairs.index(pair)]), pair)):
            if len(representative) == 3:
                break
            if pair not in representative:
                representative.append(pair)
        for pair in representative:
            i = pairs.index(pair)
            probe_values = []
            for sign in (-1, 1):
                probe = k0.clone()
                probe[i] += sign * 1e-3 / rest[i]
                with torch.no_grad():
                    probe_values.append(float(rollout_p(bundle, reference, packed, group_index,
                        probe, sides)))
            numeric = (probe_values[1]-probe_values[0]) / .002
            relative = abs(numeric-gw[i]) / max(abs(gw[i]), 1e-10)
            if not np.isfinite(relative) or relative > 1e-3:
                raise ValueError(f"Autonomous FD mismatch: {index}/{pair}: {relative}")
            fd_rows.append({"trajectory_id": index, "pair": list(pair), "epsilon_w": .001,
                "analytic_dp_dw": float(gw[i]), "numeric_dp_dw": numeric,
                "relative_error": relative})
        joint = {}
        for arm, group in top.items():
            edited_k = k0.clone()
            for pair in group:
                i = pairs.index(pair)
                edited_k[i] = 1/rest[i]
            with torch.no_grad():
                joint[arm] = float(rollout_p(bundle, reference, packed, group_index,
                    edited_k, sides)) - float(base_p)
            key = index, group
            if key in existing:
                design_id = existing[key]
                origin = "parent" if design_id in parent_designs else "followup"
            else:
                design_id, origin = f"autonomous_{index:05d}_{len(designs):03d}", "followup"
                edited, changes = replace_four(lines, coeff, bonds, group)
                directory = inputs / design_id
                directory.mkdir()
                network_path, script_path = directory / "network.lmp", directory / "in.compression"
                network_path.write_text("".join(edited))
                baseline = next(row for row in parent["conditions"] if int(row["trajectory_id"]) == index
                                and row["arm"] == "baseline")
                baseline_script = PARENT / parent_designs[baseline["design_id"]]["script_path"]
                shutil.copy2(baseline_script, script_path)
                designs.append({"design_id": design_id, "source": "stiffness_low", "trajectory_id": index,
                    "network_path": str(network_path.relative_to(OUT)), "network_sha256": sha(network_path),
                    "script_path": str(script_path.relative_to(OUT)), "script_sha256": sha(script_path),
                    "changes": changes})
                existing[key] = design_id
            conditions.append({"source": "stiffness_low", "trajectory_id": index,
                "arm": arm, "trial": -1, "pairs": [list(pair) for pair in group],
                "origin": origin, "design_id": design_id})
        edge_rows.extend({"source": "stiffness_low", "trajectory_id": index,
            "node_i": pairs[i][0], "node_j": pairs[i][1], "old_k": float(physical_k[i]),
            "rest_length": float(rest[i]), "old_w": float(w[i]), "restoration_delta_w": float(1-w[i]),
            "autonomous_dp_dw": float(gw[i]), "signed_score": scores["autonomous_initial_gradient"][i],
            "abs_score": scores["autonomous_initial_abs_gradient"][i]} for i in weak)
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "baseline_autonomous_p_30_499": float(base_p), "baseline_slopes": slopes,
            "physical_inversion_error": inversion_error,
            "canonical_float32_physical_position_max_abs": canonical_error,
            "float64_vs_float32_physical_position_max_abs": precision_shift,
            "top_pairs": {arm: [list(pair) for pair in group] for arm, group in top.items()},
            "joint_four_autonomous_p_delta": joint})
        np.save(inputs / f"baseline_curve_{index:05d}.npy", curve)
        print(f"autonomous preparation {index}: done; baseline p={float(base_p):.8g}; "
              f"parity={canonical_error:.3g}; FD max={max(row['relative_error'] for row in fd_rows if row['trajectory_id']==index):.3g}", flush=True)
    if len(conditions) != 6 or len(fd_rows) != 9:
        raise ValueError("Autonomous condition/FD matrix changed")
    pd.DataFrame(edge_rows).to_csv(OUT / "weak_edge_scores.csv", index=False)
    pd.DataFrame(fd_rows).to_csv(OUT / "finite_difference.csv", index=False)
    dump(OUT / "selection.json", {"protocol_sha256": sha(protocol_path), "networks": selections,
        "weak_edge_scores_sha256": sha(OUT / "weak_edge_scores.csv"),
        "finite_difference_sha256": sha(OUT / "finite_difference.csv")})
    snapshot = OUT / "code_snapshot"
    shutil.copytree(FROZEN_SRC, snapshot / "src")
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in (".py", ".pbs"):
            shutil.copy2(path, snapshot / path.name)
    files = [{"path": str(path.relative_to(snapshot)), "sha256": sha(path)}
             for path in sorted(snapshot.rglob("*")) if path.is_file()]
    dump(OUT / "source_manifest.json", {"snapshot_root": "code_snapshot", "files": files,
        "prepare_sha256": sha(Path(__file__)), "parent_source_manifest_sha256": sha(PARENT / "source_manifest.json"),
        "parent_frozen_designs_sha256": sha(parent_path), "protocol_sha256": sha(protocol_path),
        "parent_run_batch_sha256": sha(parent_batch_path),
        "propagator_sha256": sha(checkpoint), "propagator_recipe_sha256": sha(recipe_path),
        "data_manifest_sha256": sha(MANIFEST), "precision": "torch.float64",
        "elapsed_seconds": time.monotonic()-started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2})
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(protocol_path), "parent_frozen_designs_sha256": sha(parent_path),
        "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "new_physical_designs": len(designs),
        "reused_parent_conditions": sum(row["origin"] == "parent" for row in conditions),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
