"""Freeze the ID80 AE20 signed local path stiffness experiment before physics."""
from __future__ import annotations

import importlib.util
import json
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_local_path"
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
PARENT_SNAPSHOT = PARENT / "code_snapshot"
MODEL = ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/ae.pt"
SOURCE = Path("/rg/mendels_prj/alexander.z/MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500")
TRAJECTORY = SOURCE / "trajectories/network_00080.pt"
NETWORK = SOURCE / "runs/network_00080/network.lmp"
SCRIPT = SOURCE / "runs/network_00080/in.compression"
REFERENCE = PARENT / "latent_broad_followup/runs/stiffness_low_00080_000/trajectory_0_499.npz"
SIDES = PARENT / "latent_broad_followup/run_batch.json"
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"

sys.path.insert(0, str(PARENT_SNAPSHOT / "src"))
from lss.dynamics.training import decode_latent_positions, encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, restore_ae
helper_spec = importlib.util.spec_from_file_location(
    "local_path_model", ROOT / "src/lss/engineering/local_path_model.py")
helper = importlib.util.module_from_spec(helper_spec)
sys.modules["local_path_model"] = helper
helper_spec.loader.exec_module(helper)
from local_path_model import geometry_simulation_from_physical, path_stiffness_derivative
from local_path_model import physical_inverse, teacher_forced_positions
parser_spec = importlib.util.spec_from_file_location(
    "frozen_parent_lammps_parser", PARENT_SNAPSHOT / "prepare_rc_physical.py")
parser = importlib.util.module_from_spec(parser_spec)
sys.modules["frozen_parent_lammps_parser"] = parser
parser_spec.loader.exec_module(parser)


def sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def assert_declared(protocol: dict) -> None:
    if protocol["status"] != "declared_before_design_preparation_or_new_physics" or \
       protocol["trajectory_id"] != 80 or protocol["source"] != "stiffness_low" or \
       protocol["stage_frame"] != 200 or protocol["tangent_frame"] != 210 or \
       protocol["end_frame"] != 250 or protocol["model_seed"] != 123:
        raise ValueError("Local path protocol identity changed")
    if protocol["physics"]["unique_conditions_total"] != 85 or \
       protocol["selection"]["edge_count"] != 4 or \
       protocol["selection"]["controls"]["groups"] != 20 or \
       protocol["selection"]["metric"] != "raw Euclidean frozen AE20 two-dimensional latent" or \
       protocol["random_seed"] != 20261084 or protocol["thermal_seed"] != 904378 or \
       protocol["physics"]["prefix_steps"] != 40000 or \
       protocol["physics"]["continuation_steps"] != 10000 or \
       protocol["physics"]["dump_precision"] != "%.17g":
        raise ValueError("Local path frozen matrix/objective changed")
    expected = {"model": MODEL, "trajectory": TRAJECTORY,
                "original_network": NETWORK, "original_script": SCRIPT,
                "physical_reference": REFERENCE, "fixed_sides": SIDES,
                "data_manifest": DATA_MANIFEST}
    for name, path in expected.items():
        declared = protocol["inputs"][name]
        if Path(declared["path"]).resolve() != path.resolve() or sha(path) != declared["sha256"]:
            raise ValueError(f"Declared local path input changed: {name}")
    for name in ("physical_reference_dump",):
        entry = protocol["inputs"][name]
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Declared local path input changed: {name}")


def physical_springs() -> tuple[list[str], dict, dict, list[tuple[int, int]], np.ndarray, np.ndarray]:
    lines = NETWORK.read_text().splitlines(keepends=True)
    coeff, bonds = parser.parse_lammps_data(lines)
    pairs = sorted(bonds)
    k = np.asarray([coeff[bonds[p]][1] for p in pairs], dtype=np.float64)
    rest = np.asarray([coeff[bonds[p]][2] for p in pairs], dtype=np.float64)
    if len(pairs) != 403 or np.any(k <= 0) or np.any(rest <= 0):
        raise ValueError("Original physical spring inventory changed")
    return lines, coeff, bonds, pairs, k, rest


def script_for(changes: list[dict]) -> str:
    original = SCRIPT.read_text()
    if original.count("run 299800\n") != 1 or \
       original.count("dump_modify trajectory first yes\n") != 1 or \
       "dump_modify trajectory format float" in original:
        raise ValueError("Original compression script changed")
    commands = "".join(f"bond_coeff {row['bond_type']} {row['new_k']:.17g} {row['rest_length']:.17g}\n"
                       for row in changes)
    replacement = ("run 40000 start 0 stop 50000\n"
                   "dump_modify trajectory delay 40001\n" + commands +
                   "run 10000 start 0 stop 50000\n")
    modified = original.replace("dump_modify trajectory first yes\n",
        "dump_modify trajectory first yes\n"
        "dump_modify trajectory format float %.17g\n").replace("run 299800\n", replacement)
    if modified.count("run 40000 start 0 stop 50000\n") != 1 or \
       modified.count("run 10000 start 0 stop 50000\n") != 1 or \
       modified.count("dump_modify trajectory delay 40001\n") != 1 or \
       modified.count("bond_coeff ") != len(changes):
        raise ValueError("Stage-boundary LAMMPS script edit failed")
    return modified


def finite_checks(bundle: dict, sim: list, tangent: dict, eligible: list[int],
                  target: list[int], epsilon: float) -> list[dict]:
    chosen = list(target)
    for fraction in (0, 1/3, 2/3, 1):
        near = round(fraction * (len(eligible)-1))
        for candidate in sorted(eligible, key=lambda i: (abs(eligible.index(i)-near), i)):
            if candidate not in chosen:
                chosen.append(candidate)
                break
    if len(chosen) != 8:
        raise ValueError("Expected top four plus four distinct eligible FD checks")
    base_k = tangent["physical_k"]
    u = tangent["unit_tangent"]
    rows = []
    for i in chosen:
        if float(base_k[i]) <= epsilon:
            raise ValueError("Central finite difference crosses K=0")
        probes = []
        for sign in (-1, 1):
            edited = base_k.clone()
            edited[i] += sign * epsilon
            probes.append(encode_with_k(bundle, sim, frame=200,
                group_index=tangent["group_index"], physical_k=edited).detach())
        numeric_vec = (probes[1]-probes[0])/(2*epsilon)
        analytic_vec = tangent["jacobian_dz_dk"][:, i]
        numeric_projection = float(u @ numeric_vec)
        analytic_projection = float(tangent["projection_gradient_dk"][i])
        vector_relative = float(torch.linalg.vector_norm(numeric_vec-analytic_vec) /
                                max(float(torch.linalg.vector_norm(analytic_vec)), 1e-10))
        projection_relative = abs(numeric_projection-analytic_projection)/max(abs(analytic_projection), 1e-10)
        if not np.isfinite(vector_relative) or vector_relative > 1e-4 or \
           not np.isfinite(projection_relative) or projection_relative > 1e-4:
            raise ValueError(f"Local path finite difference failed: {tangent['pairs'][i]}")
        rows.append({"pair": list(tangent["pairs"][i]), "epsilon_k": epsilon,
            "analytic_dz_dk": analytic_vec.tolist(), "numeric_dz_dk": numeric_vec.tolist(),
            "vector_relative_error": vector_relative,
            "analytic_projected_gradient": analytic_projection,
            "numeric_projected_gradient": numeric_projection,
            "projection_relative_error": projection_relative})
    return rows


def snapshot() -> list[dict]:
    directory = OUT / "code_snapshot"
    shutil.copytree(PARENT_SNAPSHOT / "src", directory / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "src/lss/engineering/local_path_model.py",
                 directory / "src/lss/engineering/local_path_model.py")
    shutil.copy2(ROOT / "src/lss/engineering/local_path_metrics.py",
                 directory / "src/lss/engineering/local_path_metrics.py")
    for name in ("run_physical.py", "prepare_rc_physical.py"):
        shutil.copy2(PARENT_SNAPSHOT / name, directory / name)
    source = Path(__file__).parent
    for name in ("prepare.py", "run.py", "collect.py", "submit.py", "local_path.pbs"):
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(f"Local path source missing before snapshot: {path}")
        shutil.copy2(path, directory / name)
    return [{"path": str(path.relative_to(directory)), "sha256": sha(path)}
            for path in sorted(directory.rglob("*")) if path.is_file()]


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("reference.npz", "selection.json", "frozen_designs.json", "source_manifest.json",
                 "counterfactual_stage.npz", "frozen_inputs", "code_snapshot"):
        if (OUT / name).exists():
            raise FileExistsError(f"Local path preparation already started: {name}")
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    assert_declared(protocol)
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    if sha(DATA_MANIFEST) != parent_manifest["data_manifest_sha256"]:
        raise ValueError("Original data manifest changed")
    for name in ("prepare_rc_physical.py", "run_physical.py"):
        expected = next(row["sha256"] for row in parent_manifest["files"] if row["path"] == name)
        if sha(PARENT_SNAPSHOT / name) != expected:
            raise ValueError(f"Immutable parent helper changed: {name}")
    lines, coeff, bonds, pairs, physical_k, rest = physical_springs()
    raw = list(torch.load(TRAJECTORY, map_location="cpu", weights_only=False))[:251]
    if len(raw) != 251:
        raise ValueError("Original cached source lacks frame250")
    with np.load(REFERENCE, allow_pickle=False) as saved:
        positions = saved["positions"][:251].copy()
        boxes = saved["boxes"][:251].copy()
        steps = saved["steps"][:251].copy()
    if positions.shape != (251, 140, 2) or boxes.shape != (251, 4) or \
       not np.array_equal(steps, np.arange(251)*200):
        raise ValueError("High-precision reference trajectory shape/cadence changed")
    side = json.loads(SIDES.read_text())["fixed_side_indices"]["80"]
    physical_k_by_pair = {pair: float(physical_k[i]) for i, pair in enumerate(pairs)}
    sim = geometry_simulation_from_physical(raw, positions[0], boxes[0], positions, boxes,
        physical_k_by_pair, source="stiffness_low", index=80)
    bundle32, bundle64 = restore_ae(MODEL), restore_ae(MODEL, dtype=torch.float64)
    group_pairs, group_index, graph_k = grouped_springs(sim)
    if group_pairs != pairs:
        raise ValueError("Original graph pair ordering changed")
    canonical_parity = {}
    for frame in (200, 210):
        canonical = encode_frame_latent(bundle32["ae"], sim, frame, pos_dim=2,
            node_feature_mode=bundle32["params"]["node_feature_mode"],
            normalizers=bundle32["normalizers"], device="cpu").detach()
        encoded = encode_with_k(bundle32, sim, frame=frame,
            group_index=group_index, physical_k=graph_k).detach()
        parity = float(torch.max(torch.abs(canonical-encoded)))
        if parity > 1e-5:
            raise ValueError(f"Canonical frame{frame} encoder parity failed")
        canonical_parity[str(frame)] = parity
    tangent = path_stiffness_derivative(bundle64, sim, physical_k_by_pair,
        stage_frame=200, tangent_frame=210)
    z0, z10, u = tangent["z_stage"], tangent["z_tangent"], tangent["unit_tangent"]
    median_k = float(np.median(physical_k[physical_k > 0]))
    threshold = .25 * median_k
    deltas = {row["name"]: median_k*float(row["median_k_fraction"])
              for row in protocol["selection"]["amplitudes"]}
    if set(deltas) != {"small", "large"} or not np.isclose(deltas["small"], .02*median_k) or \
       not np.isclose(deltas["large"], .10*median_k):
        raise ValueError("Declared physical K amplitude changed")
    eligible = [i for i, value in enumerate(physical_k) if value >= threshold]
    if len(eligible) != 299 or any(physical_k[i]-deltas["large"] <= 0 for i in eligible):
        raise ValueError("Eligible physical K pool changed or signed edit invalid")
    gradient = tangent["projection_gradient_dk"].numpy()
    top = sorted(eligible, key=lambda i: (-abs(float(gradient[i])), pairs[i]))[:4]
    if len(top) != 4 or any(gradient[i] == 0 for i in top):
        raise ValueError("Signed local tangent selection undefined")
    sign = {i: (1 if gradient[i] > 0 else -1) for i in top}
    epsilon = 1e-4*median_k
    checks = finite_checks(bundle64, sim, tangent, eligible, top, epsilon)
    qualified = np.asarray(eligible, dtype=int)
    kcuts = np.quantile(physical_k[qualified], [.25,.5,.75])
    lcuts = np.quantile(rest[qualified], [.25,.5,.75])
    bin_of = {i: (int(np.searchsorted(kcuts, physical_k[i], side="right")),
                  int(np.searchsorted(lcuts, rest[i], side="right"))) for i in eligible}
    bins: dict[tuple[int,int], list[int]] = {}
    for i in eligible:
        bins.setdefault(bin_of[i], []).append(i)
    slots = [{"pair": list(pairs[i]), "sign": sign[i],
              "k_quartile": bin_of[i][0], "rest_quartile": bin_of[i][1]} for i in top]
    rng = random.Random(protocol["random_seed"])
    random_groups, seen = [], set()
    while len(random_groups) < 20:
        used = set()
        drawn = []
        for i in top:
            candidates = [j for j in bins[bin_of[i]] if j not in used]
            if not candidates:
                raise ValueError("Matched random slot has no distinct spring")
            pick = rng.choice(candidates)
            used.add(pick)
            drawn.append(pick)
        identity = tuple(sorted(drawn))
        if identity in seen:
            continue
        seen.add(identity)
        random_groups.append(drawn)
    recon = teacher_forced_positions(bundle64, sim, physical_k_by_pair,
                                     list(range(200,251)))
    if np.max(np.abs(recon["z"][0]-z0.numpy())) > 1e-10:
        raise ValueError("Original stage latent differs from teacher-forced path")
    np.savez_compressed(OUT / "reference.npz", positions=positions, boxes=boxes, steps=steps,
        side_left=np.asarray(side["left"], dtype=np.int64),
        side_right=np.asarray(side["right"], dtype=np.int64),
        side_top=np.asarray(side["top"], dtype=np.int64),
        side_bottom=np.asarray(side["bottom"], dtype=np.int64),
        z_original=recon["z"],
        ae_reconstruction_positions=recon["reconstructed_physical_positions"])
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    design_rows, predictions = [], {}
    counterfactual_z, counterfactual_delta, counterfactual_projection, counterfactual_decode = [], [], [], []
    groups = [("baseline", "baseline", "baseline", -1, [])]
    for amplitude in ("small", "large"):
        for orientation in ("forward", "reverse"):
            groups.append(("target", amplitude, orientation, -1, top))
            groups.extend(("random", amplitude, orientation, trial, group)
                          for trial, group in enumerate(random_groups))
    if len(groups) != 85:
        raise ValueError("Local path condition matrix changed")
    for arm, amplitude, orientation, trial, slot_indices in groups:
        did = ("local_path_baseline" if arm == "baseline" else
               f"local_path_{amplitude}_{orientation}_{arm}_{trial:02d}")
        selected = []
        edited_k = tangent["physical_k"].clone()
        for slot, i in enumerate(slot_indices):
            direction = sign[top[slot]] if orientation == "forward" else -sign[top[slot]]
            delta = direction*deltas[amplitude]
            new_k = float(physical_k[i]+delta)
            if new_k <= 0 or abs(delta) > deltas["large"]+1e-15:
                raise ValueError(f"Invalid signed physical K edit: {did}/{pairs[i]}")
            selected.append({"pair": list(pairs[i]), "bond_type": bonds[pairs[i]],
                "old_k": float(physical_k[i]), "new_k": new_k,
                "rest_length": float(rest[i]), "delta_k": float(delta)})
            edited_k[i] = new_k
        with torch.no_grad():
            z_edited = encode_with_k(bundle64, sim, frame=200,
                group_index=tangent["group_index"], physical_k=edited_k).detach()
            decoded_norm = decode_latent_positions(bundle64["ae"], sim, z_edited, 200,
                pos_dim=2, ae_target_mode=bundle64["params"]["ae_target_mode"],
                normalizers=bundle64["normalizers"], device="cpu")
            decoded_physical = physical_inverse(decoded_norm, sim[0]).detach().numpy()
        shift = z_edited-z0
        projected = float(u @ shift)
        predictions[did] = {"z200_edited": z_edited.tolist(), "delta_z": shift.tolist(),
            "predicted_signed_latent_projection": projected}
        counterfactual_z.append(z_edited.numpy())
        counterfactual_delta.append(shift.numpy())
        counterfactual_projection.append(projected)
        counterfactual_decode.append(decoded_physical)
        directory = inputs / did
        directory.mkdir()
        network_path = directory / "network.lmp"
        script_path = directory / "in.compression"
        shutil.copy2(NETWORK, network_path)
        if sha(network_path) != protocol["inputs"]["original_network"]["sha256"]:
            raise ValueError(f"Edited prefix network differs from original: {did}")
        script_path.write_text(script_for(selected))
        design_rows.append({"design_id": did, "arm": arm, "amplitude": amplitude,
            "orientation": orientation, "trial": trial, "changes": selected,
            "predicted_signed_latent_projection": projected,
            "network_path": str(network_path.relative_to(OUT)),
            "network_sha256": sha(network_path),
            "script_path": str(script_path.relative_to(OUT)),
            "script_sha256": sha(script_path)})
    np.savez_compressed(OUT / "counterfactual_stage.npz",
        design_ids=np.asarray([row["design_id"] for row in design_rows]),
        z200_edited=np.asarray(counterfactual_z), delta_z=np.asarray(counterfactual_delta),
        predicted_signed_latent_projection=np.asarray(counterfactual_projection),
        decoded_stage_physical_positions=np.asarray(counterfactual_decode))
    spring_rows = [{"pair": list(pair), "bond_type": bonds[pair],
        "old_k": float(physical_k[i]), "rest_length": float(rest[i]),
        "eligible": i in eligible, "projection_gradient_dk": float(gradient[i]),
        "jacobian_dz_dk": tangent["jacobian_dz_dk"][:,i].tolist(),
        "k_quartile": bin_of[i][0] if i in bin_of else None,
        "rest_quartile": bin_of[i][1] if i in bin_of else None}
        for i,pair in enumerate(pairs)]
    dump(OUT / "selection.json", {"protocol_sha256": sha(protocol_path),
        "reference_sha256": sha(OUT / "reference.npz"),
        "counterfactual_stage_sha256": sha(OUT / "counterfactual_stage.npz"),
        "model_sha256": sha(MODEL), "original_network_sha256": sha(NETWORK),
        "canonical_fp32_parity_max_abs": canonical_parity,
        "z200_original": z0.tolist(), "z210_original": z10.tolist(),
        "unit_tangent": u.tolist(), "tangent_norm": float(torch.linalg.vector_norm(z10-z0)),
        "median_positive_k": median_k, "eligibility_threshold_k": threshold,
        "amplitude_delta_k": deltas, "eligible_count": len(eligible),
        "k_quartile_cuts": kcuts.tolist(), "rest_quartile_cuts": lcuts.tolist(),
        "target_slots": slots, "random_slot_pairs": [
            [list(pairs[i]) for i in group] for group in random_groups],
        "finite_difference_checks": checks,
        "original_springs": spring_rows,
        "model_predictions": predictions,
        "interpretation": "K-only counterfactual latent attribution and frozen-context stage decoder; not future-position prediction"})
    files = snapshot()
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    source_manifest = {"snapshot_root": "code_snapshot", "files": files,
        "protocol_sha256": sha(protocol_path),
        "prepare_sha256": sha(Path(__file__)),
        "selection_sha256": sha(OUT / "selection.json"),
        "reference_sha256": sha(OUT / "reference.npz"),
        "counterfactual_stage_sha256": sha(OUT / "counterfactual_stage.npz"),
        "correlation_declaration_sha256": sha(OUT / "correlation_declaration.json"),
        "parent_source_manifest_sha256": sha(PARENT / "source_manifest.json"),
        "data_manifest_sha256": sha(DATA_MANIFEST), "model_sha256": sha(MODEL),
        "lammps_wrapper_sha256": parent_manifest["lammps_wrapper_sha256"],
        "lammps_binary_sha256": parent_manifest["lammps_binary_sha256"],
        "input_sha256": {name: row["sha256"] for name,row in protocol["inputs"].items()},
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_seconds": time.monotonic()-started}
    dump(OUT / "source_manifest.json", source_manifest)
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(protocol_path),
        "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "reference_sha256": sha(OUT / "reference.npz"),
        "counterfactual_stage_sha256": sha(OUT / "counterfactual_stage.npz"),
        "correlation_declaration_sha256": sha(OUT / "correlation_declaration.json"),
        "designs": design_rows})
    print(json.dumps({"designs": len(design_rows), "eligible": len(eligible),
        "fd_checks": len(checks), "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
