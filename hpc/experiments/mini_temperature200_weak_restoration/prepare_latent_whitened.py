"""Freeze one AE20 training-covariance-whitened latent-restoration arm."""
from __future__ import annotations

import importlib.util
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
BROAD = PARENT / "latent_broad_followup"
OUT = PARENT / "latent_whitened_followup"
PARENT_SOURCE = PARENT / "code_snapshot"
BROAD_SOURCE = BROAD / "code_snapshot"
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
MODEL = ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/ae.pt"
MAIN_IDS = [80, 84, 90, 94, 95, 96, 97, 98, 99, 101, 104, 106, 107, 108, 109, 115]
TRAIN_IDS = list(range(20))
ARM = "ae20_whitened_finite_norm"
FLOOR_FACTOR = 1e-3

sys.path[:0] = [str(BROAD_SOURCE / "src"), str(Path(__file__).parent)]
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, load_trajectory, restore_ae
helper_spec = importlib.util.spec_from_file_location(
    "prepare_rc_physical", PARENT_SOURCE / "prepare_rc_physical.py")
helper = importlib.util.module_from_spec(helper_spec)
sys.modules["prepare_rc_physical"] = helper
helper_spec.loader.exec_module(helper)
from prepare import network_inputs, replace_four, sha


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def assert_protocol(protocol: dict) -> None:
    if protocol["status"] != "declared_before_preparation_and_physical_verification":
        raise ValueError("Whitened protocol must precede preparation and physics")
    if protocol["source"] != "stiffness_low" or protocol["cohort_ids"] != MAIN_IDS or \
       protocol["metric"]["training_ids"] != TRAIN_IDS or protocol["arms"] != [ARM]:
        raise ValueError("Whitened cohort, training originals or arm changed")
    if float(protocol["metric"]["eigenvalue_floor_fraction"]) != FLOOR_FACTOR:
        raise ValueError("Whitened covariance floor changed")
    if len(protocol["models"]) != 1 or protocol["models"][0]["name"] != "ae20" or \
       protocol["models"][0]["checkpoint"] != str(MODEL.relative_to(ROOT)) or \
       protocol["models"][0]["checkpoint_sha256"] != sha(MODEL):
        raise ValueError("Frozen AE20 changed")
    for key, path in (("broad_protocol_sha256", BROAD / "protocol.json"),
                      ("broad_frozen_designs_sha256", BROAD / "frozen_designs.json"),
                      ("broad_weak_edge_scores_sha256", BROAD / "weak_edge_scores.csv")):
        if protocol[key] != sha(path):
            raise ValueError(f"Declared broad input changed: {key}")


def snapshot() -> list[dict]:
    directory = OUT / "code_snapshot"
    shutil.copytree(BROAD_SOURCE / "src", directory / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("prepare.py", "prepare_rc_physical.py", "run_physical.py"):
        shutil.copy2(PARENT_SOURCE / name, directory / name)
    for name in ("prepare_latent_whitened.py", "run_latent_whitened.py",
                 "collect_latent_whitened.py", "latent_whitened.pbs",
                 "submit_latent_whitened.py"):
        path = Path(__file__).parent / name
        if not path.is_file():
            raise FileNotFoundError(f"Required follow-up source absent: {path}")
        shutil.copy2(path, directory / name)
    return [{"path": str(path.relative_to(directory)), "sha256": sha(path)}
            for path in sorted(directory.rglob("*")) if path.is_file()]


def covariance_metric(manifest: dict, bundle32: dict, bundle64: dict) -> tuple[np.ndarray, dict]:
    rows = []
    for index in TRAIN_IDS:
        record = manifest["datasets"]["stiffness_low"]["records"][index]
        trajectory = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Original train trajectory changed: {index}")
        sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
        pairs, group_index, graph_k = grouped_springs(sim)
        network, _, _, _, _, physical_k, _ = network_inputs(index, pairs, graph_k.numpy())
        canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
            node_feature_mode=bundle32["params"]["node_feature_mode"],
            normalizers=bundle32["normalizers"], device="cpu").detach().reshape(-1).numpy()
        encoded32 = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                                  physical_k=graph_k).detach().numpy()
        parity = float(np.max(np.abs(canonical-encoded32)))
        if parity > 1e-5:
            raise ValueError(f"Training initial encoder parity failed: {index}")
        with torch.no_grad():
            z = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                              physical_k=torch.as_tensor(physical_k, dtype=torch.float64)).detach().numpy()
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError(f"Frozen AE20 training latent invalid: {index}")
        rows.append({"source": "stiffness_low", "trajectory_id": index,
                     "frame": 0, "z0": z.tolist(), "trajectory_path": str(trajectory),
                     "trajectory_sha256": sha(trajectory), "network_path": str(network),
                     "network_sha256": sha(network), "canonical_fp32_parity_max_abs": parity,
                     "fp64_vs_fp32_max_abs": float(np.max(np.abs(z-encoded32)))})
        print(f"encoded original training ID {index}", flush=True)
    z = np.asarray([row["z0"] for row in rows], dtype=np.float64)
    center = np.mean(z, axis=0)
    centered = z-center
    covariance = centered.T @ centered / (len(TRAIN_IDS)-1)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    if eigenvalues.shape != (2,) or not np.isfinite(eigenvalues).all() or eigenvalues[-1] <= 0:
        raise ValueError("Training latent covariance invalid")
    floor = FLOOR_FACTOR*float(eigenvalues[-1])
    floored = np.maximum(eigenvalues, floor)
    metric = (vectors / floored.reshape(1,-1)) @ vectors.T
    if not np.isfinite(metric).all() or np.min(np.linalg.eigvalsh(metric)) <= 0:
        raise ValueError("Whitening metric invalid")
    return metric, {"source": "stiffness_low", "train_ids": TRAIN_IDS, "frame": 0,
        "embeddings": rows, "center": center.tolist(), "covariance_unbiased": covariance.tolist(),
        "covariance_denominator": len(TRAIN_IDS)-1,
        "eigenvalues_ascending": eigenvalues.tolist(), "eigenvectors_columns": vectors.tolist(),
        "floor_factor": FLOOR_FACTOR, "eigenvalue_floor": floor,
        "floored_eigenvalues_ascending": floored.tolist(), "metric": metric.tolist()}


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("metric.json", "training_embeddings.json", "selection.json", "frozen_designs.json",
                 "source_manifest.json", "frozen_inputs", "code_snapshot"):
        if (OUT / name).exists():
            raise FileExistsError(f"Whitened preparation already started: {name}")
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    assert_protocol(protocol)
    parent_manifest = json.loads((PARENT / "source_manifest.json").read_text())
    broad_manifest = json.loads((BROAD / "source_manifest.json").read_text())
    if sha(PARENT / "source_manifest.json") != protocol["parent_source_manifest_sha256"] or \
       sha(PARENT_SOURCE / "run_physical.py") != protocol["parent_runner_sha256"]:
        raise ValueError("Parent physical source differs from declaration")
    for name in ("prepare.py", "prepare_rc_physical.py", "run_physical.py"):
        expected = next(row["sha256"] for row in parent_manifest["files"] if row["path"] == name)
        if sha(PARENT_SOURCE / name) != expected:
            raise ValueError(f"Frozen parent source changed: {name}")
    if sha(Path(__file__).parent / "prepare.py") != parent_manifest["prepare_sha256"]:
        raise ValueError("Runtime-path-aware preparation differs from frozen parent")
    if sha(DATA_MANIFEST) != parent_manifest["data_manifest_sha256"] or \
       sha(BROAD / "source_manifest.json") != protocol["broad_source_manifest_sha256"]:
        raise ValueError("Frozen data or broad source manifest changed")
    if broad_manifest["model_sha256"]["ae20"] != sha(MODEL):
        raise ValueError("Broad AE20 identity changed")
    manifest = json.loads(DATA_MANIFEST.read_text())
    bundle32, bundle64 = restore_ae(MODEL), restore_ae(MODEL, dtype=torch.float64)
    metric, metric_record = covariance_metric(manifest, bundle32, bundle64)
    training_rows = metric_record.pop("embeddings")
    dump(OUT / "training_embeddings.json", {"source": "stiffness_low",
        "train_ids": TRAIN_IDS, "frame": 0, "embeddings": training_rows,
        "model_sha256": sha(MODEL), "data_manifest_sha256": sha(DATA_MANIFEST)})
    metric_record["training_embeddings_sha256"] = sha(OUT / "training_embeddings.json")
    dump(OUT / "metric.json", metric_record)
    broad_frozen = json.loads((BROAD / "frozen_designs.json").read_text())
    original_map = {int(row["trajectory_id"]): row for row in broad_frozen["originals"]}
    broad_designs = {row["design_id"]: row for row in broad_frozen["designs"]}
    reusable = {}
    for row in broad_frozen["conditions"]:
        if int(row["trajectory_id"]) not in MAIN_IDS or row["arm"] == "baseline":
            continue
        key = int(row["trajectory_id"]), tuple(tuple(pair) for pair in row["pairs"])
        reusable.setdefault(key, row["design_id"])
    scores = pd.read_csv(BROAD / "weak_edge_scores.csv")
    scores = scores.loc[scores.model.eq("ae20") & scores.source.eq("stiffness_low")]
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    designs, conditions, selections = [], [], []
    for index in MAIN_IDS:
        group_rows = scores.loc[scores.trajectory_id.eq(index)]
        original = original_map[index]
        if len(group_rows) != original["weak_count"] or len(group_rows) < 7:
            raise ValueError(f"Broad weak pool changed: {index}")
        if sha(Path(original["original_network_path"])) != original["original_network_sha256"] or \
           sha(Path(original["original_trajectory_path"])) != original["original_trajectory_sha256"]:
            raise ValueError(f"Broad original changed: {index}")
        edge_scores = []
        for row in group_rows.itertuples():
            pair = int(row.node_i), int(row.node_j)
            delta = np.asarray(json.loads(row.single_restoration_delta_z), dtype=np.float64)
            if delta.shape != (2,) or not np.isfinite(delta).all():
                raise ValueError(f"Broad single-restoration latent delta invalid: {index}/{pair}")
            score2 = float(delta @ metric @ delta)
            if score2 < 0 or not np.isfinite(score2):
                raise ValueError(f"Whitened score invalid: {index}/{pair}")
            edge_scores.append({"pair": list(pair), "old_k": float(row.old_k),
                "new_k": float(row.new_k), "old_w": float(row.old_w),
                "delta_z": delta.tolist(), "whitened_finite_score": float(np.sqrt(score2))})
        edge_scores.sort(key=lambda row: (-row["whitened_finite_score"], tuple(row["pair"])))
        group = tuple(sorted(tuple(row["pair"]) for row in edge_scores[:4]))
        key = index, group
        if key in reusable:
            origin, did = "broad", reusable[key]
            design = broad_designs[did]
            if tuple(sorted(tuple(change["pair"]) for change in design["changes"])) != group:
                raise ValueError(f"Broad reused design pair mismatch: {index}/{did}")
            for kind in ("network", "script"):
                if sha(BROAD / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                    raise ValueError(f"Broad reused design input changed: {index}/{did}")
        else:
            origin, did = "followup", f"whitened_{index:05d}"
            record = manifest["datasets"]["stiffness_low"]["records"][index]
            trajectory = Path(record["trajectory_path"])
            sim = load_trajectory(trajectory, source="stiffness_low", index=index, frames=1)
            pairs, _, graph_k = grouped_springs(sim)
            network, _, lines, coeff, bonds, _, _ = network_inputs(index, pairs, graph_k.numpy())
            if sha(network) != original["original_network_sha256"]:
                raise ValueError(f"Original network changed: {index}")
            baseline = next(row for row in broad_frozen["conditions"] if row["trajectory_id"] == index
                            and row["arm"] == "baseline")
            baseline_script = BROAD / broad_designs[baseline["design_id"]]["script_path"]
            if sha(baseline_script) != broad_designs[baseline["design_id"]]["script_sha256"]:
                raise ValueError(f"Broad baseline physical script changed: {index}")
            edited, changes = replace_four(lines, coeff, bonds, group)
            directory = inputs / did
            directory.mkdir()
            net_path, script_path = directory / "network.lmp", directory / "in.compression"
            net_path.write_text("".join(edited))
            shutil.copy2(baseline_script, script_path)
            designs.append({"design_id": did, "source": "stiffness_low", "trajectory_id": index,
                "network_path": str(net_path.relative_to(OUT)), "network_sha256": sha(net_path),
                "script_path": str(script_path.relative_to(OUT)), "script_sha256": sha(script_path),
                "changes": changes})
        conditions.append({"source": "stiffness_low", "trajectory_id": index,
            "arm": ARM, "trial": -1, "pairs": [list(pair) for pair in group],
            "origin": origin, "design_id": did})
        selections.append({"source": "stiffness_low", "trajectory_id": index,
            "weak_count": len(edge_scores), "ranked_edges": edge_scores,
            "top_pairs": [list(pair) for pair in group],
            "origin": origin, "design_id": did})
        print(f"ranked broad original {index}: {origin}/{did}", flush=True)
    if len(conditions) != 16:
        raise ValueError("Whitened condition matrix changed")
    dump(OUT / "selection.json", {"protocol_sha256": sha(protocol_path),
        "metric_sha256": sha(OUT / "metric.json"),
        "training_embeddings_sha256": sha(OUT / "training_embeddings.json"),
        "broad_weak_edge_scores_sha256": sha(BROAD / "weak_edge_scores.csv"),
        "networks": selections})
    files = snapshot()
    dump(OUT / "source_manifest.json", {"snapshot_root": "code_snapshot", "files": files,
        "prepare_sha256": sha(Path(__file__)), "protocol_sha256": sha(protocol_path),
        "model_sha256": {"ae20": sha(MODEL)},
        "data_manifest_sha256": sha(DATA_MANIFEST),
        "parent_source_manifest_sha256": sha(PARENT / "source_manifest.json"),
        "parent_runner_sha256": sha(PARENT_SOURCE / "run_physical.py"),
        "broad_source_manifest_sha256": sha(BROAD / "source_manifest.json"),
        "broad_frozen_designs_sha256": sha(BROAD / "frozen_designs.json"),
        "broad_protocol_sha256": sha(BROAD / "protocol.json"),
        "broad_weak_edge_scores_sha256": sha(BROAD / "weak_edge_scores.csv"),
        "metric_sha256": sha(OUT / "metric.json"),
        "training_embeddings_sha256": sha(OUT / "training_embeddings.json"),
        "lammps_wrapper_sha256": parent_manifest["lammps_wrapper_sha256"],
        "lammps_binary_sha256": parent_manifest["lammps_binary_sha256"],
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_seconds": time.monotonic()-started})
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps",
        "protocol_sha256": sha(protocol_path),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "metric_sha256": sha(OUT / "metric.json"),
        "training_embeddings_sha256": sha(OUT / "training_embeddings.json"),
        "selection_sha256": sha(OUT / "selection.json"),
        "broad_frozen_designs_sha256": sha(BROAD / "frozen_designs.json"),
        "designs": designs, "conditions": conditions})
    print(json.dumps({"conditions": len(conditions), "new_physical_designs": len(designs),
        "reused_broad_designs": len(conditions)-len(designs),
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}, indent=2))


if __name__ == "__main__":
    main()
