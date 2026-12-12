"""Evaluate frozen predictors on the preselected fresh-structure cohort."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_fresh_structure30_v1"
TRANSFER = ROOT / "notebooks/results/paper_matched_gnn60_v1/transfer_evaluation_code_v1"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
HORIZONS = (100, 150, 200)
IDS = range(200, 230)
MODES = ("ae_reconstruction", "persistence", "constant_velocity",
         "attention_s123", "attention_s456", "latent_h1_s123", "latent_h1_s456",
         "latent_h8_s123", "latent_h8_s456", "gnn_s123", "gnn_s456")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_setup():
    protocol_path = HERE / "protocol.json"
    cohort_path = OUT / "cohort_manifest.json"
    protocol = json.loads(protocol_path.read_text())
    cohort = json.loads(cohort_path.read_text())
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for relative, digest in manifest["snapshot_files"].items():
        if sha(HERE / relative) != digest:
            raise ValueError(f"Evaluation snapshot changed: {relative}")
    transfer_manifest = TRANSFER / "manifest.json"
    if sha(transfer_manifest) != manifest["transfer_manifest_sha256"]:
        raise ValueError("Frozen transfer helper manifest changed")
    if sha(protocol_path) != manifest["protocol_sha256"] or sha(cohort_path) != manifest["cohort_manifest_sha256"]:
        raise ValueError("Fresh protocol or cohort manifest changed")
    freeze_path = OUT / "global_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze["cohort_manifest_sha256"] != sha(cohort_path) or \
            Path(freeze["evaluation_manifest_path"]) != manifest_path or \
            freeze["evaluation_manifest_sha256"] != sha(manifest_path):
        raise ValueError("Global pre-physics freeze does not bind this evaluator and cohort")
    for path, digest in freeze["frozen_files"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Frozen model or evaluator input changed: {path}")
    if cohort["status"] != "prepared_before_physics" or cohort["study"] != protocol["study"]:
        raise ValueError("Fresh cohort was not preselected before physics")
    if tuple(protocol["source_order"]) != SOURCES or tuple(cohort["source_order"]) != SOURCES or \
            tuple(protocol["thermal_seed_bases"]) != BASES or tuple(cohort["thermal_seed_bases"]) != BASES or \
            protocol["selection"]["new_ids_inclusive"] != [200, 229] or \
            protocol["evaluation"]["primary_horizon"] != 200 or \
            tuple(protocol["evaluation"]["secondary_horizons"]) != (100, 150):
        raise ValueError("Fresh evaluation cohort or estimator specification changed")
    for source in SOURCES:
        records = cohort["records"][source]
        if len(records) != 30 or [int(row["source_index"]) for row in records] != list(IDS):
            raise ValueError(f"Incomplete preselected cohort: {source}")
        if sorted(float(row["temperature_K"]) for row in records) != sorted(
                float(t) for t in protocol["temperature_grid_K"] for _ in range(5)):
            raise ValueError(f"Temperature grid changed: {source}")
        for row in records:
            path = Path(row["initial_graph"])
            if path != OUT / "inputs" / source / f"network_{int(row['source_index']):05d}" / "initial_graph.pt" or \
                    sha(path) != row["initial_graph_sha256"]:
                raise ValueError(f"Initial graph changed: {source}/{row['source_index']}")
    if (OUT / "evaluation").exists():
        raise FileExistsError("Fresh evaluation output already exists")
    return protocol, cohort, sha(protocol_path), sha(cohort_path), sha(freeze_path)


def load_simulation(frozen, row: dict, base: int, cohort_hash: str, freeze_hash: str):
    source, ident = row["source"], int(row["source_index"])
    folder = OUT / "physics" / source / f"seed_{base}" / f"network_{ident:05d}"
    failure = folder / "failure.json"
    receipt_path = folder / "receipt.json"
    if not receipt_path.exists():
        return None, ("physics_failed" if failure.exists() else "missing_physics_receipt"), ""
    receipt = json.loads(receipt_path.read_text())
    expected = {"status": "complete", "source": source, "source_index": ident,
                "source_category": row["source_category"], "archive_member": row["archive_member"],
                "topology_sha256": row["topology_sha256"],
                "temperature_K": row["temperature_K"], "seed_base": base,
                "thermal_seed": base + 1 + ident, "cohort_manifest_sha256": cohort_hash,
                "global_freeze_sha256": freeze_hash,
                "initial_graph_sha256": row["initial_graph_sha256"],
                "frames": 201, "md_steps_between_frames": 200}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Physics receipt identity changed: {source}/{ident}/{base}")
    path = folder / "trajectory.pt"
    if not path.exists():
        return None, "missing_replica_trajectory", sha(receipt_path)
    digest = receipt["output_sha256"]["trajectory.pt"]
    if sha(path) != digest:
        raise ValueError(f"Physics trajectory hash changed: {source}/{ident}/{base}")
    sim = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(sim, list) or len(sim) != 201 or any(int(frame.time) != 200 * t
                                                           for t, frame in enumerate(sim)):
        raise ValueError(f"Physics frame cadence changed: {source}/{ident}/{base}")
    for frame in sim:
        frame.source_sim_id = ident
    data = frozen.T.E.repository_data
    data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    data.tag_simulation_source(sim, source)
    return sim, "complete", digest


def prepare_record(frozen, sim):
    """The frozen common record recipe with its old 500-frame assertion replaced by 201."""
    ref = sim[0]
    positions = torch.stack([frame.x[:, :2].float() for frame in sim])
    if positions.shape[0] != 201 or not bool(torch.isfinite(positions).all()):
        raise ValueError("Expected 201 finite normalized frames")
    physical_ref, _ = frozen.T.E.M._pref(ref)
    half = ref.reference_box_half_extent.double()[:2]
    center = ref.reference_box_center.double()[:2]
    if half.shape != (2,) or not bool((half > 0).all()):
        raise ValueError("Nonpositive physical reference half extent")
    ref_phys = ref.reference_context_positions.float()[:, :2]
    if not torch.allclose(positions[0].double() * half + center, ref_phys.double(), atol=2e-5, rtol=0):
        raise ValueError("Physical frame0 inversion differs")
    pair = torch.sort(ref.edge_index.long(), dim=0).values
    key = pair[0] * len(ref.x) + pair[1]
    order = torch.argsort(key)
    sorted_key = key[order]
    keep = torch.ones_like(sorted_key, dtype=torch.bool)
    keep[1:] = sorted_key[1:] != sorted_key[:-1]
    index = pair[:, order][:, keep]
    stiffness_all = ref.edge_attr.float()[:, 3]
    stiffness = stiffness_all[order][keep]
    if index.shape[1] == 0 or not bool((stiffness > 0).all()):
        raise ValueError("Missing positive physical spring graph")
    if bool((~keep).any()):
        _, inverse = torch.unique(sorted_key, return_inverse=True)
        mins = torch.full((int(inverse.max()) + 1,), float("inf")).scatter_reduce_(
            0, inverse, stiffness_all[order], reduce="amin", include_self=True)
        maxs = torch.full((int(inverse.max()) + 1,), -float("inf")).scatter_reduce_(
            0, inverse, stiffness_all[order], reduce="amax", include_self=True)
        if not torch.allclose(mins, maxs, atol=1e-6, rtol=1e-6):
            raise ValueError("Duplicate physical spring stiffness differs")
    box0 = ref.box_tensor.float()[:2]
    if box0.shape != (2,) or not bool((box0 > 0).all()):
        raise ValueError("Nonpositive normalized reference box")
    return {"source": str(ref.source_name), "trajectory_id": int(ref.source_sim_id),
            "positions": positions, "reference": ref, "physical_reference": physical_ref,
            "ref_physical": ref_phys, "half": half, "center": center,
            "edge_index": index, "stiffness": stiffness, "box0": box0}


def physical(record, normalized):
    array = normalized.detach().cpu().numpy() if isinstance(normalized, torch.Tensor) else normalized
    return np.asarray(array, dtype=np.float64) * record["half"].numpy() + record["center"].numpy()


@torch.no_grad()
def predictions(frozen, F, sim, ae, norm, stats, props, latents, gnns):
    record = prepare_record(frozen, sim)
    truth = physical(record, record["positions"])
    truth[0] = record["physical_reference"].x[:, :2].double().numpy()
    latent = {"source": record["source"], "trajectory_id": record["trajectory_id"],
              "record": record}
    record["h0"] = frozen.T.E.L.static_reference(ae, norm, sim)
    latent["context"] = record["h0"].mean(0)
    latent["z"] = frozen.T.E.L.encode_times(ae, norm, sim, list(range(201)))
    reconstructed = frozen.T.E.L.decode_many(ae, norm, record, latent["z"])
    paths = {"ae_reconstruction": physical(record, reconstructed),
             "persistence": F.control_path(truth, "persistence"),
             "constant_velocity": F.control_path(truth, "constant_velocity")}
    for seed, model in props.items():
        paths[f"attention_s{seed}"] = frozen.T.R.rollout_paths(model, [latent], stats, ae, norm)[0][2]
    for mode, model in latents.items():
        paths[mode] = frozen.T.R.rollout_paths(model, [latent], stats, ae, norm)[0][2]
    for mode, entry in gnns.items():
        pred = entry["module"].rollout(entry["model"], record, entry["stats"], horizon=200)
        paths[mode] = physical(record, pred)
        paths[mode][:3] = truth[:3]
    return record, truth, paths


def score_replicas(frozen, curves, failures, source, ident, mode, temperature):
    complete_by_role = {role: len(curves) == 3 and all(
        base in curves and curves[base][f"complete_{role}"] and
        np.isfinite(curves[base][role]).all() for base in BASES)
        for role in ("truth", "prediction")}
    complete = all(complete_by_role.values())
    scores = {}
    means = {}
    for role in ("truth", "prediction"):
        batch = np.stack([curves[base][role] for base in BASES]) if complete_by_role[role] else np.full((3, 201, 2), np.nan)
        means[role], scores[role] = frozen.score_strain_ensemble(batch, HORIZONS)
    rows = []
    for horizon in HORIZONS:
        target, pred = scores["truth"][horizon], scores["prediction"][horizon]
        rows.append({"source": source, "trajectory_id": ident, "temperature_K": temperature,
                     "mode": mode, "horizon": horizon, "replica_count": len(curves),
                     "all_three_truth_complete": complete_by_role["truth"],
                     "all_three_prediction_complete": complete_by_role["prediction"],
                     "all_three_complete": complete,
                     "failure_by_seed_base": json.dumps({key: value for key, value in failures.items()
                        if "/" not in key or key.endswith("/" + mode)}, sort_keys=True),
                     "true_p_ratio": target["p_ratio"], "pred_p_ratio": pred["p_ratio"],
                     "true_valid": target["valid"], "pred_valid": pred["valid"],
                     "true_reason": target["reason"], "pred_reason": pred["reason"]})
    return rows, means


def summarize(rows, metrics):
    source_rows, pair_rows, seed_rows = [], [], []
    for source in SOURCES:
        for horizon in HORIZONS:
            by_mode = {}
            for mode in MODES:
                data = rows[rows.source.eq(source) & rows.horizon.eq(horizon) & rows["mode"].eq(mode)].sort_values("trajectory_id")
                if tuple(data.trajectory_id) != tuple(IDS):
                    raise ValueError(f"Incomplete scoring cohort: {source}/{horizon}/{mode}")
                by_mode[mode] = data
                score = metrics(data.true_p_ratio, data.pred_p_ratio)
                source_rows.append({"source": source, "horizon": horizon, "mode": mode,
                                    "r2": score["p_ratio_r2"], "mae": score["mae"],
                                    "valid": score["valid"], "total": score["total"],
                                    "true_valid": score["true_valid"],
                                    "all_three_complete": int(data.all_three_complete.sum())})
            for family, prefix in (("h1_latent", "latent_h1"), ("h8_latent_primary", "latent_h8"),
                                   ("h16_latent_historical", "attention"), ("h1_direct_gnn", "gnn")):
                pair = [next(r for r in source_rows if r["source"] == source and r["horizon"] == horizon
                             and r["mode"] == f"{prefix}_s{seed}") for seed in (123, 456)]
                values = [p["r2"] for p in pair]
                seed_rows.append({"source": source, "horizon": horizon, "family": family,
                                  "seed_mean_r2": float(np.mean(values)) if np.isfinite(values).all() else float("nan"),
                                  "seed_sample_sd_r2": float(np.std(values, ddof=1)) if np.isfinite(values).all() else float("nan"),
                                  "valid_by_seed": f"{pair[0]['valid']},{pair[1]['valid']}", "total_by_seed": "30,30"})
            for comparison, left, right in (("h8_minus_h1_latent", "latent_h8", "latent_h1"),
                                             ("h8_minus_h16_latent", "latent_h8", "attention"),
                                             ("h8_minus_h1_gnn", "latent_h8", "gnn"),
                                             ("h1_latent_minus_h1_gnn", "latent_h1", "gnn")):
                for seed in (123, 456):
                    a, b = by_mode[f"{left}_s{seed}"], by_mode[f"{right}_s{seed}"]
                    y = a.true_p_ratio.to_numpy(float)
                    if not np.allclose(y, b.true_p_ratio.to_numpy(float), rtol=0, atol=1e-10, equal_nan=True):
                        raise ValueError("Ground truth differs across modes")
                    x, z = a.pred_p_ratio.to_numpy(float), b.pred_p_ratio.to_numpy(float)
                    mask = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
                    ma, mb = metrics(y[mask], x[mask]), metrics(y[mask], z[mask])
                    pair_rows.append({"source": source, "horizon": horizon, "comparison": comparison,
                                      "model_seed": seed, "common_valid": int(mask.sum()), "total": 30,
                                      "left_common_r2": ma["p_ratio_r2"], "right_common_r2": mb["p_ratio_r2"],
                                      "mean_paired_abs_error_difference_left_minus_right":
                                      float(np.mean(np.abs(x[mask]-y[mask])-np.abs(z[mask]-y[mask])))
                                      if mask.any() else float("nan")})
    return pd.DataFrame(source_rows), pd.DataFrame(pair_rows), pd.DataFrame(seed_rows)


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    protocol, cohort, protocol_hash, cohort_hash, freeze_hash = validate_setup()
    F = imported("fresh_frozen_transfer", TRANSFER / "evaluate_transfer.py")
    frozen, _, _, _, _ = F.frozen_dependencies()
    ae, norm, stats, latents, latent_receipts = F.load_latents(frozen)
    _, _, _, props, _ = frozen.T.models()
    gnns = F.load_gnns()
    rows, replica_rows, status_rows = [], [], []
    mean_curves, replica_curves, trajectory_hashes, receipt_hashes = {}, {}, {}, {}
    inference_seconds = 0.0
    for source in SOURCES:
        for row in cohort["records"][source]:
            ident = int(row["source_index"])
            per_mode = {mode: {} for mode in MODES}
            failures = {}
            for base in BASES:
                sim, status, digest = load_simulation(frozen, row, base, cohort_hash, freeze_hash)
                failure_path = OUT / "physics" / source / f"seed_{base}" / f"network_{ident:05d}" / "failure.json"
                failure = json.loads(failure_path.read_text()) if failure_path.exists() else {}
                status_rows.append({"source": source, "trajectory_id": ident, "seed_base": base,
                                    "status": status, "trajectory_sha256": digest if status == "complete" else "",
                                    "failure_stage": failure.get("stage", ""),
                                    "failure_error": failure.get("error", ""),
                                    "failure_sha256": sha(failure_path) if failure else ""})
                if status != "complete":
                    failures[str(base)] = status
                    continue
                trajectory_hashes[f"{source}/{ident}/{base}"] = digest
                receipt_hashes[f"{source}/{ident}/{base}"] = sha(OUT / "physics" / source /
                    f"seed_{base}" / f"network_{ident:05d}" / "receipt.json")
                tick = time.monotonic()
                record, truth, paths = predictions(frozen, F, sim, ae, norm, stats, props, latents, gnns)
                elapsed = time.monotonic() - tick
                inference_seconds += elapsed
                for mode, prediction in paths.items():
                    if prediction.shape != truth.shape:
                        raise ValueError(f"Physical prediction shape changed: {source}/{ident}/{base}/{mode}")
                    truth_curve = frozen.physical_strain_curve(record["physical_reference"], truth)
                    pred_curve = frozen.physical_strain_curve(record["physical_reference"], prediction)
                    replica_curves[f"{source}_{ident}_{mode}_{base}_truth"] = truth_curve
                    replica_curves[f"{source}_{ident}_{mode}_{base}_prediction"] = pred_curve
                    complete_truth = bool(np.isfinite(truth).all() and np.isfinite(truth_curve).all())
                    complete_prediction = bool(np.isfinite(prediction).all() and np.isfinite(pred_curve).all())
                    per_mode[mode][base] = {"truth": truth_curve, "prediction": pred_curve,
                                            "complete_truth": complete_truth,
                                            "complete_prediction": complete_prediction}
                    if not complete_truth or not complete_prediction:
                        failures[f"{base}/{mode}"] = "nonfinite_physical_path_or_strain"
                    for horizon in HORIZONS:
                        finite = np.isfinite(truth[:horizon+1]).all(axis=2) & np.isfinite(prediction[:horizon+1]).all(axis=2)
                        squared = float(np.square(prediction[:horizon+1]-truth[:horizon+1])[finite].sum())
                        replica_rows.append({"source": source, "trajectory_id": ident, "mode": mode,
                                             "seed_base": base, "horizon": horizon,
                                             "physical_coordinate_squared_error_sum": squared,
                                             "finite_node_frames": int(finite.sum()),
                                             "total_node_frames": int(finite.size)})
                del sim
            for mode in MODES:
                scored, means = score_replicas(frozen, per_mode[mode], failures, source, ident,
                                               mode, row["temperature_K"])
                rows.extend(scored)
                for role, curve in means.items():
                    mean_curves[f"{source}_{ident}_{mode}_{role}"] = curve
            print(f"Completed {source}/{ident}: {sum(s['status'] == 'complete' for s in status_rows[-3:])}/3 physics replicas", flush=True)
    per_network = pd.DataFrame(rows)
    summary, paired, seed = summarize(per_network, frozen.T.base_response_metrics.scalar_prediction_metrics)
    replica = pd.DataFrame(replica_rows, columns=("source", "trajectory_id", "mode", "seed_base",
        "horizon", "physical_coordinate_squared_error_sum", "finite_node_frames", "total_node_frames"))
    coordinate = []
    for (source, horizon, mode), group in (
            replica.groupby(["source", "horizon", "mode"]) if not replica.empty else []):
        finite = int(group.finite_node_frames.sum())
        coordinate.append({"source": source, "horizon": horizon, "mode": mode,
                           "physical_coordinate_mse": float(group.physical_coordinate_squared_error_sum.sum() / (2*finite)) if finite else float("nan"),
                           "coordinate_finite_node_frames": finite,
                           "coordinate_total_node_frames": int(group.total_node_frames.sum()),
                           "coordinate_total_replicas": 90})
    if coordinate:
        summary = summary.merge(pd.DataFrame(coordinate), on=["source", "horizon", "mode"], how="left", validate="one_to_one")
    else:
        for name in ("physical_coordinate_mse", "coordinate_finite_node_frames",
                     "coordinate_total_node_frames", "coordinate_total_replicas"):
            summary[name] = (float("nan") if name == "physical_coordinate_mse" else
                             90 if name == "coordinate_total_replicas" else 0)
    target = OUT / "evaluation"
    target.mkdir(parents=True, exist_ok=False)
    outputs = {"per_network": target / "per_network.csv", "per_replica": target / "per_replica.csv",
               "replica_status": target / "replica_status.csv", "source_horizon_summary": target / "source_horizon_summary.csv",
               "paired_comparison": target / "paired_comparison.csv", "model_seed_summary": target / "model_seed_summary.csv",
               "per_replica_strain_curves": target / "per_replica_strain_curves.npz",
               "mean_strain_curves": target / "mean_strain_curves.npz"}
    per_network.to_csv(outputs["per_network"], index=False)
    replica.to_csv(outputs["per_replica"], index=False)
    pd.DataFrame(status_rows).to_csv(outputs["replica_status"], index=False)
    summary.to_csv(outputs["source_horizon_summary"], index=False)
    paired.to_csv(outputs["paired_comparison"], index=False)
    seed.to_csv(outputs["model_seed_summary"], index=False)
    np.savez_compressed(outputs["per_replica_strain_curves"], **replica_curves)
    np.savez_compressed(outputs["mean_strain_curves"], **mean_curves)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "protocol_sha256": protocol_hash, "cohort_manifest_sha256": cohort_hash,
               "global_freeze_sha256": freeze_hash,
               "evaluator_sha256": sha(HERE / "evaluate.py"),
               "transfer_helper_manifest_sha256": sha(TRANSFER / "manifest.json"),
               "latent_selected": latent_receipts,
               "gnn_selected": {mode: data["receipt"] for mode, data in gnns.items()},
               "historical_h16_checkpoint_sha256": {str(seed): frozen.T.P["frozen_inputs"][f"attention_{seed}"]["sha256"] for seed in (123,456)},
               "trajectory_sha256": trajectory_hashes, "physics_receipt_sha256": receipt_hashes,
               "failed_triplets": [row for row in status_rows if row["status"] != "complete"],
               "output_sha256": {name: sha(path) for name, path in outputs.items()},
               "inference_wall_seconds_all_modes": inference_seconds,
               "training_or_checkpoint_selection": False,
               "fresh_structure_held_out_evaluation": True,
               "final_test_used": True,
               "wall_seconds": time.monotonic()-start,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (target / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
