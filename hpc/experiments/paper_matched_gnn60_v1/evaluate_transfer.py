"""Frozen max-2K thermal3 comparison; no training or checkpoint selection."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
import types
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
HERE = Path(__file__).resolve().parent
THERMAL_CODE = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/evaluation_code_v1"
THERMAL_ANALYSIS = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/analysis"
RESULTS = ROOT / "notebooks/results/paper_matched_gnn60_v1"
H1_CODE = RESULTS / "code_v1"
GNN_FROZEN_HELPER = H1_CODE / "dependencies/src/lss/dynamics/paper_matched_gnn.py"
sys.path.insert(0, str(ROOT / "src"))
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

TRAINING_PROTOCOL = ROOT / "notebooks/results/paper_matched_gnn60_v1/code_v1/protocol.json"
P = json.loads(TRAINING_PROTOCOL.read_text())
Q = json.loads((HERE / "transfer_protocol.json").read_text())
SOURCES = tuple(P["sources"])
BASES = tuple(P["transfer_evaluation"]["thermal_seed_bases"])
HORIZONS = tuple(P["transfer_evaluation"]["horizons"])
IDS = range(*[P["transfer_evaluation"]["ids_inclusive_per_source"][0],
              P["transfer_evaluation"]["ids_inclusive_per_source"][1] + 1])
OLD_MODES = ("ae_reconstruction", "attention_s123", "attention_s456")
CONTROL_MODES = ("persistence", "constant_velocity")
GNN_MODES = ("gnn_s123", "gnn_s456")
LATENT_MODES = ("latent_h1_s123", "latent_h1_s456", "latent_h8_s123", "latent_h8_s456")
NEW_MODES = CONTROL_MODES + LATENT_MODES + GNN_MODES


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


def frozen_dependencies():
    receipt_path = THERMAL_ANALYSIS / "completed.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "completed" or receipt["final_test_used"]:
        raise ValueError("Thermal3 evaluation receipt is not eligible")
    for filename, digest in receipt["evaluation_code_sha256"].items():
        if sha(THERMAL_CODE / filename) != digest:
            raise ValueError(f"Frozen thermal3 code changed: {filename}")
    for filename, digest in receipt["output_sha256"].items():
        suffix = {"mean_strain_curves": ".npz", "per_replica_strain_curves": ".npz"}.get(filename, ".csv")
        if sha(THERMAL_ANALYSIS / (filename + suffix)) != digest:
            raise ValueError(f"Frozen thermal3 output changed: {filename}")
    frozen = imported("paper_matched_frozen_thermal3", THERMAL_CODE / "evaluate_ensemble.py")
    frozen.verify_code_manifest()
    original = frozen.validate_original_manifests()
    inputs_path = THERMAL_ANALYSIS.parent / "inputs_manifest.json"
    if sha(inputs_path) != receipt["physics_inputs_manifest_sha256"]:
        raise ValueError("Original thermal3 physics input manifest changed")
    inputs = json.loads(inputs_path.read_text())
    return frozen, receipt, original, inputs, sha(inputs_path)


def load_latents(frozen):
    ae, norm, stats, _, _ = frozen.T.models()
    models, receipts = {}, {}
    for horizon, study in ((1, "paper_matched_gnn60_v1"), (8, "paper_latent_h8_v1")):
        code = ROOT / "notebooks/results" / study / "code_v1"
        manifest_path = code / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for relative, digest in manifest["snapshot_files"].items():
            if sha(code / relative) != digest:
                raise ValueError(f"Frozen H{horizon} code changed: {relative}")
        for seed in (123, 456):
            folder = ROOT / "notebooks/results" / study / f"latent_s{seed}"
            receipt_path = folder / "selected_frozen.json"
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] != "frozen_before_transfer" or receipt["transfer_used_for_selection"] or int(receipt["seed"]) != seed:
                raise ValueError(f"H{horizon} seed{seed} not frozen before transfer")
            checks = {"code_manifest_sha256": manifest_path,
                      "protocol_sha256": code / "protocol.json",
                      "validation_history_sha256": folder / "validation_history.json",
                      "fit_completed_sha256": folder / "fit_completed.json",
                      "selected_checkpoint_sha256": folder / "best_response.pt"}
            for field, path in checks.items():
                if sha(path) != receipt[field]:
                    raise ValueError(f"H{horizon} seed{seed} changed: {field}")
            state = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
            if int(state["epoch"]) != int(receipt["selected_epoch"]):
                raise ValueError(f"H{horizon} seed{seed} selected epoch changed")
            for key, value in stats.items():
                candidate = state["stats"][key]
                equal = torch.equal(value, candidate) if isinstance(value, torch.Tensor) else value == candidate
                if not equal:
                    raise ValueError(f"H{horizon} seed{seed} latent statistics changed: {key}")
            model = frozen.T.R.RollingHistoryGraphPropagator(attention=True)
            model.load_state_dict(state["model_state_dict"], strict=True)
            model.eval().requires_grad_(False)
            mode = f"latent_h{horizon}_s{seed}"
            models[mode] = model
            receipts[mode] = {"selected_receipt_sha256": sha(receipt_path),
                              "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"],
                              "selected_epoch": int(receipt["selected_epoch"]),
                              "validation_h200_mean_r2": float(receipt["selection_validation_h200_mean_r2"]),
                              "fit_code_manifest_sha256": receipt["code_manifest_sha256"]}
    return ae, norm, stats, models, receipts


def load_frozen_rows():
    rows = pd.read_csv(THERMAL_ANALYSIS / "per_network_ensemble.csv")
    expected = {(source, ident, mode, horizon) for source in SOURCES for ident in IDS
                for mode in OLD_MODES for horizon in HORIZONS}
    actual = set(zip(rows.source, rows.trajectory_id, rows["mode"], rows.horizon))
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Archived thermal3 score cohort changed")
    return rows


def exact_or_both_nan(current: float, archived: float, context: str) -> float:
    if np.isnan(current) and np.isnan(archived):
        return 0.0
    if not np.isfinite(current) or not np.isfinite(archived):
        raise ValueError(f"Frozen ground truth validity mismatch: {context}")
    difference = abs(current - archived)
    if difference > 1e-10:
        raise ValueError(f"Frozen ground truth mismatch: {context}: {difference}")
    return difference


def control_path(truth: np.ndarray, mode: str) -> np.ndarray:
    if truth.ndim != 3 or truth.shape[0] != 201 or truth.shape[2] != 2:
        raise ValueError("Expected a 201-frame physical position path")
    if mode == "persistence":
        future = np.repeat(truth[2:3], 198, axis=0)
    elif mode == "constant_velocity":
        velocity = truth[2] - truth[1]
        future = truth[2] + np.arange(1, 199)[:, None, None] * velocity
    else:
        raise ValueError(mode)
    return np.concatenate((truth[:3], future), axis=0)


def fit_replicas(frozen, replicas: dict, failures: dict, source: str, ident: int, mode: str):
    role_complete = {role: len(replicas) == 3 and all(
        base in replicas and replicas[base][f"complete_{role}"]
        and np.isfinite(replicas[base][role]).all() for base in BASES)
        for role in ("truth", "prediction")}
    mean = {}
    scores = {}
    for role in ("truth", "prediction"):
        curves = np.stack([replicas[b][role] for b in BASES]) if role_complete[role] else np.full((3, 201, 2), np.nan)
        mean[role], scores[role] = frozen.score_strain_ensemble(curves, HORIZONS)
    rows = []
    for h in HORIZONS:
        target, estimate = scores["truth"][h], scores["prediction"][h]
        rows.append({"source": source, "trajectory_id": ident, "mode": mode, "horizon": h,
                     "replica_count": len(replicas),
                     "all_three_truth_complete": role_complete["truth"],
                     "all_three_prediction_complete": role_complete["prediction"],
                     "all_three_complete": role_complete["truth"] and role_complete["prediction"],
                     "failure_by_seed_base": json.dumps(failures, sort_keys=True),
                     "true_p_ratio": target["p_ratio"], "pred_p_ratio": estimate["p_ratio"],
                     "true_valid": target["valid"], "pred_valid": estimate["valid"],
                     "true_reason": target["reason"], "pred_reason": estimate["reason"]})
    return rows, mean


def summarize(rows: pd.DataFrame, modes: tuple[str, ...], metrics):
    source_rows, pair_rows, seed_rows = [], [], []
    for source in SOURCES:
        for h in HORIZONS:
            subset = rows[rows.source.eq(source) & rows.horizon.eq(h)]
            by_mode = {}
            for mode in modes:
                data = subset[subset["mode"].eq(mode)].sort_values("trajectory_id")
                if tuple(data.trajectory_id) != tuple(IDS):
                    raise ValueError(f"Incomplete source/horizon/mode cohort: {source}/{h}/{mode}")
                by_mode[mode] = data
                m = metrics(data.true_p_ratio, data.pred_p_ratio)
                source_rows.append({"source": source, "horizon": h, "mode": mode,
                                    "r2": m["p_ratio_r2"], "mae": m["mae"],
                                    "valid": m["valid"], "total": m["total"],
                                    "true_valid": m["true_valid"],
                                    "all_three_complete": int(data.all_three_complete.sum())})
            for family, prefix in (("latent_h1", "latent_h1"), ("latent_h8", "latent_h8"),
                                   ("latent_h16_historical", "attention"), ("gnn_h1", "gnn")):
                scores = [next(row["r2"] for row in source_rows if row["source"] == source
                          and row["horizon"] == h and row["mode"] == f"{prefix}_s{seed}") for seed in (123, 456)]
                seed_rows.append({"source": source, "horizon": h, "family": family,
                                  "model_seeds": "123,456", "finite_r2_seed_count": int(np.isfinite(scores).sum()),
                                  "r2_seed_mean": float(np.mean(scores)) if np.isfinite(scores).all() else float("nan"),
                                  "r2_seed_sample_sd": float(np.std(scores, ddof=1)) if np.isfinite(scores).all() else float("nan"),
                                  "valid_by_seed": ",".join(str(next(row["valid"] for row in source_rows
                                      if row["source"] == source and row["horizon"] == h
                                      and row["mode"] == f"{prefix}_s{seed}")) for seed in (123, 456)),
                                  "total_by_seed": "40,40"})
            for comparison, left_prefix, right_prefix in (
                    ("gnn_h1_minus_latent_h1", "gnn", "latent_h1"),
                    ("latent_h8_minus_latent_h1", "latent_h8", "latent_h1"),
                    ("latent_h8_minus_latent_h16_historical", "latent_h8", "attention")):
                for seed in (123, 456):
                    left, right = by_mode[f"{left_prefix}_s{seed}"], by_mode[f"{right_prefix}_s{seed}"]
                    y = left.true_p_ratio.to_numpy(float)
                    y_old = right.true_p_ratio.to_numpy(float)
                    if not np.allclose(y, y_old, rtol=0, atol=1e-10, equal_nan=True):
                        raise ValueError("New and archived ground truth differ")
                    left_pred, right_pred = left.pred_p_ratio.to_numpy(float), right.pred_p_ratio.to_numpy(float)
                    mask = np.isfinite(y) & np.isfinite(left_pred) & np.isfinite(right_pred)
                    left_metrics, right_metrics = metrics(y[mask], left_pred[mask]), metrics(y[mask], right_pred[mask])
                    pair_rows.append({"source": source, "horizon": h, "comparison": comparison, "model_seed": seed,
                                      "common_valid": int(mask.sum()), "total": len(mask),
                                      "left_common_r2": left_metrics["p_ratio_r2"],
                                      "right_common_r2": right_metrics["p_ratio_r2"],
                                      "mean_paired_abs_error_difference_left_minus_right":
                                      float(np.mean(np.abs(left_pred[mask]-y[mask])-np.abs(right_pred[mask]-y[mask])))
                                      if mask.any() else float("nan")})
    return pd.DataFrame(source_rows), pd.DataFrame(pair_rows), pd.DataFrame(seed_rows)


def main():
    start = time.monotonic()
    snapshot_manifest_path = HERE / "manifest.json"
    snapshot_manifest = json.loads(snapshot_manifest_path.read_text())
    for relative, digest in snapshot_manifest["snapshot_files"].items():
        if sha(HERE / relative) != digest:
            raise ValueError(f"Transfer evaluation snapshot changed: {relative}")
    for relative, digest in snapshot_manifest["external_files"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Transfer evaluation dependency changed: {relative}")
    if sha(H1_CODE / "manifest.json") != snapshot_manifest["h1_fit_manifest_sha256"]:
        raise ValueError("Frozen H1 dependency manifest changed")
    if SOURCES != ("node_mixed", "stiffness_mixed") or BASES != (904297, 104729, 224737) or \
            HORIZONS != (100, 150, 200) or tuple(IDS) != tuple(range(60, 100)):
        raise ValueError("Registered transfer cohort changed")
    if Q["training_protocol_sha256"] != sha(TRAINING_PROTOCOL) or Q["final_test"]:
        raise ValueError("Transfer evaluation protocol or training boundary changed")
    if Q["sources"] != list(SOURCES) or Q["network_ids_inclusive"] != [60, 99] or \
            Q["thermal_seed_bases"] != list(BASES) or Q["horizons"] != list(HORIZONS) or \
            Q["modes"] != list(OLD_MODES + NEW_MODES):
        raise ValueError("Transfer evaluation declared cohort or modes changed")
    out = RESULTS / "transfer_comparison_v1"
    if out.exists():
        raise FileExistsError(f"Evaluation output already exists: {out}")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    frozen, frozen_receipt, original, inputs, input_sha = frozen_dependencies()
    archived = load_frozen_rows()
    archived_replica = pd.read_csv(THERMAL_ANALYSIS / "per_replica.csv")
    gnns = load_gnns()
    ae, norm, stats, latents, latent_receipts = load_latents(frozen)
    inference_seconds = {mode: 0.0 for mode in NEW_MODES}
    old_common_path = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1/common.py"
    old_common = imported("paper_matched_old_common", old_common_path)
    modes = OLD_MODES + NEW_MODES
    rows, replica_rows, status_rows, curves, replica_curves = [], [], [], {}, {}
    raw_hashes, receipt_hashes, parity_max = {}, {}, 0.0
    with np.load(THERMAL_ANALYSIS / "per_replica_strain_curves.npz") as curves_archive:
        archived_curves = {key: curves_archive[key] for key in curves_archive.files if key.endswith("_truth")}
    for source in SOURCES:
        raw_hashes[source], receipt_hashes[source] = {}, {}
        for ident in IDS:
            input_record = inputs["sources"][source][str(ident)]
            by_mode = {mode: {} for mode in NEW_MODES}
            failures = {}
            raw_hashes[source][str(ident)] = {}
            receipt_hashes[source][str(ident)] = {}
            for base in BASES:
                path, status, digest = frozen.replica_input(source, ident, base, original[source],
                                                             input_record, input_sha)
                status_rows.append({"source": source, "trajectory_id": ident, "seed_base": base,
                                    "status": status, "trajectory_sha256": digest if status == "complete" else ""})
                if status != "complete":
                    failures[str(base)] = status
                    continue
                if base != 904297:
                    receipt_hashes[source][str(ident)][str(base)] = sha(path.parent / "receipt.json")
                sim, raw_hash = frozen.load_simulation(path, digest, source, ident)
                raw_hashes[source][str(ident)][str(base)] = raw_hash
                record = frozen.T.E.M.prepare_record(sim)
                truth = frozen.T.E.M.physical_truth(record)[:201]
                reference_graph = record["physical_reference"]
                truth_curve = frozen.physical_strain_curve(reference_graph, truth)
                for h in HORIZONS:
                    existing = archived[(archived.source.eq(source)) & archived.trajectory_id.eq(ident)
                                        & archived.horizon.eq(h) & archived["mode"].eq("ae_reconstruction")]
                    if len(existing) != 1:
                        raise ValueError("Missing archived truth row")
                archived_curve = archived_curves[f"{source}_{ident}_ae_reconstruction_{base}_truth"]
                difference = np.max(np.abs(truth_curve - archived_curve))
                if not np.isfinite(difference) or difference > 1e-10:
                    raise ValueError(f"Frozen physical truth curve mismatch: {source}/{ident}/{base}: {difference}")
                parity_max = max(parity_max, float(difference))
                for h in HORIZONS:
                    old_replica = archived_replica[
                        archived_replica.source.eq(source) & archived_replica.trajectory_id.eq(ident)
                        & archived_replica.seed_base.eq(base) & archived_replica.horizon.eq(h)
                        & archived_replica["mode"].eq("ae_reconstruction")]
                    if len(old_replica) != 1:
                        raise ValueError(f"Missing archived replica score: {source}/{ident}/{base}/{h}")
                    current_truth = frozen.fit_strain_curve(truth_curve, h)["p_ratio"]
                    parity_max = max(parity_max, exact_or_both_nan(
                        current_truth, float(old_replica.iloc[0].true_p_ratio),
                        f"{source}/{ident}/{base}/{h}"))
                latent_record, _ = frozen.T.prepare_validation([sim], ae, norm)
                latent_record = latent_record[0]
                for mode in NEW_MODES:
                    inference_start = time.monotonic()
                    if mode in CONTROL_MODES:
                        prediction = control_path(truth, mode)
                    elif mode in LATENT_MODES:
                        prediction = frozen.T.R.rollout_paths(latents[mode], [latent_record], stats, ae, norm)[0][2]
                    else:
                        prediction = gnn_path(gnns[mode], sim, old_common)
                    inference_seconds[mode] += time.monotonic() - inference_start
                    if prediction.shape != truth.shape:
                        raise ValueError(f"Physical path shape changed: {source}/{ident}/{base}/{mode}")
                    prediction_curve = frozen.physical_strain_curve(reference_graph, prediction)
                    replica_curves[f"{source}_{ident}_{mode}_{base}_truth"] = truth_curve
                    replica_curves[f"{source}_{ident}_{mode}_{base}_prediction"] = prediction_curve
                    by_mode[mode][base] = {
                        "truth": truth_curve, "prediction": prediction_curve,
                        "complete_truth": bool(np.isfinite(truth).all()),
                        "complete_prediction": bool(np.isfinite(prediction).all())}
                    for h in HORIZONS:
                        finite = np.isfinite(truth[:h+1]).all(axis=2) & np.isfinite(prediction[:h+1]).all(axis=2)
                        sq = np.square(prediction[:h+1]-truth[:h+1]).sum(axis=2)
                        squared_error = float(np.sum(sq[finite]))
                        mse = squared_error / (2 * int(finite.sum())) if finite.any() else float("nan")
                        replica_rows.append({"source": source, "trajectory_id": ident, "mode": mode,
                                             "seed_base": base, "horizon": h, "physical_coordinate_mse": mse,
                                             "physical_coordinate_squared_error_sum": squared_error,
                                             "finite_node_frames": int(finite.sum()), "total_node_frames": int(finite.size),
                                             "complete_truth_201": bool(np.isfinite(truth).all()),
                                             "complete_prediction_201": bool(np.isfinite(prediction).all())})
                del sim
            for mode in NEW_MODES:
                current, mean = fit_replicas(frozen, by_mode[mode], failures, source, ident, mode)
                for row in current:
                    old = archived[(archived.source.eq(source)) & archived.trajectory_id.eq(ident)
                                   & archived.horizon.eq(row["horizon"]) & archived["mode"].eq("ae_reconstruction")]
                    old_truth = float(old.iloc[0].true_p_ratio)
                    new_truth = row["true_p_ratio"]
                    parity_max = max(parity_max, exact_or_both_nan(
                        new_truth, old_truth, f"{source}/{ident}/{row['horizon']}"))
                rows.extend(current)
                for role, curve in mean.items():
                    curves[f"{source}_{ident}_{mode}_{role}"] = curve
            print(f"Completed {source}/{ident}: {len(BASES) - len(failures)}/{len(BASES)} replicas", flush=True)
    combined = pd.concat((archived, pd.DataFrame(rows)), ignore_index=True)
    summary, paired, seed = summarize(combined, modes, frozen.T.base_response_metrics.scalar_prediction_metrics)
    replica_frame = pd.DataFrame(replica_rows)
    coordinate_rows = []
    for (source, h, mode), group in replica_frame.groupby(["source", "horizon", "mode"], sort=False):
        finite = int(group.finite_node_frames.sum())
        coordinate_rows.append({"source": source, "horizon": h, "mode": mode,
                                "physical_coordinate_mse": float(group.physical_coordinate_squared_error_sum.sum() / (2 * finite))
                                if finite else float("nan"),
                                "coordinate_finite_node_frames": finite,
                                "coordinate_total_node_frames": int(group.total_node_frames.sum()),
                                "coordinate_complete_replicas": int(group.complete_prediction_201.sum()),
                                "coordinate_total_replicas": 120})
    summary = summary.merge(pd.DataFrame(coordinate_rows), on=["source", "horizon", "mode"], how="left",
                            validate="one_to_one")
    out.mkdir(parents=True, exist_ok=False)
    outputs = {"per_network": out / "per_network.csv", "per_replica": out / "per_replica.csv",
               "replica_status": out / "replica_status.csv", "source_horizon_summary": out / "source_horizon_summary.csv",
               "paired_comparison": out / "paired_comparison.csv", "model_seed_summary": out / "model_seed_summary.csv",
               "per_replica_strain_curves": out / "per_replica_strain_curves.npz",
               "mean_strain_curves": out / "mean_strain_curves.npz"}
    combined.to_csv(outputs["per_network"], index=False)
    replica_frame.to_csv(outputs["per_replica"], index=False)
    pd.DataFrame(status_rows).to_csv(outputs["replica_status"], index=False)
    summary.to_csv(outputs["source_horizon_summary"], index=False)
    paired.to_csv(outputs["paired_comparison"], index=False)
    seed.to_csv(outputs["model_seed_summary"], index=False)
    np.savez_compressed(outputs["per_replica_strain_curves"], **replica_curves)
    np.savez_compressed(outputs["mean_strain_curves"], **curves)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "final_test_used": False, "training_or_checkpoint_selection": False,
               "transfer_protocol_sha256": sha(HERE / "transfer_protocol.json"),
               "training_protocol_sha256": sha(TRAINING_PROTOCOL), "evaluator_sha256": sha(HERE / "evaluate_transfer.py"),
               "thermal3_completed_receipt_sha256": sha(THERMAL_ANALYSIS / "completed.json"),
               "thermal3_evaluator_sha256": sha(THERMAL_CODE / "evaluate_ensemble.py"),
               "gnn_helper_sha256": sha(GNN_FROZEN_HELPER),
               "gnn_record_helper_sha256": sha(old_common_path),
               "gnn_selected": {mode: data["receipt"] for mode, data in gnns.items()},
               "latent_selected": latent_receipts,
               "parameter_count_by_mode": {**{mode: sum(p.numel() for p in model.parameters()) for mode, model in latents.items()},
                                           **{mode: sum(p.numel() for p in data["model"].parameters()) for mode, data in gnns.items()}},
               "inference_wall_seconds_by_mode": inference_seconds,
               "inference_timing_scope": "prediction and physical inversion, including GNN record preparation; excludes latent AE encoding, trajectory loading, scoring, and output writes",
               "transfer_trajectory_sha256": raw_hashes, "physics_receipt_sha256": receipt_hashes,
               "r0_truth_curve_max_abs_vs_frozen": parity_max,
               "output_sha256": {name: sha(path) for name, path in outputs.items()},
               "wall_seconds": time.monotonic()-start,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def load_gnns():
    frozen_helper = GNN_FROZEN_HELPER
    package_name = "paper_transfer_frozen_gnn"
    package = types.ModuleType(package_name)
    package.__path__ = [str(frozen_helper.parent)]
    sys.modules[package_name] = package
    paper_matched_gnn = imported(package_name + ".paper_matched_gnn", frozen_helper)
    sys.modules[paper_matched_gnn.__name__] = paper_matched_gnn
    load_selected = paper_matched_gnn.load_selected
    selected = {}
    for seed in (123, 456):
        folder = RESULTS / f"gnn_s{seed}"
        checkpoint = folder / "best_response.pt"
        receipt_path = folder / "selected_frozen.json"
        receipt = json.loads(receipt_path.read_text())
        if receipt["status"] != "frozen_before_transfer" or int(receipt["seed"]) != seed:
            raise ValueError(f"GNN seed {seed} is not frozen before transfer")
        if receipt["protocol_sha256"] != sha(TRAINING_PROTOCOL):
            raise ValueError(f"GNN seed {seed} protocol changed")
        manifest_path = RESULTS / "code_v1/manifest.json"
        history_path = folder / "validation_history.json"
        if receipt["code_manifest_sha256"] != sha(manifest_path) or \
                receipt["validation_history_sha256"] != sha(history_path) or \
                receipt["fit_completed_sha256"] != sha(folder / "fit_completed.json"):
            raise ValueError(f"GNN seed {seed} fit provenance changed")
        digest = sha(checkpoint)
        if receipt["selected_checkpoint_sha256"] != digest:
            raise ValueError(f"GNN seed {seed} selected checkpoint changed")
        model, stats = load_selected(checkpoint)
        selected[f"gnn_s{seed}"] = {
            "model": model, "stats": stats, "module": paper_matched_gnn,
            "receipt": {"path": str(receipt_path), "sha256": sha(receipt_path),
                        "checkpoint_path": str(checkpoint), "checkpoint_sha256": digest,
                        "selected_epoch": int(receipt["selected_epoch"]),
                        "validation_h200_mean_r2": float(receipt["selection_validation_h200_mean_r2"]),
                        "code_manifest_sha256": receipt["code_manifest_sha256"]},
        }
    return selected


@torch.no_grad()
def gnn_path(model_entry, sim, old_common):
    record = old_common.prepare_record(sim[:500])
    predicted = model_entry["module"].rollout(model_entry["model"], record, model_entry["stats"], horizon=200)
    physical = old_common.physical_xy(record, predicted)
    if physical.ndim != 3 or physical.shape[0] != 201 or physical.shape[2] != 2:
        raise ValueError("GNN did not produce a 201-frame physical position path")
    return physical


if __name__ == "__main__":
    main()
