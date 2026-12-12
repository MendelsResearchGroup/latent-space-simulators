"""Evaluate three thermal realizations with the unchanged paper-03 checkpoints."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
FROZEN = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/code_v1"
TRACE = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1/code_v1"
OLD_PROTOCOL = json.loads((FROZEN / "protocol.json").read_text())
HELPERS = OLD_PROTOCOL["frozen_inputs"]
SEARCH_PATHS = [str(folder.parent) for folder in (
    ROOT / HELPERS["source_loader"]["path"],
    ROOT / HELPERS["evaluator"]["path"],
    ROOT / HELPERS["rich_run"]["path"],
    ROOT / HELPERS["matched_common"]["path"],
    ROOT / HELPERS["base_simulation"]["path"],
    ROOT / HELPERS["base_thermal_metric"]["path"],
)]
sys.path[:0] = SEARCH_PATHS + [
    str((ROOT / HELPERS["base_data"]["path"]).parents[1]),
    str(ROOT / "src"), "/rg/mendels_prj/alexander.z/MetaForge/src", str(FROZEN)]
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/analysis"
SOURCES = tuple(P["source_order"])
HORIZONS = tuple(P["frozen_evaluation"]["horizons"])
BASES = tuple(P["thermal_seed_bases"])
MODES = ("ae_reconstruction", "attention_s123", "attention_s456")


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen helper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = imported("frozen_max2k_transfer", FROZEN / "evaluate_transfer.py")
X = imported("frozen_max2k_single_loader", TRACE / "export.py")
THERMAL = imported("frozen_thermal_ensemble", Path(__file__).resolve().parent / "thermal_ensemble_frozen.py")
fit_strain_curve = THERMAL.fit_strain_curve
score_strain_ensemble = THERMAL.score_strain_ensemble


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_code_manifest() -> dict:
    manifest = json.loads((HERE / "evaluation_code_manifest.json").read_text())
    for name, expected in manifest.items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Ensemble evaluation code changed: {name}")
    required = {"evaluate_ensemble.py", "thermal_ensemble_frozen.py", "protocol.json",
                "evaluate.pbs", "check_ensemble.py"}
    if set(manifest) != required:
        raise ValueError("Ensemble evaluation manifest file set changed")
    return manifest


def validate_original_manifests() -> dict:
    if SOURCES != ("node_mixed", "stiffness_mixed") or BASES != (904297, 104729, 224737) or \
            HORIZONS != (100, 150, 200) or tuple(P["validation_ids_inclusive"]) != (60, 99):
        raise ValueError("Evaluation cohort, thermal seeds or estimator changed")
    T.verify_inputs()
    if sha(TRACE / "manifest.json") != "12915edb03d92856bacae57e6ff34c4324eccc006301e331be8930c24e4f3ec7" or \
            sha(TRACE / "export.py") != "6e83929f322a58ab95a8e4209f3e68ab7aecd57542c51486a7437232afc2f3f0":
        raise ValueError("Frozen single-trajectory loader changed")
    original = {}
    for source in SOURCES:
        folder = Path(P["original_root"]) / P["source_branches"][source]
        manifest_path = folder / "manifest.json"
        if sha(manifest_path) != P["original_manifest_sha256"][source]:
            raise ValueError(f"Original manifest changed: {source}")
        data = json.loads(manifest_path.read_text())
        if data["status"] != "complete" or len(data["records"]) != 200:
            raise ValueError(f"Original manifest incomplete: {source}")
        original[source] = data
    return original


def replica_input(source: str, network: int, base: int, original: dict,
                  input_record: dict, input_manifest_sha: str):
    """Return a hash-checked path or a declared missing/failure reason."""
    reference = original["records"][network]
    if int(reference["source_index"]) != network or int(reference["thermal_seed"]) != 904298 + network:
        raise ValueError(f"Original identity mismatch: {source}/{network}")
    if any(input_record["record"][key] != reference[key] for key in
           ("source_index", "source_chunk", "temperature_K", "thermal_seed", "trajectory", "sha256")):
        raise ValueError(f"Archived input record mismatch: {source}/{network}")
    if base == 904297:
        path = Path(reference["trajectory"])
        if not path.is_file():
            return None, "missing_original_trajectory", None
        return path, "complete", reference["sha256"]
    folder = OUT.parent / "physics" / source / f"seed_{base}" / f"network_{network:05d}"
    receipt_path = folder / "receipt.json"
    if not receipt_path.is_file():
        return None, "physics_failed" if (folder / "failure.json").is_file() else "missing_physics_receipt", None
    receipt = json.loads(receipt_path.read_text())
    expected = {"status": "complete", "source": source, "source_index": network,
                "source_chunk": reference["source_chunk"],
                "temperature_K": reference["temperature_K"], "seed_base": base,
                "thermal_seed": base + 1 + network,
                "original_trajectory_sha256": reference["sha256"],
                "original_network_sha256": input_record["network_sha256"],
                "original_script_sha256": input_record["script_sha256"],
                "input_manifest_sha256": input_manifest_sha,
                "frames": 1500, "md_steps_between_frames": 200}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Physics receipt identity mismatch: {source}/{network}/{base}")
    path = folder / "trajectory.pt"
    if not path.is_file():
        return None, "missing_replica_trajectory", sha(receipt_path)
    digest = receipt["output_sha256"]["trajectory.pt"]
    return path, "complete", digest


def load_simulation(path: Path, expected_sha: str, source: str, network: int):
    """Use the hash-checking frozen one-trajectory loader exactly."""
    selected = {"datasets": {source: {"records": [None] * (network + 1)}}}
    selected["datasets"][source]["records"][network] = {
        "trajectory_path": str(path), "trajectory_sha256": expected_sha}
    sim, actual = X.load_one(source, network, selected)
    if int(sim[0].source_sim_id) != network or str(sim[0].source_name) != source:
        raise ValueError(f"Normalized identity mismatch: {source}/{network}/{path}")
    return sim, actual


def physical_strain_curve(reference, positions: np.ndarray) -> np.ndarray:
    """Apply the pinned frozen frame-0 boundary and physical strain extractor."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape != (201, len(reference.x), 2):
        raise ValueError("Expected physical reference graph and path [201,nodes,2]")
    scoring = T.E.frozen_scoring
    sides = scoring.directional_side_indices_from_box(reference, quantile=.1)
    result = scoring.frame_time_ols_p_ratio(
        positions, sides, frame_index=np.arange(201), min_frames=8,
        min_axial_total_strain=.001)
    return np.column_stack((result["strain_x"], result["strain_y"]))


@torch.no_grad()
def model_curves(sim, ae, norm, stats, props):
    records, ae_paths = T.prepare_validation([sim], ae, norm)
    paths = {"ae_reconstruction": ae_paths[0]}
    for seed, model in props.items():
        paths[f"attention_s{seed}"] = T.R.rollout_paths(model, records, stats, ae, norm)[0]
    result = {}
    for mode, (record, truth, predicted) in paths.items():
        reference = record["physical_reference"]
        result[mode] = {
            "truth": physical_strain_curve(reference, truth),
            "prediction": physical_strain_curve(reference, predicted),
            "complete_truth": bool(np.isfinite(truth).all()),
            "complete_prediction": bool(np.isfinite(predicted).all()),
        }
    return result


def parity_against_frozen(rows: pd.DataFrame, source: str, network: int, mode: str,
                          curves: dict) -> float:
    old = rows[(rows.source == source) & rows.trajectory_id.eq(network)].sort_values("horizon")
    if len(old) != len(HORIZONS) or tuple(old.horizon) != HORIZONS:
        raise ValueError(f"Frozen single-run rows incomplete: {source}/{network}/{mode}")
    maximum = 0.0
    for _, row in old.iterrows():
        h = int(row.horizon)
        for label, column in (("truth", "true_p_ratio"), ("prediction", "pred_p_ratio")):
            current = fit_strain_curve(curves[label], h)["p_ratio"]
            frozen = float(row[column])
            if np.isnan(current) and np.isnan(frozen):
                continue
            if not np.isfinite(current) or not np.isfinite(frozen):
                raise ValueError(f"Frozen single-run validity mismatch: {source}/{network}/{mode}/{h}")
            error = abs(current - frozen)
            if error >= 1e-5:
                raise ValueError(f"Frozen single-run p-ratio mismatch: {source}/{network}/{mode}/{h}: {error}")
            maximum = max(maximum, error)
    return maximum


def score_network(source: str, network: int, mode: str, replicas: dict, failures: dict):
    role_complete = {role: all(base in replicas and replicas[base]["complete_" + role] and
                               np.isfinite(replicas[base][role]).all() for base in BASES)
                     for role in ("truth", "prediction")}
    curves, scores = {}, {}
    for role in ("truth", "prediction"):
        if role_complete[role]:
            batch = np.stack([replicas[base][role] for base in BASES])
            curves[role], scores[role] = score_strain_ensemble(batch, HORIZONS)
        else:
            curves[role] = np.full((201, 2), np.nan)
            scores[role] = {h: {"p_ratio": float("nan"), "valid": False,
                                "reason": "incomplete_three_replica_set"} for h in HORIZONS}
    complete = role_complete["truth"] and role_complete["prediction"]
    thermal_spread = {}
    for h in HORIZONS:
        thermal_spread[h] = {}
        for role in ("truth", "prediction"):
            individual = np.asarray([fit_strain_curve(replicas[base][role], h)["p_ratio"]
                                     for base in BASES if base in replicas], dtype=float)
            finite = int(np.isfinite(individual).sum())
            thermal_spread[h][role] = (float(np.std(individual, ddof=1)) if finite == 3
                                       else float("nan"), finite)
    rows = []
    for h in HORIZONS:
        target = scores["truth"][h]
        estimate = scores["prediction"][h]
        r0_pred = fit_strain_curve(replicas[904297]["prediction"], h)["p_ratio"] if 904297 in replicas else float("nan")
        rows.append({"source": source, "trajectory_id": network, "mode": mode,
                     "horizon": h, "replica_count": len(replicas),
                     "all_three_truth_complete": role_complete["truth"],
                     "all_three_prediction_complete": role_complete["prediction"],
                     "all_three_complete": complete,
                     "failure_by_seed_base": json.dumps(failures, sort_keys=True),
                     "true_p_ratio": target["p_ratio"],
                     "pred_p_ratio": estimate["p_ratio"],
                     "true_valid": target["valid"], "pred_valid": estimate["valid"],
                     "true_reason": target["reason"], "pred_reason": estimate["reason"],
                     "r0_pred_vs_mean_truth_p_ratio": r0_pred,
                     "true_thermal_p_sample_sd": thermal_spread[h]["truth"][0],
                     "true_thermal_p_finite_count": thermal_spread[h]["truth"][1],
                     "pred_thermal_p_sample_sd": thermal_spread[h]["prediction"][0],
                     "pred_thermal_p_finite_count": thermal_spread[h]["prediction"][1]})
    return rows, curves


def summarize(ensemble: pd.DataFrame, old_rows: dict[str, pd.DataFrame]):
    entries = []
    metric = T.base_response_metrics.scalar_prediction_metrics
    for mode in MODES:
        for source in SOURCES:
            for h in HORIZONS:
                e = ensemble[(ensemble["mode"] == mode) & (ensemble.source == source) & ensemble.horizon.eq(h)].sort_values("trajectory_id")
                old = old_rows[mode][(old_rows[mode].source == source) & old_rows[mode].horizon.eq(h)].sort_values("trajectory_id")
                if len(e) != 40 or len(old) != 40 or not np.array_equal(e.trajectory_id, old.trajectory_id):
                    raise ValueError("Summary cohort mismatch")
                all_old = metric(old.true_p_ratio, old.pred_p_ratio)
                mean = metric(e.true_p_ratio, e.pred_p_ratio)
                common = (np.isfinite(e.true_p_ratio.to_numpy(float)) &
                          np.isfinite(e.pred_p_ratio.to_numpy(float)) &
                          np.isfinite(old.true_p_ratio.to_numpy(float)) &
                          np.isfinite(old.pred_p_ratio.to_numpy(float)))
                old_common = metric(old.true_p_ratio.to_numpy(float)[common], old.pred_p_ratio.to_numpy(float)[common])
                ensemble_common = metric(e.true_p_ratio.to_numpy(float)[common], e.pred_p_ratio.to_numpy(float)[common])
                diagnostic = metric(e.true_p_ratio, e.r0_pred_vs_mean_truth_p_ratio)
                entries.append({"source": source, "horizon": h, "mode": mode,
                                "single_r0_r2": all_old["p_ratio_r2"], "single_r0_valid": all_old["valid"],
                                "single_r0_common_valid_r2": old_common["p_ratio_r2"],
                                "ensemble_common_valid_r2": ensemble_common["p_ratio_r2"],
                                "common_valid": old_common["valid"],
                                "ensemble_r2": mean["p_ratio_r2"], "ensemble_mae": mean["mae"],
                                "ensemble_valid": mean["valid"], "ensemble_total": mean["total"],
                                "ensemble_true_valid": mean["true_valid"],
                                "r0_pred_vs_mean_truth_r2": diagnostic["p_ratio_r2"],
                                "r0_pred_vs_mean_truth_valid": diagnostic["valid"],
                                "all_three_complete": int(e.all_three_complete.sum())})
    return pd.DataFrame(entries)


@torch.no_grad()
def main():
    started = time.monotonic()
    code_hashes = verify_code_manifest()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if (OUT / "completed.json").exists():
        raise FileExistsError("Ensemble evaluation already completed")
    original = validate_original_manifests()
    inputs_path = OUT.parent / "inputs_manifest.json"
    input_manifest_sha = sha(inputs_path)
    if input_manifest_sha != "868b8e552fd8a5db404eccdd47cdf55e5e5966a8846a0bcb9f6ceafbbb7e26ad" or \
            sha(OUT.parent / "code_v1/manifest.json") != "07ac13a3a85efbb75ba56a4fa97a79c2f3ced068da58c1fe3acb747aa0e390df":
        raise ValueError("Frozen generation input or code manifest changed")
    inputs = json.loads(inputs_path.read_text())
    if inputs["study"] != P["study"] or set(inputs["sources"]) != set(SOURCES) or \
            inputs["protocol_sha256"] != sha(HERE / "protocol.json"):
        raise ValueError("Physics input manifest cohort changed")
    ae, norm, stats, props, epochs = T.models()
    recovery_path = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1/aggregation_recovery/recovery_receipt.json"
    if sha(recovery_path) != "fb6fb94e6b80f5f9e4f788e4a45fbc758cb8a42584cadf4f31d678308c1f9de0":
        raise ValueError("Frozen validation recovery receipt changed")
    recovery = json.loads(recovery_path.read_text())
    old_csv_hashes = {}
    for mode in MODES:
        path = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1" / mode / "per_network.csv"
        actual = sha(path)
        if actual != recovery["saved_csv_sha256"][mode]["per_network_sha256"]:
            raise ValueError(f"Frozen single-run CSV changed: {mode}")
        old_csv_hashes[mode] = actual
    old_rows = {mode: pd.read_csv(ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1" /
                                  mode / "per_network.csv") for mode in MODES}
    rows, replica_rows, status_rows, mean_curves, replica_curves, raw_hashes, physics_receipts, parity_max = [], [], [], {}, {}, {}, {}, 0.0
    for source in SOURCES:
        raw_hashes[source] = {}
        physics_receipts[source] = {}
        for network in range(60, 100):
            by_mode = {mode: {} for mode in MODES}
            failures = {}
            raw_hashes[source][str(network)] = {}
            physics_receipts[source][str(network)] = {}
            reference = original[source]["records"][network]
            input_record = inputs["sources"][source][str(network)]
            for base in BASES:
                path, status, digest = replica_input(source, network, base, original[source],
                                                     input_record, input_manifest_sha)
                status_rows.append({"source": source, "trajectory_id": network,
                                    "source_chunk": reference["source_chunk"],
                                    "temperature_K": reference["temperature_K"],
                                    "seed_base": base, "thermal_seed": base + 1 + network,
                                    "status": status, "trajectory_sha256": digest if status == "complete" else ""})
                if status != "complete":
                    failures[str(base)] = status
                    continue
                if base != 904297:
                    physics_receipts[source][str(network)][str(base)] = sha(path.parent / "receipt.json")
                sim, actual_sha = load_simulation(path, digest, source, network)
                raw_hashes[source][str(network)][str(base)] = actual_sha
                for mode, curves in model_curves(sim, ae, norm, stats, props).items():
                    by_mode[mode][base] = curves
                    for role in ("truth", "prediction"):
                        replica_curves[f"{source}_{network}_{mode}_{base}_{role}"] = curves[role]
                    if base == 904297:
                        parity_max = max(parity_max, parity_against_frozen(
                            old_rows[mode], source, network, mode, curves))
                    for h in HORIZONS:
                        truth = fit_strain_curve(curves["truth"], h)
                        pred = fit_strain_curve(curves["prediction"], h)
                        replica_rows.append({"source": source, "trajectory_id": network,
                                             "temperature_K": reference["temperature_K"],
                                             "source_chunk": reference["source_chunk"],
                                             "mode": mode, "seed_base": base,
                                             "thermal_seed": base + 1 + network,
                                             "trajectory_sha256": actual_sha, "horizon": h,
                                             "true_p_ratio": truth["p_ratio"], "pred_p_ratio": pred["p_ratio"],
                                             "true_valid": truth["valid"], "pred_valid": pred["valid"],
                                             "true_slope_x": truth["slope_x"], "true_slope_y": truth["slope_y"],
                                             "pred_slope_x": pred["slope_x"], "pred_slope_y": pred["slope_y"],
                                             "complete_truth_201": curves["complete_truth"],
                                             "complete_prediction_201": curves["complete_prediction"]})
                del sim
            for mode in MODES:
                network_rows, curves = score_network(source, network, mode, by_mode[mode], failures)
                for row in network_rows:
                    row.update(temperature_K=reference["temperature_K"], source_chunk=reference["source_chunk"])
                rows.extend(network_rows)
                for role, curve in curves.items():
                    mean_curves[f"{source}_{network}_{mode}_{role}"] = curve
    OUT.mkdir(parents=True, exist_ok=True)
    ensemble = pd.DataFrame(rows)
    summary = summarize(ensemble, old_rows)
    paths = {"per_network_ensemble": OUT / "per_network_ensemble.csv",
             "per_replica": OUT / "per_replica.csv",
             "replica_status": OUT / "replica_status.csv",
             "source_horizon_summary": OUT / "source_horizon_summary.csv",
             "attention_seed_summary": OUT / "attention_seed_summary.csv",
             "mean_strain_curves": OUT / "mean_strain_curves.npz",
             "per_replica_strain_curves": OUT / "per_replica_strain_curves.npz"}
    ensemble.to_csv(paths["per_network_ensemble"], index=False)
    pd.DataFrame(replica_rows).to_csv(paths["per_replica"], index=False)
    pd.DataFrame(status_rows).to_csv(paths["replica_status"], index=False)
    summary.to_csv(paths["source_horizon_summary"], index=False)
    seed_rows = []
    for source in SOURCES:
        for h in HORIZONS:
            pair = summary[(summary.source == source) & summary.horizon.eq(h) &
                           summary["mode"].isin(("attention_s123", "attention_s456"))]
            if len(pair) != 2:
                raise ValueError("Missing attention model seed")
            scores = pair.ensemble_r2.to_numpy(float)
            seed_rows.append({"source": source, "horizon": h, "model_seeds": "123,456",
                              "finite_r2_seed_count": int(np.isfinite(scores).sum()),
                              "ensemble_r2_model_seed_mean": float(np.mean(scores)) if np.isfinite(scores).all() else float("nan"),
                              "ensemble_r2_model_seed_sample_sd": float(np.std(scores, ddof=1)) if np.isfinite(scores).all() else float("nan"),
                              "valid_by_model_seed": ",".join(map(str, pair.ensemble_valid.astype(int))),
                              "total_by_model_seed": "40,40"})
    pd.DataFrame(seed_rows).to_csv(paths["attention_seed_summary"], index=False)
    np.savez_compressed(paths["mean_strain_curves"], **mean_curves)
    np.savez_compressed(paths["per_replica_strain_curves"], **replica_curves)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "validation_ids_inclusive": [60, 99], "final_test_used": False,
               "training_or_checkpoint_selection": False,
               "protocol_sha256": sha(HERE / "protocol.json"),
               "evaluation_code_manifest_sha256": sha(HERE / "evaluation_code_manifest.json"),
               "evaluation_code_sha256": code_hashes,
               "evaluator_sha256": sha(HERE / "evaluate_ensemble.py"),
               "thermal_ensemble_helper_sha256": sha(HERE / "thermal_ensemble_frozen.py"),
               "frozen_input_sha256": {name: info["sha256"] for name, info in HELPERS.items()},
               "frozen_single_run_csv_sha256": old_csv_hashes,
               "frozen_recovery_receipt_sha256": sha(recovery_path),
               "selected_attention_epochs": epochs,
               "raw_validation_trajectory_sha256": raw_hashes,
               "physics_inputs_manifest_sha256": input_manifest_sha,
               "physics_receipt_sha256": physics_receipts,
               "original_manifest_sha256": P["original_manifest_sha256"],
               "r0_p_ratio_max_abs_vs_frozen_csv": parity_max,
               "output_sha256": {name: sha(path) for name, path in paths.items()},
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (OUT / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "h200": summary[summary.horizon.eq(200)][
        ["source", "mode", "ensemble_r2", "ensemble_valid", "ensemble_total"]].to_dict("records")}), flush=True)


if __name__ == "__main__":
    main()
