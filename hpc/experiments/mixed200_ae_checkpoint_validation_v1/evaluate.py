"""Evaluation-only, exact-current-validation physical AE checkpoint comparison."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import prepare as frozen_prepare
import scoring as frozen_scoring
import lss.data as repository_data

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_ae_checkpoint_validation_v1"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
M = frozen_prepare.M
L = frozen_prepare.L
D = frozen_prepare.D
score_physical_paths = frozen_scoring.score_physical_paths
HORIZONS = tuple(PROTOCOL["horizons"])
SOURCES = tuple(PROTOCOL["sources"])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def norm_sha(norm: dict) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(norm.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def verify_inputs():
    frozen = {}
    for label, info in PROTOCOL["frozen_inputs"].items():
        frozen[label] = sha(ROOT / info["path"])
        if frozen[label] != info["sha256"]:
            raise ValueError(f"Frozen input changed: {label}")
    for label, info in PROTOCOL["candidates"].items():
        if sha(ROOT / info["checkpoint"]) != info["checkpoint_sha256"] or \
                sha(ROOT / info["recipe"]) != info["recipe_sha256"]:
            raise ValueError(f"Candidate artifact changed: {label}")
    if Path(frozen_prepare.__file__).resolve() != \
            ROOT / PROTOCOL["frozen_inputs"]["rich_prepare"]["path"]:
        raise ValueError("Wrong frozen preparation helper imported")
    if Path(frozen_scoring.__file__).resolve() != \
            ROOT / PROTOCOL["frozen_inputs"]["rich_scoring"]["path"] or \
            Path(M.__file__).resolve() != ROOT / PROTOCOL["frozen_inputs"]["matched_common"]["path"] or \
            Path(L.__file__).resolve() != ROOT / PROTOCOL["frozen_inputs"]["matched_latent"]["path"] or \
            Path(D.__file__).resolve() != ROOT / PROTOCOL["frozen_inputs"]["dimension_load_ae"]["path"] or \
            Path(D.C.__file__).resolve() != ROOT / PROTOCOL["frozen_inputs"]["dimension_count_dependency"]["path"] or \
            Path(D.P.__file__).resolve() != ROOT / PROTOCOL["frozen_inputs"]["dimension_prop_dependency"]["path"] or \
            Path(repository_data.__file__).resolve() != \
            ROOT / PROTOCOL["frozen_inputs"]["repository_data_loader"]["path"]:
        raise ValueError("Wrong frozen physical/latent helper imported")
    rich_protocol = json.loads((ROOT / PROTOCOL["frozen_inputs"]["rich_protocol"]["path"]).read_text())
    for label, key in (("dimension_load_ae", "dimension_run"),
                       ("dimension_count_dependency", "count_run"),
                       ("dimension_prop_dependency", "prop_run"),
                       ("matched_common", "matched_common"),
                       ("matched_latent", "matched_latent")):
        if rich_protocol["frozen_helpers"][key] != PROTOCOL["frozen_inputs"][label]["path"] or \
                rich_protocol["frozen_helpers"][key + "_sha256"] != frozen[label]:
            raise ValueError(f"Rich protocol helper linkage changed: {label}")
    if rich_protocol["frozen_base_code_manifest_sha256"] != frozen["base_code_manifest"] or \
            rich_protocol["frozen_matched_code_manifest_sha256"] != frozen["matched_code_manifest"]:
        raise ValueError("Frozen base/matched helper manifest changed")
    manifest = json.loads((ROOT / PROTOCOL["frozen_inputs"]["raw_manifest"]["path"]).read_text())
    if manifest["status"] != "complete" or set(manifest["datasets"]) != set(SOURCES):
        raise ValueError("Raw manifest source/status mismatch")
    for source in SOURCES:
        entry = manifest["datasets"][source]
        if len(entry["records"]) != 200 or \
                any(entry["records"][network]["source_index"] != network
                    for network in range(60, 100)):
            raise ValueError(f"Raw validation record indexing changed: {source}")
    cache_receipt = json.loads((ROOT / PROTOCOL["frozen_inputs"]["baseline_cache_receipt"]["path"]).read_text())
    if cache_receipt["files_sha256"]["validation"] != frozen["baseline_validation_cache"] or \
            cache_receipt["validation_ae_rows_sha256"] != frozen["baseline_ae_rows"] or \
            cache_receipt["validation_ae_summary_sha256"] != frozen["baseline_ae_summary"] or \
            cache_receipt["frozen_ae_sha256"] != frozen["baseline_ae_checkpoint"]:
        raise ValueError("Baseline validation receipt/hash linkage failed")
    return manifest, frozen


def validation_trajectories_only(manifest):
    """Reproduce load_dataset's graph normalization, never loading packed datasets."""
    simulations = []
    hashes = {}
    for source in SOURCES:
        hashes[source] = {}
        for network in range(60, 100):
            row = manifest["datasets"][source]["records"][network]
            path = Path(row["trajectory_path"])
            actual = sha(path)
            if actual != row["trajectory_sha256"]:
                raise ValueError(f"Raw trajectory hash changed: {source}/{network}")
            frames = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(frames, list) or len(frames) != 1500:
                raise ValueError(f"Raw trajectory length changed: {source}/{network}")
            simulation = frames[:500]
            if any(int(graph.time) != 200 * frame for frame, graph in enumerate(simulation)):
                raise ValueError(f"Raw trajectory cadence changed: {source}/{network}")
            for graph in simulation:
                graph.source_sim_id = network
            repository_data.normalize_dataset_edges(simulation, edge_multiplicity=1,
                                                    edge_vector_dim=2)
            repository_data.normalize_dataset_coordinates(simulation,
                    mode="position_normalization", pos_dim=2)
            repository_data.tag_simulation_source(simulation, source)
            if int(simulation[0].source_sim_id) != network or \
                    str(simulation[0].source_name) != source or \
                    str(simulation[0].coordinate_normalization) != "position_normalization":
                raise ValueError(f"Normalized trajectory metadata changed: {source}/{network}")
            simulations.append(simulation)
            hashes[source][str(network)] = actual
            del frames
    if len(simulations) != 80:
        raise ValueError("Validation trajectory count changed")
    return simulations, hashes


def check_identity(rows: pd.DataFrame, label: str):
    expected = {(source, network, horizon) for source in SOURCES
                for network in range(60, 100) for horizon in HORIZONS}
    actual = set(zip(rows.source, rows.trajectory_id, rows.horizon))
    if len(rows) != 240 or actual != expected:
        raise ValueError(f"Unexpected {label} validation identities")


def check_truth(rows: pd.DataFrame, baseline: pd.DataFrame):
    check_identity(rows, "candidate")
    paired = rows.merge(baseline, on=["source", "trajectory_id", "horizon"],
                        suffixes=("", "_baseline"), validate="one_to_one")
    if len(paired) != 240 or not np.array_equal(
            paired.true_valid.to_numpy(bool), paired.true_valid_baseline.to_numpy(bool)):
        raise ValueError("Ground-truth validity differs from frozen baseline")
    maximum = {}
    for field in ("true_p_ratio", "true_axial_span", "true_transverse_span"):
        current = paired[field].to_numpy(float)
        original = paired[field + "_baseline"].to_numpy(float)
        if not np.allclose(current, original, rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError(f"Ground-truth {field} differs from baseline")
        maximum[field] = float(np.nanmax(np.abs(current - original)))
    return maximum


@torch.no_grad()
def sentinel_parity(simulations, base_records, cached_by_key, baseline_rows):
    ae, norm = D.load_ae(ROOT / PROTOCOL["frozen_inputs"]["baseline_ae_checkpoint"]["path"], 2)
    ae.eval().requires_grad_(False)
    detail = {}
    tolerances = PROTOCOL["sentinel_tolerances"]
    for source in SOURCES:
        key = (source, 60)
        position = next(index for index, record in enumerate(base_records)
                        if (record["source"], record["trajectory_id"]) == key)
        sim, raw_record = simulations[position], base_records[position]
        cached = cached_by_key[key]
        cached_record = cached["record"]
        positions_diff = float((raw_record["positions"] - cached_record["positions"]).abs().max())
        h0 = L.static_reference(ae, norm, sim)
        h0_diff = float((h0 - cached_record["h0"]).abs().max())
        z = L.encode_times(ae, norm, sim, list(range(201)))
        z_diff = float((z - cached["z"][:201]).abs().max())
        current_record = dict(raw_record, h0=h0)
        recon = L.decode_many(ae, norm, current_record, z)
        old_recon = L.decode_many(ae, norm, cached_record, cached["z"][:201])
        recon_diff = float((recon - old_recon).abs().max())
        if positions_diff != 0 or h0_diff > tolerances["h0_abs"] or \
                z_diff > tolerances["z_abs"] or \
                recon_diff > tolerances["reconstructed_position_abs"]:
            raise ValueError(f"Baseline re-encoding sentinel failed: {key}")
        rows, _ = score_physical_paths([(current_record, M.physical_truth(current_record),
                                         M.physical_xy(current_record, recon))], HORIZONS)
        reference = baseline_rows[(baseline_rows.source == source) &
                                  (baseline_rows.trajectory_id == 60)]
        paired = rows.merge(reference, on=["source", "trajectory_id", "horizon"],
                            suffixes=("", "_baseline"), validate="one_to_one")
        if len(paired) != len(HORIZONS) or not np.allclose(
                paired.pred_p_ratio.to_numpy(float),
                paired.pred_p_ratio_baseline.to_numpy(float), rtol=0,
                atol=tolerances["p_ratio_abs"], equal_nan=True):
            raise ValueError(f"Baseline reconstruction p sentinel failed: {key}")
        detail[source] = {"trajectory_id": 60, "positions_max_abs": positions_diff,
                          "h0_max_abs": h0_diff, "z_max_abs": z_diff,
                          "reconstructed_position_max_abs": recon_diff,
                          "p_ratio_max_abs": float(np.nanmax(np.abs(
                              paired.pred_p_ratio.to_numpy(float) -
                              paired.pred_p_ratio_baseline.to_numpy(float))))}
    return {"normalizer_sha256": norm_sha(norm), "by_source": detail}


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if OUT.joinpath("completed.json").exists():
        raise FileExistsError("Evaluation already completed")
    manifest, frozen_hashes = verify_inputs()
    baseline_rows = pd.read_csv(ROOT / PROTOCOL["frozen_inputs"]["baseline_ae_rows"]["path"])
    baseline_summary = pd.read_csv(ROOT / PROTOCOL["frozen_inputs"]["baseline_ae_summary"]["path"])
    check_identity(baseline_rows, "baseline")
    if not all(int(row.total) == 40 for _, row in baseline_summary.iterrows()) or \
            not all(int(row.true_valid) == 40 for _, row in
                    baseline_summary[baseline_summary.horizon.eq(200)].iterrows()):
        raise ValueError("Baseline cohort or h200 ground-truth counts changed")
    cached = torch.load(ROOT / PROTOCOL["frozen_inputs"]["baseline_validation_cache"]["path"],
                        map_location="cpu", weights_only=False)
    cached_by_key = {(item["source"], int(item["trajectory_id"])): item for item in cached}
    if len(cached_by_key) != 80:
        raise ValueError("Frozen validation cache IDs changed")
    simulations, raw_trajectory_hashes = validation_trajectories_only(manifest)
    base_records = []
    for sim in simulations:
        record = M.prepare_record(sim)
        record["positions"] = record["positions"][:201]
        base_records.append(record)
    identities = [(record["source"], record["trajectory_id"]) for record in base_records]
    expected = [(source, network) for source in SOURCES for network in range(60, 100)]
    if identities != expected or set(cached_by_key) != set(expected):
        raise ValueError("Validation source/ID/order changed")
    sentinel = sentinel_parity(simulations, base_records, cached_by_key, baseline_rows)
    outcomes = {}
    for label, info in PROTOCOL["candidates"].items():
        ae, norm = D.load_ae(ROOT / info["checkpoint"], 2)
        ae.eval().requires_grad_(False)
        paths = []
        for sim, base_record in zip(simulations, base_records):
            record = dict(base_record)
            record["h0"] = L.static_reference(ae, norm, sim)
            z = L.encode_times(ae, norm, sim, list(range(201)))
            reconstructed = L.decode_many(ae, norm, record, z)
            paths.append((record, M.physical_truth(record),
                          M.physical_xy(record, reconstructed)))
        rows, summary = score_physical_paths(paths, HORIZONS)
        truth_max = check_truth(rows, baseline_rows)
        h200_eligibility = {}
        for source in SOURCES:
            item = summary[(summary.source == source) & summary.horizon.eq(200)].iloc[0]
            h200_eligibility[source] = bool(int(item.total) == 40 and
                                             int(item.true_valid) == 40 and
                                             int(item.valid) == 40 and
                                             np.isfinite(float(item.p_ratio_r2)))
        arm_out = OUT / label
        arm_out.mkdir(parents=True, exist_ok=False)
        rows.to_csv(arm_out / "per_network.csv", index=False)
        summary.to_csv(arm_out / "source_horizon_summary.csv", index=False)
        outcomes[label] = {"checkpoint_sha256": info["checkpoint_sha256"],
            "recipe_sha256": info["recipe_sha256"],
            "normalizer_sha256": norm_sha(norm),
            "selection": info["selection"],
            "train_ids_per_source": info["train_ids_per_source"],
            "coverage_confounded_vs_ae60_terminal": info["coverage_confounded_vs_ae60_terminal"],
            "per_network_sha256": sha(arm_out / "per_network.csv"),
            "source_horizon_summary_sha256": sha(arm_out / "source_horizon_summary.csv"),
            "truth_max_abs_difference_vs_frozen_baseline": truth_max,
            "h200_eligible_by_source": h200_eligibility,
            "h200_eligible_both_sources": all(h200_eligibility.values()),
            "h200": {source: json.loads(summary[(summary.source == source) &
                                                  (summary.horizon == 200)].iloc[0].to_json())
                     for source in SOURCES}}
        print("CANDIDATE_COMPLETE", label, outcomes[label]["h200"], flush=True)
    completed = {"status": "completed_evaluation_only",
        "job_id": os.environ.get("PBS_JOBID"),
        "code_manifest_sha256": sha(HERE / "manifest.json"),
        "protocol_sha256": sha(HERE / "protocol.json"),
        "frozen_inputs_sha256": frozen_hashes,
        "raw_validation_trajectory_sha256": raw_trajectory_hashes,
        "baseline_ae_summary_sha256": frozen_hashes["baseline_ae_summary"],
        "baseline_ae_h200": {source: json.loads(baseline_summary[(baseline_summary.source == source) &
                                                                    (baseline_summary.horizon == 200)].iloc[0].to_json())
                             for source in SOURCES},
        "sentinel": sentinel,
        "candidates": outcomes, "validation_ids_per_source": [60, 99],
        "response_informed_candidate_assessment": True,
        "old_20_source_models_coordinate_selected_on_ids60_79": True,
        "automatic_checkpoint_replacement_or_selection": False,
        "new_training_or_optimizer_steps": False, "final_test_used": False,
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    M.dump(OUT / "completed.json", completed)
    print("COMPLETED", OUT / "completed.json", flush=True)


if __name__ == "__main__":
    main()
