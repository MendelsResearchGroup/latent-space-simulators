"""Frozen full-frame AE/propagator evaluation on current reduced-T development IDs."""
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

import common as M
import latent as L
from graph_utils import directional_side_indices_from_box
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.dynamics.training import (LatentNormalizer, decode_latent_positions,
    encode_frame_latent, encode_reference_context, latent_step)
from lss.engineering.latent_direction import restore_ae
from thermal_metric import frame_time_ols_p_ratio

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_fullframe_reuse"
P = json.loads((CODE / "protocol.json").read_text())
HORIZONS = (100, 150, 200)
M.HORIZONS = HORIZONS


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(folder: Path, expected: str) -> None:
    assert sha(folder / "manifest.json") == expected
    for name, digest in json.loads((folder / "manifest.json").read_text()).items():
        assert sha(folder / name) == digest


def verify_inputs() -> tuple[dict, dict, dict]:
    assert sha(ROOT / P["current_data_manifest"]) == P["current_data_manifest_sha256"]
    assert sha(ROOT / P["current_split"]) == P["current_split_sha256"]
    verify_snapshot(ROOT / P["matched_frozen_code"], P["matched_code_manifest_sha256"])
    verify_snapshot(ROOT / P["base_frozen_code"], P["base_code_manifest_sha256"])
    for name, digest in P["historical_inference_sha256"].items():
        assert sha(ROOT / P["base_frozen_code"] / "src" / name) == digest
        for count in (20, 40):
            assert sha(Path(P[f"fullframe_{count}_root"]) / "snapshot/src" / name) == digest
    for count in (20, 40):
        folder = Path(P[f"fullframe_{count}_root"])
        assert sha(folder / "source_manifest.json") == P[f"fullframe_{count}_source_manifest_sha256"]
        assert sha(folder / "ae/ae.pt") == P[f"fullframe_{count}_ae_sha256"]
        assert json.loads((folder / "ae/receipt.json").read_text())["status"] == "complete"
    twenty = Path(P["fullframe_20_root"])
    assert sha(twenty / "prop/propagator.pt") == P["fullframe_20_prop_sha256"]
    assert json.loads((twenty / "prop/receipt.json").read_text())["status"] == "complete"
    for mode, path in P["baseline_prefix_paths"].items():
        assert sha(ROOT / path) == P["baseline_prefix_sha256"][mode]
        assert sha(ROOT / path.replace("per_network_prefix.csv", "per_network_frame.csv")) == P["baseline_frame_sha256"][mode]
    manifest = json.loads((ROOT / P["current_data_manifest"]).read_text())
    split = json.loads((ROOT / P["current_split"]).read_text())
    assert split["sources"] == P["sources"]
    assert split["development_ids"] == list(range(80, 120))
    assert split["reserved_final_ids_start"] == 120
    assert manifest["status"] == "complete"
    selected = {source: [{"source_index": row["source_index"],
                         "trajectory_path": row["trajectory_path"],
                         "trajectory_sha256": row["trajectory_sha256"]}
                        for row in manifest["datasets"][source]["records"]
                        if 80 <= row["source_index"] <= 119]
                for source in P["sources"]}
    assert all([row["source_index"] for row in rows] == list(range(80, 120))
               for rows in selected.values())
    source20 = json.loads((twenty / "source_manifest.json").read_text())["files"]
    source40 = json.loads((Path(P["fullframe_40_root"]) / "source_manifest.json").read_text())["files"]
    cache_receipt = {}
    for source in P["sources"]:
        entry = manifest["datasets"][source]
        measured = sha(Path(entry["cache_path"]))
        assert measured == entry["cache_sha256"]
        cache_receipt[source] = {"path": entry["cache_path"], "sha256": measured}
    # Older source manifests include training/validation raw files; the current
    # manifest names and hashes each new development raw trajectory exactly.
    for source in P["sources"]:
        for row in manifest["datasets"][source]["records"]:
            ident = row["source_index"]
            if 0 <= ident <= 39:
                assert source20[row["trajectory_path"]] == row["trajectory_sha256"]
            if ident in set(range(0, 40)) | set(range(80, 100)):
                assert source40[row["trajectory_path"]] == row["trajectory_sha256"]
    return manifest, split, {"current_data_manifest_sha256": P["current_data_manifest_sha256"],
        "current_split_sha256": P["current_split_sha256"],
        "verified_raw_hash_metadata": selected, "verified_cache_files": cache_receipt,
        "fullframe_20_source_manifest_sha256": P["fullframe_20_source_manifest_sha256"],
        "fullframe_40_source_manifest_sha256": P["fullframe_40_source_manifest_sha256"],
        "fullframe_20_ae_sha256": P["fullframe_20_ae_sha256"],
        "fullframe_20_prop_sha256": P["fullframe_20_prop_sha256"],
        "fullframe_40_ae_sha256": P["fullframe_40_ae_sha256"]}


def models():
    path20 = Path(P["fullframe_20_root"])
    path40 = Path(P["fullframe_40_root"])
    frozen20 = restore_ae(path20 / "ae/ae.pt")
    frozen40 = restore_ae(path40 / "ae/ae.pt")
    bundle = torch.load(path20 / "prop/propagator.pt", map_location="cpu", weights_only=False)
    assert bundle["ae_checkpoint_sha256"] == P["fullframe_20_ae_sha256"]
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle["dyn_state_dict"], strict=True)
    prop.eval()
    stats = LatentNormalizer.from_dict(bundle["stats"])
    return frozen20, frozen40, prop, stats


@torch.no_grad()
def parity(sim: list, frozen: dict) -> dict:
    ae, norm, params = frozen["ae"], frozen["normalizers"], frozen["params"]
    frames = [0, 1, 200]
    batch_z = L.encode_times(ae, norm, sim, frames)
    direct_z = torch.stack([encode_frame_latent(ae, sim, frame, pos_dim=2,
        node_feature_mode=params["node_feature_mode"], normalizers=norm, device="cpu")
        for frame in frames])
    z_delta = float((batch_z - direct_z).abs().max())
    h0 = L.static_reference(ae, norm, sim)
    context = encode_reference_context(ae, sim, pos_dim=2, normalizers=norm,
        device="cpu", include_temperature=False, include_source_id=False, pool_mode="mean")
    context_delta = float((h0.mean(0) - context).abs().max())
    record = M.prepare_record(sim)
    record["h0"] = h0
    batch_xy = L.decode_many(ae, norm, record, batch_z)
    direct_xy = torch.stack([decode_latent_positions(ae, [sim[0]], z, 0,
        pos_dim=2, ae_target_mode=params["ae_target_mode"], normalizers=norm, device="cpu")
        for z in batch_z])
    decode_delta = float((batch_xy - direct_xy).abs().max())
    assert z_delta < 2e-6 and context_delta < 2e-6 and decode_delta < 2e-6
    return {"latent_max_abs": z_delta, "context_max_abs": context_delta,
            "decoded_position_max_abs": decode_delta}


@torch.no_grad()
def evaluate_one(sim, record, frozen, prop=None, stats=None) -> dict:
    ae, norm = frozen["ae"], frozen["normalizers"]
    record["h0"] = L.static_reference(ae, norm, sim)
    all_z = L.encode_times(ae, norm, sim, list(range(201)))
    reconstruction = L.decode_many(ae, norm, record, all_z)
    truth = M.physical_truth(record)
    result = {"ae_reconstruction": (record, truth, M.physical_xy(record, reconstruction))}
    if prop is not None:
        assert stats is not None
        z = all_z[1]
        context = record["h0"].mean(0)
        saved = []
        for _ in range(2, 201):
            z = latent_step(prop, z, stats, context=context, loss_mode="delta")
            saved.append(z)
        decoded = L.decode_many(ae, norm, record, torch.stack(saved))
        positions = torch.cat((record["positions"][:2], decoded))
        predicted_xy = M.physical_xy(record, positions)
        predicted_xy[:2] = truth[:2]
        result["latent"] = (record, truth, predicted_xy)
    return result


def score_subset(folder: Path, mode: str, paths: list) -> None:
    """Same fixed estimator/scalar scorer as frozen M.score_paths, for 40 clean paths."""
    assert len(paths) == 40
    folder.mkdir(exist_ok=False)
    output = folder / "development"
    output.mkdir()
    positions = output / "positions"
    positions.mkdir()
    baseline = pd.read_csv(ROOT / P["baseline_prefix_paths"]["autonomous_rollout"])
    baseline = baseline.set_index(["source", "trajectory_id", "horizon"])
    frames, prefixes = [], []
    for record, truth, prediction in paths:
        assert truth.shape == prediction.shape and truth.shape[0] == 201
        source, ident = record["source"], record["trajectory_id"]
        assert 100 <= ident <= 119
        sides = directional_side_indices_from_box(record["physical_reference"], quantile=.1)
        np.savez_compressed(positions / f"{source}_{ident:03d}.npz",
                            true_xy=truth, pred_xy=prediction, frames=np.arange(201))
        def strains(pos):
            width = pos[:, sides["right"], 0].mean(1) - pos[:, sides["left"], 0].mean(1)
            height = pos[:, sides["top"], 1].mean(1) - pos[:, sides["bottom"], 1].mean(1)
            return (width-width[0])/width[0], (height-height[0])/height[0]
        tx, ty = strains(truth)
        px, py = strains(prediction)
        for frame in range(201):
            frames.append({"source": source, "trajectory_id": ident, "mode": mode,
                "frame": frame, "true_strain_x": tx[frame], "true_strain_y": ty[frame],
                "pred_strain_x": px[frame], "pred_strain_y": py[frame],
                "position_mse_physical": float(np.square(prediction[frame]-truth[frame]).mean())})
        for horizon in HORIZONS:
            true_fit = frame_time_ols_p_ratio(truth[:horizon+1], sides,
                frame_index=np.arange(horizon+1), min_frames=8, min_axial_total_strain=1e-3)
            pred_fit = frame_time_ols_p_ratio(prediction[:horizon+1], sides,
                frame_index=np.arange(horizon+1), min_frames=8, min_axial_total_strain=1e-3)
            base = baseline.loc[(source, ident, horizon)]
            assert bool(true_fit["valid"]) == bool(base["true_valid"])
            assert np.isclose(float(true_fit["p_ratio"]), float(base["true_p_ratio"]),
                              atol=1e-10, rtol=0, equal_nan=True)
            prefixes.append({"source": source, "trajectory_id": ident, "mode": mode,
                "horizon": horizon, "true_p_ratio": true_fit["p_ratio"],
                "pred_p_ratio": pred_fit["p_ratio"], "true_valid": true_fit["valid"],
                "pred_valid": pred_fit["valid"],
                "true_axial_span": true_fit["slope_x"]*horizon,
                "pred_axial_span": pred_fit["slope_x"]*horizon,
                "true_transverse_span": true_fit["slope_y"]*horizon,
                "pred_transverse_span": pred_fit["slope_y"]*horizon,
                "true_valid_frames": true_fit["valid_frames"],
                "pred_valid_frames": pred_fit["valid_frames"]})
    frame_table = pd.DataFrame(frames)
    prefix_table = pd.DataFrame(prefixes)
    assert len(frame_table) == 40*201 and len(prefix_table) == 40*len(HORIZONS)
    summaries = []
    for (source, horizon), group in prefix_table.groupby(["source", "horizon"]):
        score = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        at_h = frame_table[(frame_table.source == source) & (frame_table.frame == horizon)]
        row = {"source": source, "mode": mode, "horizon": horizon,
            "p_ratio_r2": score["p_ratio_r2"], "p_ratio_mae": score["mae"],
            "valid": score["valid"], "total": score["total"],
            "true_valid": score["true_valid"], "pred_nonfinite": score["pred_nonfinite"],
            "position_mse_physical": float(at_h.position_mse_physical.mean())}
        for component in ("axial", "transverse"):
            a = group[f"true_{component}_span"].to_numpy(dtype=float)
            b = group[f"pred_{component}_span"].to_numpy(dtype=float)
            mask = np.isfinite(a) & np.isfinite(b)
            row[f"{component}_span_mae"] = float(np.abs(a[mask]-b[mask]).mean()) if mask.any() else float("nan")
            row[f"{component}_span_valid"] = int(mask.sum())
        summaries.append(row)
    frame_table.to_csv(output / "per_network_frame.csv", index=False)
    prefix_table.to_csv(output / "per_network_prefix.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "source_horizon_summary.csv", index=False)


def summarize_cached_subset(input_prefix: Path, input_frames: Path, output: Path, mode: str) -> None:
    source = pd.read_csv(input_prefix)
    assert set(source.horizon) >= set(HORIZONS)
    subset = source[source.trajectory_id.between(100, 119) & source.horizon.isin(HORIZONS)].copy()
    assert len(subset) == 40*len(HORIZONS)
    baseline = pd.read_csv(ROOT / P["baseline_prefix_paths"]["autonomous_rollout"])
    truth = baseline[baseline.trajectory_id.between(100,119) & baseline.horizon.isin(HORIZONS)]
    aligned = subset.merge(truth[["source","trajectory_id","horizon","true_p_ratio","true_valid"]],
        on=["source","trajectory_id","horizon"],suffixes=("","_baseline"),validate="one_to_one")
    assert len(aligned) == len(subset)
    assert np.allclose(aligned.true_p_ratio, aligned.true_p_ratio_baseline,
                       atol=1e-10, rtol=0, equal_nan=True)
    assert (aligned.true_valid == aligned.true_valid_baseline).all()
    output.mkdir(parents=True, exist_ok=False)
    subset.to_csv(output / "per_network_prefix.csv", index=False)
    all_frames = pd.read_csv(input_frames)
    frames = all_frames[all_frames.trajectory_id.between(100,119) &
                        all_frames.frame.isin(HORIZONS)].copy()
    assert len(frames) == 40*len(HORIZONS)
    frames.to_csv(output / "per_network_frame.csv", index=False)
    rows = []
    for (source_name,horizon), group in subset.groupby(["source","horizon"]):
        score = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        at_h = frames[(frames.source == source_name) & (frames.frame == horizon)]
        row = {"source":source_name,"mode":mode,"horizon":horizon,
            "p_ratio_r2":score["p_ratio_r2"],"p_ratio_mae":score["mae"],
            "valid":score["valid"],"total":score["total"],
            "true_valid":score["true_valid"],"pred_nonfinite":score["pred_nonfinite"],
            "position_mse_physical":float(at_h.position_mse_physical.mean())}
        for component in ("axial", "transverse"):
            a = group[f"true_{component}_span"].to_numpy(dtype=float)
            b = group[f"pred_{component}_span"].to_numpy(dtype=float)
            pair = np.isfinite(a) & np.isfinite(b)
            row[f"{component}_span_mae"] = float(np.abs(a[pair]-b[pair]).mean()) if pair.any() else float("nan")
            row[f"{component}_span_valid"] = int(pair.sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "source_horizon_summary.csv",index=False)


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest, split, receipt = verify_inputs()
    frozen20, frozen40, prop, stats = models()
    OUT.mkdir(parents=True, exist_ok=True)
    M.dump(OUT / "input_receipt.json", receipt)
    M.dump(OUT / "recipe.json", {"job_id": os.environ.get("PBS_JOBID"),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "source_manifest_sha256": {str(k): P[f"fullframe_{k}_source_manifest_sha256"] for k in (20,40)},
        "model_seed": 123, "cohorts": P["cohorts"], "horizons": HORIZONS,
        "historical_rollout_seed": "observed_z0", "this_rollout_seed": "observed_z1",
        "response_training_or_selection": False, "final_test_used": False})
    paths20 = {"ae_reconstruction": [], "latent": []}
    paths40 = []
    checks = {}
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        if not checks:
            checks["fullframe20"] = parity(sim, frozen20)
            checks["fullframe40"] = parity(sim, frozen40)
            M.dump(OUT / "compatibility_check.json", checks)
        p20 = evaluate_one(sim, record, frozen20, prop, stats)
        for mode in paths20:
            paths20[mode].append(p20[mode])
        if record["trajectory_id"] >= 100:
            paths40.append(evaluate_one(sim, record, frozen40)["ae_reconstruction"])
        print(record["source"],record["trajectory_id"],flush=True)
    assert len(paths20["latent"]) == 80 and len(paths40) == 40
    M.assert_baseline_truth_parity(paths20["latent"])
    M.assert_baseline_truth_parity(paths40)
    for mode, paths in paths20.items():
        folder = OUT / "fullframe20" / mode
        folder.parent.mkdir(exist_ok=True)
        M.score_paths(folder, mode, paths)
        summarize_cached_subset(folder / "development/per_network_prefix.csv",
                                folder / "development/per_network_frame.csv",
                                OUT / "matched100_119" / "fullframe20" / mode, mode)
    folder40 = OUT / "fullframe40" / "ae_reconstruction"
    folder40.parent.mkdir(exist_ok=True)
    score_subset(folder40, "ae_reconstruction", paths40)
    summarize_cached_subset(folder40 / "development/per_network_prefix.csv",
                            folder40 / "development/per_network_frame.csv",
                            OUT / "matched100_119" / "fullframe40" / "ae_reconstruction",
                            "ae_reconstruction")
    for mode, input_path in P["baseline_prefix_paths"].items():
        summarize_cached_subset(ROOT / input_path,
                                ROOT / input_path.replace("per_network_prefix.csv", "per_network_frame.csv"),
                                OUT / "matched100_119" / "current_baseline" / mode, mode)
    M.dump(OUT / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "model_seed":123,"fullframe20_ids":list(range(80,120)),
        "fullframe40_clean_ids":list(range(100,120)),
        "horizons":HORIZONS,"modes":{"fullframe20":["ae_reconstruction","latent"],
        "fullframe40":["ae_reconstruction"]},"final_test_used":False,
        "wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
