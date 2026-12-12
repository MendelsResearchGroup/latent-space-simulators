"""Prepare unchanged 60/source training and new 40/source validation caches."""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import time
from pathlib import Path

import torch

import common as M
import latent as L
from lss.dynamics.experiment import resolve_train_val_test
from raw_cache import build as build_raw_cache
from scoring import score_physical_paths

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
P = json.loads((CODE / "protocol.json").read_text())


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported("rich_prop_frozen_dimension", ROOT / P["frozen_helpers"]["dimension_run"])
C = D.C


def verify_inputs():
    for key in ("frozen_ae", "old_training_cache", "old_validation_cache",
                "old_rich_training_cache", "old_rich_statistics_cache",
                "old_rich_validation_cache", "data_manifest", "split",
                "historical_reference_propagator"):
        assert M.sha(ROOT / P[key]) == P[key + "_sha256"], key
    for key in ("dimension_run", "count_run", "prop_run", "matched_common", "matched_latent"):
        assert M.sha(ROOT / P["frozen_helpers"][key]) == P["frozen_helpers"][key + "_sha256"]
    assert M.sha((ROOT / P["frozen_helpers"]["matched_common"]).parent / "manifest.json") == P["frozen_matched_code_manifest_sha256"]
    assert M.sha(ROOT / "notebooks/results/mixed200_ae_denoise/code_v1/manifest.json") == P["frozen_base_code_manifest_sha256"]
    old = json.loads((ROOT / P["data_manifest"]).read_text())
    assert old["status"] == "complete"
    for source in P["sources"]:
        assert M.sha(Path(old["datasets"][source]["cache_path"])) == old["datasets"][source]["cache_sha256"]
    return old


def validation_simulations(manifest):
    ids = list(range(60, 100))
    mixture = [{"name": source, "label": source,
                "path": manifest["datasets"][source]["cache_path"],
                "train_count": 0, "val_count": 40,
                "split_indices": {"train": [], "val": ids, "test": []}}
               for source in P["sources"]]
    spec = {"name": P["study"], "label": P["study"], "path": mixture[0]["path"],
            "dataset_name": P["study"], "source_name": P["study"],
            "coordinate_normalization": "position_normalization", "dataset_mixture": mixture}
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization",
              "edge_mode": "compact_stored"}
    train, val, test, _ = resolve_train_val_test(spec, params, split_seed=123)
    assert not train and not test and len(val) == 80
    for source in P["sources"]:
        assert [int(sim[0].source_sim_id) for sim in val if sim[0].source_name == source] == ids
    assert all(len(sim) == 500 and int(sim[-1].time) == 99800 for sim in val)
    return val


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    old_manifest = verify_inputs()
    assert not (OUT / "raw_data_manifest.json").exists() and not (OUT / "cache").exists()
    OUT.mkdir(parents=True, exist_ok=True)
    new_manifest = build_raw_cache(ROOT, old_manifest, OUT, P["sources"])
    ae, norm = D.load_ae(ROOT / P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    train = torch.load(ROOT / P["old_rich_training_cache"], map_location="cpu", weights_only=False)
    stats = torch.load(ROOT / P["old_rich_statistics_cache"], map_location="cpu", weights_only=False)
    old_val = torch.load(ROOT / P["old_rich_validation_cache"], map_location="cpu", weights_only=False)
    assert len(train) == 120 and len(old_val) == 40 and stats["fit_networks"] == 120
    old_by_key = {(r["source"], r["trajectory_id"]): r for r in old_val}
    assert len(old_by_key) == 40
    val, ae_paths = [], []
    max_old_position_difference = max_old_latent_difference = 0.0
    for sim in validation_simulations(new_manifest):
        source, trajectory_id = str(sim[0].source_name), int(sim[0].source_sim_id)
        record = M.prepare_record(sim)
        record["positions"] = record["positions"][:201]
        if trajectory_id < 80:
            old = old_by_key[(source, trajectory_id)]
            difference = float((record["positions"] - old["record"]["positions"]).abs().max())
            max_old_position_difference = max(max_old_position_difference, difference)
            assert difference == 0
            h0 = L.static_reference(ae, norm, sim)
            assert torch.allclose(h0, old["record"]["h0"], rtol=0, atol=2e-6)
            z = old["z"]
            difference = float((L.encode_times(ae, norm, sim, [0, 1, 2]) - z[:3]).abs().max())
            max_old_latent_difference = max(max_old_latent_difference, difference)
            assert difference <= 2e-6
        else:
            h0 = L.static_reference(ae, norm, sim)
            z = L.encode_times(ae, norm, sim, list(range(500))).detach()
        assert z.shape == (500, 2) and h0.ndim == 2 and h0.shape[1] == 16
        record["h0"] = h0
        val.append({"source": source, "trajectory_id": trajectory_id,
                    "z": z, "context": h0.mean(0), "record": record})
        truth = M.physical_truth(record)
        recon = L.decode_many(ae, norm, record, z[:201])
        ae_paths.append((record, truth, M.physical_xy(record, recon)))
    assert len(val) == len(ae_paths) == 80
    for source in P["sources"]:
        assert [r["trajectory_id"] for r in val if r["source"] == source] == list(range(60, 100))
    ae_rows, ae_summary = score_physical_paths(ae_paths, (100, 150, 200))
    gt = ae_summary[ae_summary.horizon.eq(200)]
    counts = {str(row.source): int(row.true_valid) for _, row in gt.iterrows()}
    assert counts == {source: 40 for source in P["sources"]}, counts
    cache = OUT / "cache"
    cache.mkdir()
    torch.save(train, cache / "training.pt")
    torch.save(val, cache / "validation.pt")
    torch.save(stats, cache / "statistics.pt")
    ae_rows.to_csv(OUT / "validation_ae_per_network.csv", index=False)
    ae_summary.to_csv(OUT / "validation_ae_source_horizon_summary.csv", index=False)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "old_rich_input_sha256": {key: P[key + "_sha256"] for key in
            ("old_rich_training_cache", "old_rich_statistics_cache", "old_rich_validation_cache")},
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "protocol_sha256": M.sha(CODE / "protocol.json"),
        "frozen_matched_code_manifest_sha256": P["frozen_matched_code_manifest_sha256"],
        "frozen_base_code_manifest_sha256": P["frozen_base_code_manifest_sha256"],
        "raw_manifest_sha256": M.sha(OUT / "raw_data_manifest.json"),
        "files_sha256": {name: M.sha(cache / f"{name}.pt") for name in
                         ("training", "validation", "statistics")},
        "train_networks": 120, "validation_networks": 80,
        "training_ids": [0, 59], "validation_ids": [60, 99],
        "train_frames_encoded": [0, 499], "validation_frames_encoded": [0, 499],
        "max_old_prefix_position_difference": max_old_position_difference,
        "max_old_seed_latent_difference": max_old_latent_difference,
        "validation_gt_h200_valid_per_source": counts,
        "validation_ae_rows_sha256": M.sha(OUT / "validation_ae_per_network.csv"),
        "validation_ae_summary_sha256": M.sha(OUT / "validation_ae_source_horizon_summary.csv"),
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "final_test_response_used": False}
    M.dump(cache / "receipt.json", receipt)
    print("PREPARATION_COMPLETE", receipt["wall_seconds"], receipt["peak_rss_kib"], flush=True)


if __name__ == "__main__":
    main()
