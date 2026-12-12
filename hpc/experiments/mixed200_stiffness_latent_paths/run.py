"""Frozen 2D latent-path diagnosis on stiffness development networks."""
from __future__ import annotations

import hashlib
import importlib.util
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
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_stiffness_latent_paths"
P = json.loads((CODE / "protocol.json").read_text())
SOURCE = P["source"]
HORIZONS = (100, 150, 200)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported("stiffness_frozen_dimension", ROOT / "notebooks/results/mixed200_reduced_latent_dimension_followup/code_v1/run.py")
R = imported("stiffness_frozen_full200", ROOT / "notebooks/results/mixed200_reduced_full_rollout/code_v1/run.py")


def verify_inputs():
    for label in ("frozen_ae", "frozen_prop", "data_manifest", "split"):
        assert sha(ROOT / P[label]) == P[label + "_sha256"], label
    for label in ("reference_ae", "reference_rollout"):
        assert sha(ROOT / P[label] / "source_horizon_summary.csv") == P[label + "_summary_sha256"]
    manifest = json.loads((ROOT / P["data_manifest"]).read_text())
    split = json.loads((ROOT / P["split"]).read_text())
    assert manifest["status"] == "complete"
    assert split["development_ids"] == list(range(80, 120))
    assert split["validation_ids"] == list(range(60, 80))
    assert split["reserved_final_ids_start"] == 120
    entry = manifest["datasets"][SOURCE]
    assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
    ae, norm = D.load_ae(ROOT / P["frozen_ae"], 2)
    prop_bundle = torch.load(ROOT / P["frozen_prop"], map_location="cpu", weights_only=False)
    assert prop_bundle["selection_rule"] == "predeclared_terminal"
    assert prop_bundle["optimizer_steps"] == 36840
    stats = prop_bundle["stats"]
    assert stats["fit_networks"] == 40 and stats["fit_start_range"] == [1, 491]
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(prop_bundle["model_state_dict"], strict=True)
    prop.eval().requires_grad_(False)
    return manifest, ae, norm, prop, stats


def compare_reference(mode: str, paths):
    reference = ROOT / P["reference_ae" if mode == "ae_reconstruction" else "reference_rollout"]
    maximum = 0.0
    for record, truth, prediction in paths:
        ref = np.load(reference / "positions" / f"{SOURCE}_{record['trajectory_id']:03d}.npz")
        maximum = max(maximum, float(np.max(np.abs(truth - ref["true_xy"]))),
                      float(np.max(np.abs(prediction - ref["pred_xy"]))))
    assert maximum <= 2e-6, (mode, maximum)
    new = pd.read_csv(OUT / mode / "development/source_horizon_summary.csv")
    old = pd.read_csv(reference / "source_horizon_summary.csv")
    old = old[(old.source == SOURCE) & old.horizon.isin(HORIZONS)]
    new = new[(new.source == SOURCE) & new.horizon.isin(HORIZONS)]
    assert len(old) == len(new) == 3
    for column in ("p_ratio_r2", "p_ratio_mae", "valid", "total", "axial_span_mae", "transverse_span_mae"):
        assert np.allclose(new[column], old[column], atol=1e-8, rtol=0), (mode, column)
    return maximum


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest, ae, norm, prop, stats = verify_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    latent_dir = OUT / "latent_paths"
    latent_dir.mkdir(exist_ok=False)
    paths = {"ae_reconstruction": [], "latent": []}
    rows = []
    split = {"sources": [SOURCE], "development_ids": list(range(80, 120))}
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        assert record["source"] == SOURCE and 80 <= record["trajectory_id"] <= 119
        record["h0"] = L.static_reference(ae, norm, sim)
        context = record["h0"].mean(0)
        z_gt = L.encode_times(ae, norm, sim, list(range(201)))
        assert z_gt.shape == (201, 2) and bool(torch.isfinite(z_gt).all())
        z_teacher = R.step(prop, stats, z_gt[1:200], context.expand(199, -1))
        z_persist = z_gt[1:200]
        z_auto = [z_gt[0], z_gt[1]]
        for frame in range(2, 201):
            z_auto.append(R.step(prop, stats, z_auto[-1][None], context[None])[0])
        z_auto = torch.stack(z_auto)
        assert z_auto.shape == z_gt.shape and bool(torch.isfinite(z_auto).all())
        np.savez_compressed(latent_dir / f"{SOURCE}_{record['trajectory_id']:03d}.npz",
                            frames=np.arange(201), z_gt=z_gt.numpy(), z_auto=z_auto.numpy(),
                            z_teacher=z_teacher.numpy(), z_persist=z_persist.numpy(),
                            dz_std=stats["dz_std"].numpy(), dz_mean=stats["dz_mean"].numpy())
        actual_increment = z_gt[2:201] - z_gt[1:200]
        teacher_increment = z_teacher - z_gt[1:200]
        for frame in range(2, 201):
            i = frame - 2
            diff_teacher = z_teacher[i] - z_gt[frame]
            diff_persist = z_persist[i] - z_gt[frame]
            diff_auto = z_auto[frame] - z_gt[frame]
            rows.append({"source": SOURCE, "trajectory_id": record["trajectory_id"], "frame": frame,
                         "teacher_raw_l2": float(torch.linalg.vector_norm(diff_teacher)),
                         "persist_raw_l2": float(torch.linalg.vector_norm(diff_persist)),
                         "auto_raw_l2": float(torch.linalg.vector_norm(diff_auto)),
                         "teacher_std_l2": float(torch.linalg.vector_norm(diff_teacher / stats["dz_std"])),
                         "persist_std_l2": float(torch.linalg.vector_norm(diff_persist / stats["dz_std"])),
                         "auto_std_l2": float(torch.linalg.vector_norm(diff_auto / stats["dz_std"])),
                         "teacher_dz0_bias": float(teacher_increment[i, 0] - actual_increment[i, 0]),
                         "teacher_dz1_bias": float(teacher_increment[i, 1] - actual_increment[i, 1])})
        reconstructed = L.decode_many(ae, norm, record, z_gt)
        autonomous = torch.cat((record["positions"][:2], L.decode_many(ae, norm, record, z_auto[2:])))
        truth = M.physical_truth(record)
        for mode, estimated in (("ae_reconstruction", reconstructed), ("latent", autonomous)):
            physical = M.physical_xy(record, estimated)
            if mode == "latent":
                physical[:2] = truth[:2]
            paths[mode].append((record, truth, physical))
        print("NETWORK", record["trajectory_id"], flush=True)
    assert len(rows) == 40 * 199 and all(len(v) == 40 for v in paths.values())
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "per_network_frame_latent.csv", index=False)
    summary_rows = []
    for frame, group in table.groupby("frame"):
        item = {"frame": frame, "networks": len(group)}
        for name in ("teacher_raw_l2", "persist_raw_l2", "auto_raw_l2",
                     "teacher_std_l2", "persist_std_l2", "auto_std_l2"):
            item[name + "_median"] = float(group[name].median())
            item[name + "_q25"] = float(group[name].quantile(.25))
            item[name + "_q75"] = float(group[name].quantile(.75))
        summary_rows.append(item)
    pd.DataFrame(summary_rows).to_csv(OUT / "cohort_frame_latent.csv", index=False)
    bias = table.groupby("trajectory_id")[["teacher_dz0_bias", "teacher_dz1_bias"]].sum().reset_index()
    bias["cumulative_bias_l2"] = np.linalg.norm(bias[["teacher_dz0_bias", "teacher_dz1_bias"]], axis=1)
    bias.to_csv(OUT / "per_network_teacher_bias.csv", index=False)
    for mode, mode_paths in paths.items():
        D.C.score_paths(OUT, mode, mode_paths, [SOURCE])
    parity = {mode: compare_reference(mode, mode_paths) for mode, mode_paths in paths.items()}
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "source": SOURCE, "development_ids": list(range(80, 120)), "frames": [0, 200],
               "teacher_pairs": len(rows), "future_gt_used_for": "oracle_diagnostic_only",
               "frozen_ae_sha256": P["frozen_ae_sha256"], "frozen_prop_sha256": P["frozen_prop_sha256"],
               "code_manifest_sha256": sha(CODE / "manifest.json"), "protocol_sha256": sha(CODE / "protocol.json"),
               "input_manifest_sha256": P["data_manifest_sha256"], "split_sha256": P["split_sha256"],
               "physical_reference_max_absolute": parity,
               "outputs_sha256": {name: sha(OUT / name) for name in ("per_network_frame_latent.csv",
                   "cohort_frame_latent.csv", "per_network_teacher_bias.csv")},
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "final_test_used": False}
    (OUT / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
