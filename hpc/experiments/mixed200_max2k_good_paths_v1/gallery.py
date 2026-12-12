"""Validation-only, post-hoc raw-latent gallery from frozen transfer checkpoints."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import resource
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import export as X

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_max2k_good_paths_v1"
BASE = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
TRACE = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1/code_v1"
P = json.loads((CODE / "protocol.json").read_text())
F = X.F


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen() -> None:
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Own frozen file changed: {name}")
    expected = {
        "attention_s123_per_network": BASE / "attention_s123/per_network.csv",
        "ae_reconstruction_per_network": BASE / "ae_reconstruction/per_network.csv",
        "frozen_transfer_code_manifest": BASE / "code_v1/manifest.json",
        "frozen_trace_export_code_manifest": TRACE / "manifest.json",
        "aggregation_recovery_receipt": BASE / "aggregation_recovery/recovery_receipt.json",
    }
    for key, path in expected.items():
        if sha(path) != P["source_artifact_sha256"][key]:
            raise ValueError(f"Frozen input changed: {key}")
    if Path(X.__file__).resolve() != TRACE / "export.py":
        raise ValueError("Wrong frozen trace exporter imported")
    if sha(ROOT / P["editorial_style_source"]) != P["editorial_style_sha256"]:
        raise ValueError("Editorial plotting source changed")
    X.verify_code_manifests()


def passing_selection() -> pd.DataFrame:
    table = pd.read_csv(BASE / "attention_s123/per_network.csv")
    rows = table.loc[table.horizon.eq(200)].copy()
    required = {(source, ident) for source in P["sources"] for ident in range(60, 100)}
    keys = list(zip(rows.source, rows.trajectory_id))
    if len(rows) != 80 or len(set(keys)) != 80 or set(keys) != required or \
            not rows["seed"].eq(123).all() or not rows["mode"].eq("attention_s123").all():
        raise ValueError("Frozen validation h200 cohort identity changed")
    rows["absolute_p_error"] = (rows.pred_p_ratio - rows.true_p_ratio).abs()
    valid = rows.true_valid.astype(bool) & rows.pred_valid.astype(bool) & \
            rows.complete_201_finite_prediction.astype(bool)
    passing = rows.loc[valid & rows.absolute_p_error.le(
        P["display_filter_max_absolute_p_error"])].copy()
    for source in P["sources"]:
        actual = sorted(passing.loc[passing.source.eq(source), "trajectory_id"].astype(int).tolist())
        if actual != P["expected_passing_ids"][source]:
            raise ValueError(f"Post-hoc response-passing IDs changed: {source}/{actual}")
    passing = passing[["source", "trajectory_id", "temperature_K", "thermal_seed",
                       "source_chunk", "trajectory_sha256", "true_p_ratio",
                       "pred_p_ratio", "absolute_p_error"]]
    return passing.sort_values(["source", "trajectory_id"]).reset_index(drop=True)


def physical_parity(mode: str, paths: list[tuple], selection: pd.DataFrame) -> float:
    scored, _ = F.E.score_physical_paths(paths, (200,))
    reference = pd.read_csv(BASE / mode / "per_network.csv")
    expected = reference.loc[reference.horizon.eq(200)].merge(
        selection[["source", "trajectory_id"]], on=["source", "trajectory_id"],
        validate="one_to_one")
    paired = scored.merge(expected, on=["source", "trajectory_id", "horizon"],
                          suffixes=("", "_saved"), validate="one_to_one")
    if len(scored) != len(expected) or len(paired) != len(selection):
        raise ValueError(f"Physical parity cohort changed: {mode}")
    for field in ("true_valid", "pred_valid"):
        if not np.array_equal(paired[field].to_numpy(bool), paired[field + "_saved"].to_numpy(bool)):
            raise ValueError(f"Physical validity differs: {mode}/{field}")
    maximum = 0.0
    for field in ("true_p_ratio", "pred_p_ratio", "true_axial_span", "pred_axial_span",
                  "true_transverse_span", "pred_transverse_span"):
        current = paired[field].to_numpy(float)
        saved = paired[field + "_saved"].to_numpy(float)
        if not np.array_equal(np.isnan(current), np.isnan(saved)):
            raise ValueError(f"Physical finite mask differs: {mode}/{field}")
        difference = np.abs(current - saved)
        finite = difference[np.isfinite(difference)]
        if len(finite):
            maximum = max(maximum, float(finite.max()))
    if maximum > P["physical_parity_absolute_tolerance"]:
        raise ValueError(f"Physical parity exceeds tolerance: {mode}/{maximum}")
    return maximum


def editorial():
    path = ROOT / P["editorial_style_source"]
    spec = importlib.util.spec_from_file_location("frozen_gallery_editorial", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.apply_editorial_style("light")
    return module.PAPER_COLORS


def figure(paths: pd.DataFrame, ranked: pd.DataFrame, selection: pd.DataFrame) -> list[dict]:
    colors = editorial()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.3), constrained_layout=False)
    chosen = []
    for row_index, source in enumerate(P["sources"]):
        nearest = ranked.loc[ranked.source.eq(source)].nsmallest(
            P["display_count_per_source"], ["normalized_raw_path_rmse", "trajectory_id"])
        if len(nearest) != 3:
            raise ValueError(f"Not three display paths: {source}")
        for col_index, rank in enumerate(nearest.itertuples()):
            ax = axes[row_index, col_index]
            path = paths.loc[paths.source.eq(source) &
                             paths.trajectory_id.eq(rank.trajectory_id)].sort_values("frame")
            if len(path) != 201 or path.frame.tolist() != list(range(201)):
                raise ValueError(f"Incomplete display path: {source}/{rank.trajectory_id}")
            meta = selection.loc[selection.source.eq(source) &
                                 selection.trajectory_id.eq(rank.trajectory_id)].iloc[0]
            truth = path[["gt_z0", "gt_z1"]].to_numpy(float)
            auto = path[["auto_z0", "auto_z1"]].to_numpy(float)
            ax.plot(truth[:, 0], truth[:, 1], color=colors["blue"], lw=1.9,
                    label="Encoded truth" if row_index == col_index == 0 else None)
            ax.plot(auto[:, 0], auto[:, 1], color=colors["orange"], lw=1.7,
                    label="Autonomous" if row_index == col_index == 0 else None)
            ax.scatter([truth[2, 0]], [truth[2, 1]], marker="D", s=34,
                       facecolor=colors["ink"], edgecolor="white", linewidth=.5, zorder=5,
                       label="Observed frame 2" if row_index == col_index == 0 else None)
            ax.scatter([truth[-1, 0]], [truth[-1, 1]], marker="s", s=40,
                       facecolor=colors["blue"], edgecolor="white", linewidth=.5, zorder=5)
            ax.scatter([auto[-1, 0]], [auto[-1, 1]], marker="s", s=40,
                       facecolor=colors["orange"], edgecolor="white", linewidth=.5, zorder=5,
                       label="Final frame 200" if row_index == col_index == 0 else None)
            family = "Node" if source == "node_mixed" else "Stiffness"
            ax.set_title(f"{family} {rank.trajectory_id} · {meta.temperature_K:g} K",
                         fontsize=11, loc="left", pad=7)
            ax.text(.02, .98, f"p true {meta.true_p_ratio:.3f} · predicted {meta.pred_p_ratio:.3f}\n"
                    f"raw path nRMSE {rank.normalized_raw_path_rmse:.3f}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                    color=colors["ink"])
            ax.set_xlabel("Raw latent z₀")
            ax.set_ylabel("Raw latent z₁")
            ax.set_aspect("equal", adjustable="datalim")
            ax.margins(.12)
            ax.tick_params(labelsize=8)
            chosen.append({"source": source, "trajectory_id": int(rank.trajectory_id),
                           "temperature_K": float(meta.temperature_K),
                           "true_p_ratio": float(meta.true_p_ratio),
                           "pred_p_ratio": float(meta.pred_p_ratio),
                           "normalized_raw_path_rmse": float(rank.normalized_raw_path_rmse)})
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5, .945),
               fontsize=9, frameon=False)
    fig.suptitle("Frozen 2D latent paths · post-hoc closest passing examples", y=.995, fontsize=15)
    fig.text(.5, .035, "Passing h200 response error ≤0.05: node 10/40, stiffness 13/40. "
             "Shown: three lowest raw path nRMSE in each family; not representative cohort accuracy.",
             ha="center", fontsize=9, color=colors["ink"])
    fig.subplots_adjust(left=.08, right=.98, bottom=.12, top=.88, wspace=.32, hspace=.36)
    fig.savefig(OUT / "gallery.png", dpi=220)
    plt.close(fig)
    return chosen


@torch.no_grad()
def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if any((OUT / name).exists() for name in P["outputs"]):
        raise FileExistsError("Good-path gallery already has numerical output")
    verify_frozen()
    selection = passing_selection()
    old = F.verify_inputs()
    minimal, metadata = F.selected_manifests(old, 60, 99)
    ae, norm, stats, props, epochs = F.models()
    if epochs[123] != 6:
        raise ValueError("Frozen selected attention seed-123 epoch changed")
    model = props[123]
    traces, ranks, ae_paths, rollout_paths, raw_hashes = [], [], [], [], {}
    for entry in selection.itertuples():
        source, ident = entry.source, int(entry.trajectory_id)
        meta = metadata[(source, ident)]
        if float(entry.temperature_K) != float(meta["temperature_K"]) or \
                entry.trajectory_sha256 != meta["trajectory_sha256"]:
            raise ValueError(f"Selected source metadata changed: {source}/{ident}")
        sim, raw_hashes[f"{source}/{ident}"] = X.load_one(source, ident, minimal)
        records, ae_one = F.prepare_validation([sim], ae, norm)
        item = records[0]
        path = X.raw_rollout(model, item, stats)
        physical = F.R.rollout_paths(model, records, stats, ae, norm)
        if len(physical) != 1:
            raise ValueError(f"Not one frozen physical rollout: {source}/{ident}")
        decoded = F.E.L.decode_many(ae, norm, item["record"], path[3:])
        positions = torch.cat((item["record"]["positions"][:3], decoded), dim=0)
        manual = F.E.M.physical_xy(item["record"], positions)
        manual[:3] = physical[0][1][:3]
        if not np.array_equal(manual, physical[0][2]):
            raise ValueError(f"Raw latent decode differs from frozen rollout: {source}/{ident}")
        ae_paths.extend(ae_one)
        rollout_paths.extend(physical)
        truth = item["z"].numpy()
        auto = path.numpy()
        numerator = float(np.sqrt(np.mean(np.sum((auto[3:201] - truth[3:201]) ** 2, axis=1))))
        denominator = float(np.sqrt(np.mean(np.sum((truth[3:201] - truth[2]) ** 2, axis=1))))
        if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"Invalid raw path normalization: {source}/{ident}")
        ranks.append({"source": source, "trajectory_id": ident,
                      "temperature_K": float(entry.temperature_K),
                      "raw_temporal_rmse": numerator, "gt_from_frame2_rms": denominator,
                      "normalized_raw_path_rmse": numerator / denominator})
        for frame in range(201):
            traces.append({"source": source, "trajectory_id": ident,
                           "temperature_K": float(entry.temperature_K), "frame": frame,
                           "gt_z0": float(truth[frame, 0]), "gt_z1": float(truth[frame, 1]),
                           "auto_z0": float(auto[frame, 0]), "auto_z1": float(auto[frame, 1])})
        print(f"EXPORTED {source}/{ident} T={entry.temperature_K:g} K", flush=True)
    parity = {"attention_s123": physical_parity("attention_s123", rollout_paths, selection),
              "ae_reconstruction": physical_parity("ae_reconstruction", ae_paths, selection)}
    ranked = pd.DataFrame(ranks).sort_values(
        ["source", "normalized_raw_path_rmse", "trajectory_id"]).reset_index(drop=True)
    ranked["rank_within_source"] = ranked.groupby("source").cumcount() + 1
    trace_table = pd.DataFrame(traces)
    if len(selection) != 23 or len(ranked) != 23 or len(trace_table) != 4623:
        raise ValueError("Gallery numerical cardinality changed")
    OUT.mkdir(parents=True, exist_ok=True)
    selection.to_csv(OUT / "selection.csv", index=False)
    ranked.to_csv(OUT / "ranked_paths.csv", index=False)
    trace_table.to_csv(OUT / "latent_paths.csv", index=False)
    chosen = figure(trace_table, ranked, selection)
    receipt = {
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selection": P["display_filter"], "ranking": P["display_rank"],
        "passing_counts_by_source": {source: int(selection.source.eq(source).sum())
                                     for source in P["sources"]},
        "rows": len(trace_table), "selected_networks": len(selection), "displayed": chosen,
        "physical_h200_parity_max_absolute_difference": parity,
        "future_z_poison_bit_identical": True,
        "raw_trajectory_sha256": raw_hashes,
        "source_artifact_sha256": P["source_artifact_sha256"],
        "frozen_input_sha256": {key: value["sha256"] for key, value in F.P["frozen_inputs"].items()},
        "new_manifest_sha256": {key: value["sha256"] for key, value in F.P["new_manifests"].items()},
        "selected_checkpoint_epoch_seed123": epochs[123],
        "latent_units": "Raw frozen AE z0/z1; no alignment, rotation, scaling or smoothing",
        "observed_frames": [0, 1, 2], "autonomous_frames": [3, 200],
        "output_sha256": {name: sha(OUT / name) for name in P["outputs"] if name != "receipt.json"},
        "protocol_sha256": sha(CODE / "protocol.json"),
        "runner_sha256": sha(CODE / "gallery.py"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": time.monotonic() - started,
        "training_or_checkpoint_selection": False, "final_test_used": False,
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "rows": len(trace_table), "parity": parity,
                      "chosen": chosen}), flush=True)


if __name__ == "__main__":
    main()
