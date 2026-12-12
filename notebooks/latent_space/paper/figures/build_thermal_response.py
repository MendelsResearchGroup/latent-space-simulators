"""Render paper figures from frozen max-2K validation artifacts only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes

OUT = Path(__file__).resolve().parent
DATA = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1/analysis"
TRACE = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1"
SOURCES = ("node_mixed", "stiffness_mixed")
MODES = ("ae_reconstruction", "attention_s123", "attention_s456")
LABEL = {"ae_reconstruction": "AE reconstruction", "attention_s123": "Rollout · seed 123", "attention_s456": "Rollout · seed 456"}
COLOR = {"ae_reconstruction": PAPER_COLORS["blue"], "attention_s123": PAPER_COLORS["orange"], "attention_s456": PAPER_COLORS["purple"]}
MARKER = {"ae_reconstruction": "o", "attention_s123": "^", "attention_s456": "s"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    receipt = json.loads((DATA / "completed.json").read_text())
    assert receipt["status"] == "completed"
    rows = pd.read_csv(DATA / "per_network_ensemble.csv")
    summary = pd.read_csv(DATA / "source_horizon_summary.csv")
    assert len(rows) == 2 * 40 * 3 * 3
    assert set(rows.source) == set(SOURCES) and set(rows["mode"]) == set(MODES)
    assert set(rows.trajectory_id) == set(range(60, 100))
    assert set(rows.horizon) == {100, 150, 200}
    assert rows.replica_count.eq(3).all() and rows.all_three_complete.all()
    apply_editorial_style("light")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), constrained_layout=True)
    for column, source in enumerate(SOURCES):
        name = "Node optimized" if source == "node_mixed" else "Stiffness optimized"
        ax = axes[column]
        chosen = rows.loc[rows.source.eq(source) & rows.horizon.eq(200)]
        vals = pd.concat((chosen.true_p_ratio, chosen.pred_p_ratio))
        low, high = np.nanquantile(vals, [0.01, 0.99])
        margin = max((high - low) * .08, .03)
        ax.plot([low-margin, high+margin], [low-margin, high+margin], color=PAPER_COLORS["light"], lw=1, zorder=0)
        for mode in MODES:
            part = chosen.loc[chosen["mode"].eq(mode) & chosen.true_valid & chosen.pred_valid]
            score = summary.loc[summary.source.eq(source) & summary.horizon.eq(200) & summary["mode"].eq(mode)].iloc[0]
            assert len(part) == int(score.ensemble_valid) == 40
            ax.scatter(part.true_p_ratio, part.pred_p_ratio, s=27, marker=MARKER[mode],
                       facecolors="none" if mode == "ae_reconstruction" else COLOR[mode],
                       edgecolors=COLOR[mode], linewidths=.85, alpha=.72,
                       label=f"{LABEL[mode]}  $R^2$={score.ensemble_r2:.2f} (40/40)")
        ax.set(xlim=(low-margin, high+margin), ylim=(low-margin, high+margin),
               xlabel="Measured $p$", ylabel="Predicted $p$",
               title=f"{'a' if column == 0 else 'b'}  {name} · frame 200")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left", fontsize=7.5, handletextpad=.45)
        style_axes(ax)
    save(fig, "thermal_response")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), constrained_layout=True)
    for column, source in enumerate(SOURCES):
        name = "Node optimized" if source == "node_mixed" else "Stiffness optimized"
        ax = axes[column]
        for mode in MODES:
            part = summary.loc[summary.source.eq(source) & summary["mode"].eq(mode)].sort_values("horizon")
            assert len(part) == 3
            ax.plot(part.horizon, part.ensemble_r2, marker=MARKER[mode], color=COLOR[mode],
                    label=LABEL[mode], lw=1.8, ms=5)
        ax.set(xlabel="Forecast horizon · frames", ylabel="Physical $p$-ratio $R^2$",
               xticks=[100, 150, 200], title=f"{'a' if column == 0 else 'b'}  {name} · response by horizon")
        if source == "stiffness_mixed":
            ax.text(.97, .03, "At 100: AE 38/40; rollouts 39/40\nAll other points: 40/40",
                    transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom", color=PAPER_COLORS["slate"])
        if source == "node_mixed":
            ax.legend(loc="best", fontsize=7.5)
        style_axes(ax)
    save(fig, "thermal_response_horizons")

    # Raw latent traces exist for one original thermal realization only. Choose
    # one ID per source by median absolute *three-run* seed-123 p error among
    # the six metadata-selected cached IDs, never by visual appearance.
    trace_receipt = json.loads((TRACE / "receipt.json").read_text())
    selected_path, paths_path = TRACE / "selection.csv", TRACE / "latent_paths.csv"
    assert trace_receipt["selection_sha256"] == sha(selected_path)
    assert trace_receipt["latent_paths_sha256"] == sha(paths_path)
    selection, paths = pd.read_csv(selected_path), pd.read_csv(paths_path)
    assert len(selection) == 12 and len(paths) == 12 * 201
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.65), constrained_layout=True)
    chosen_ids = {}
    for col, source in enumerate(SOURCES):
        candidates = set(selection.loc[selection.source.eq(source), "trajectory_id"])
        score_rows = rows.loc[rows.source.eq(source) & rows.horizon.eq(200)
                              & rows["mode"].eq("attention_s123") & rows.trajectory_id.isin(candidates)].copy()
        assert len(score_rows) == 6 and score_rows.true_valid.all() and score_rows.pred_valid.all()
        score_rows["absolute_error"] = (score_rows.pred_p_ratio - score_rows.true_p_ratio).abs()
        score_rows = score_rows.sort_values(["absolute_error", "trajectory_id"])
        ident = int(score_rows.iloc[2].trajectory_id)  # lower median of six
        chosen_ids[source] = ident
        path = paths.loc[paths.source.eq(source) & paths.trajectory_id.eq(ident)].sort_values("frame")
        assert path.frame.tolist() == list(range(201))
        temp = float(path.temperature_K.iloc[0])
        for row_idx, dim in enumerate((0, 1)):
            ax = axes[row_idx, col]
            ax.plot(path.frame, path[f"gt_z{dim}"], color=PAPER_COLORS["blue"], lw=1.55,
                    label="Encoded ground truth")
            ax.plot(path.frame, path[f"auto_z{dim}"], color=PAPER_COLORS["orange"], lw=1.55,
                    label="Autonomous · seed 123")
            ax.axvspan(0, 2, color=PAPER_COLORS["light"], alpha=.25, linewidth=0)
            ax.set(xlabel="Frame" if row_idx == 1 else "", ylabel=f"Raw $z_{dim}$",
                   title=(f"{'Node-mixed' if col == 0 else 'Stiffness-mixed'} · ID {ident} · {temp:g} K" if row_idx == 0 else ""))
            style_axes(ax)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Raw latent trajectories · original thermal realization only", fontsize=13.5, y=1.02)
    fig.text(.5, -.02, "Each example is the lower-median absolute frame-200 p error among six pre-existing metadata-selected traces per source. These traces are single-realization illustrations; the three-run response comparison is in the main figure.",
             ha="center", va="top", fontsize=8, wrap=True)
    save(fig, "thermal_latent_traces")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.5), constrained_layout=True)
    for ax, source in zip(axes, SOURCES):
        ident = chosen_ids[source]
        path = paths.loc[paths.source.eq(source) & paths.trajectory_id.eq(ident)].sort_values("frame")
        temperature = float(path.temperature_K.iloc[0])
        for prefix, color, label in (("gt", PAPER_COLORS["blue"], "Encoded ground truth"),
                                     ("auto", PAPER_COLORS["orange"], "Autonomous · seed 123")):
            x, y = path[f"{prefix}_z0"].to_numpy(), path[f"{prefix}_z1"].to_numpy()
            ax.plot(x, y, color=color, lw=1.65, alpha=.92, label=label)
            ax.scatter(x[2], y[2], color=color, marker="o", s=35, edgecolor="white", linewidth=.5, zorder=4)
            ax.scatter(x[-1], y[-1], color=color, marker="s", s=45, edgecolor="white", linewidth=.5, zorder=4)
            ax.annotate("", xy=(x[110], y[110]), xytext=(x[95], y[95]),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 11})
        ax.set(xlabel="Raw $z_0$", ylabel="Raw $z_1$",
               title=f"{'a' if source == SOURCES[0] else 'b'}  {'Node optimized' if source == SOURCES[0] else 'Stiffness optimized'} · ID {ident} · {temperature:g} K")
        style_axes(ax)
    axes[0].legend(loc="best", fontsize=8)
    save(fig, "thermal_latent_paths")
    (OUT / "thermal_response_provenance.json").write_text(json.dumps({
        "validation_only": True, "ids_inclusive": [60, 99], "three_thermal_seed_bases": [904297, 104729, 224737],
        "model_seeds": [123, 456], "horizons": [100, 150, 200],
        "parity_source_sha256": sha(DATA / "per_network_ensemble.csv"),
        "horizon_source_sha256": sha(DATA / "source_horizon_summary.csv"),
        "main_figure": "thermal_response.pdf",
        "supplementary_horizon_figure": "thermal_response_horizons.pdf",
        "trace_source_sha256": sha(paths_path), "trace_selection_sha256": sha(selected_path),
        "trace_ids": chosen_ids, "trace_selection_rule": "Lower median of six cached metadata-selected IDs per source by absolute three-run frame-200 seed-123 p error; traces themselves are original-r0 only.",
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
