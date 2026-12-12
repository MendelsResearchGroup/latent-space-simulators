#!/usr/bin/env python3
"""Render fixed, paper-facing figures from frozen development artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from lss.plotting import apply_editorial_style


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "notebooks/results"
OUTPUT = ROOT / "notebooks/latent_space/paper/figures"
COLORS = ("#2B6E8D", "#BE6940", "#8073A7")
SOURCE_LABELS = {"node_low": "Node-optimized", "stiffness_low": "Stiffness-optimized"}
AXIS_LABELS = {"dz0": r"$\Delta z_0$", "dz1": r"$\Delta z_1$"}
EXPRESSION = {
    ("node_low", "dz0"): r"$\varepsilon_y - 0.440\,\varepsilon_x$",
    ("node_low", "dz1"): r"$\varepsilon_y + 0.163\,\varepsilon_x$",
    ("stiffness_low", "dz0"): r"$\varepsilon_y - 1.455\,\varepsilon_x$",
    ("stiffness_low", "dz1"): r"$\varepsilon_y + 0.154\,\varepsilon_x$",
}


def save(figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def exposure_control() -> None:
    evaluation = RESULTS / "one_traj_motion_origin_200_v1/evaluation"
    summary = json.loads((evaluation / "summary.json").read_text())
    rows = pd.DataFrame(summary["response_calibrated_readout_by_seed"])
    initial = pd.read_csv(evaluation / "initial_rows.csv")
    arms = ("frame0_only", "short", "full")
    labels = ("Frame 0", "Frames 0–1", "Frames 0–499")
    seed = 456  # user-selected display checkpoint; other seeds stay in the supplement
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
    exposure, scatter = axes
    for source, color, marker in zip(SOURCE_LABELS, COLORS, ("o", "s")):
        group = rows.loc[rows.source.eq(source) & rows.seed.eq(seed)].set_index("arm")
        if set(arms) - set(group.index):
            raise ValueError(f"Missing matched readout row for {source}, seed {seed}")
        if not all(int(group.loc[arm, "valid"]) == 40 and int(group.loc[arm, "total"]) == 40 for arm in arms):
            raise ValueError("Unexpected matched readout validity")
        exposure.plot(range(3), [float(group.loc[arm, "r2"]) for arm in arms],
                      color=color, marker=marker, linewidth=1.8, markersize=5.5,
                      label=SOURCE_LABELS[source])

        heldout = initial.loc[initial.source.eq(source) & initial.seed.eq(seed)
                              & initial.arm.eq("full") & initial.network_id.between(80, 119)]
        if len(heldout) != 40 or set(heldout.network_id) != set(range(80, 120)):
            raise ValueError(f"Missing full-trained held-out coordinates for {source}, seed {seed}")
        values = heldout[["z0", "final_endpoint_p_ratio"]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite initial response scatter for {source}, seed {seed}")
        scatter.scatter(values[:, 0], values[:, 1], s=25, color=color, marker=marker,
                        alpha=.78, edgecolors="white", linewidths=.35)

    exposure.axhline(0, color="#777777", linewidth=.8, zorder=0)
    exposure.set_xticks(range(3), labels)
    exposure.set_xlim(-.15, 2.15)
    exposure.set_ylim(-.27, 1.04)
    exposure.grid(axis="y", alpha=.16)
    exposure.set_xlabel("Training-frame exposure")
    exposure.set_ylabel(r"Held-out calibrated readout $R^2$")
    exposure.legend(frameon=False, loc="lower right", fontsize=8)
    scatter.axhline(0, color="#777777", linewidth=.8, zorder=0)
    scatter.grid(alpha=.14)
    scatter.set_xlabel(r"Raw initial coordinate $z_0(0)$")
    scatter.set_ylabel(r"Final endpoint $p$-ratio")
    figure.suptitle("Initial response association", fontsize=12, weight="semibold")
    for label, axis in zip("ab", axes):
        axis.text(.02, .98, label, transform=axis.transAxes, va="top", ha="left",
                  fontsize=11, weight="semibold")
    save(figure, "exposure_control")


def initial_ordering() -> None:
    base = RESULTS / "mini_temperature200_lowt_one"
    initial = pd.read_csv(base / "seed456/initial_latents.csv")
    markers = pd.read_csv(base / "training_markers_seed456.csv")
    if set(initial.seed) != {456} or set(markers.seed) != {456}:
        raise ValueError("Unexpected initial-coordinate checkpoint")
    if set(initial.source) != set(SOURCE_LABELS) or set(markers.source) != set(SOURCE_LABELS):
        raise ValueError("Unexpected initial-coordinate sources")

    figure, axis = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
    for source, color, marker, expected_r in zip(
        SOURCE_LABELS, COLORS, ("o", "^"), (-.9614233385, -.9130224735)
    ):
        heldout = initial.loc[initial.source.eq(source)]
        training = markers.loc[markers.source.eq(source)]
        if (len(heldout) != 80 or set(heldout.trajectory_id) != set(range(40, 120))
                or len(training) != 1 or int(training.iloc[0].trajectory_id) != 0):
            raise ValueError(f"Unexpected initial-coordinate cohort for {source}")
        values = heldout[["z0", "final_endpoint_p_ratio"]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite initial coordinates or response for {source}")
        correlation = float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])
        if not np.isclose(correlation, expected_r, atol=1e-9, rtol=0):
            raise ValueError(f"Initial-coordinate correlation mismatch for {source}: {correlation}")
        axis.scatter(values[:, 0], values[:, 1], s=27, marker=marker, color=color,
                     alpha=.76, edgecolors="white", linewidths=.35,
                     label=f"{SOURCE_LABELS[source]} ($r={correlation:.2f}$; 80/80)")
        axis.scatter(training.initial_z0, training.training_p_ratio, s=175, marker="*",
                     color=color, edgecolors="#292929", linewidths=.85, zorder=5)

    axis.scatter([], [], s=120, marker="*", color="#777777", edgecolors="#292929",
                 linewidths=.7, label="Training network")
    axis.axhline(0, color="#777777", linewidth=.8, zorder=0)
    axis.grid(alpha=.14)
    axis.set_xlabel(r"Raw initial coordinate $z_0(0)$")
    axis.set_ylabel(r"Final endpoint $p$-ratio")
    axis.set_title("Initial coordinates and physical response", fontsize=12, weight="semibold")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14),
                ncol=3, fontsize=8, columnspacing=1.3)
    save(figure, "initial_ordering")


def shape_inputs():
    base = RESULTS / "narrative03_200md"
    provenance = json.loads((base / "ae40_strain_shapes/provenance.json").read_text())
    summary = json.loads((base / "ae40_strain_shapes/summary.json").read_text())
    latent = pd.read_csv(base / "physical_to_latent_20_vs_40/latent40.csv")
    physical = pd.read_csv(base / "orthogonal_rotation/curves.csv")
    physical = physical.loc[physical.model.eq("orthogonal") & physical.cohort.eq("heldout40")].copy()
    physical["ex"] = (physical.plus_true - physical.minus_true) / 2
    physical["ey"] = (physical.plus_true + physical.minus_true) / 2
    if provenance["calibration_ids"] != [60, 79] or provenance["evaluation_ids"] != [80, 119]:
        raise ValueError("Unexpected AE40 shape cohort")
    coefficients = {(row["family"], row["axis"]): np.asarray(row["direction_ex_ey"], dtype=float)
                    for row in summary["rows"] if row["method"] == "calibration_best"}
    return provenance, latent, physical, coefficients


def shape_panels(bend: bool) -> None:
    provenance, latent, physical, coefficients = shape_inputs()
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 5.55), sharex=True, layout="constrained")
    for row, source in enumerate(SOURCE_LABELS):
        ids = provenance["selected_five"][source][:3]  # first three predeclared IDs, no score selection
        for column, coordinate in enumerate(("dz0", "dz1")):
            axis = axes[row, column]
            direction = coefficients[source, coordinate]
            for color, network in zip(COLORS, ids):
                z = latent.loc[latent.source.eq(source) & latent.trajectory_id.eq(network)].sort_values("frame")
                p = physical.loc[physical.family.eq(source) & physical.trajectory_id.eq(network)].sort_values("frame")
                z = z.loc[z.frame.between(0, 20)]
                p = p.loc[p.frame.between(0, 20)]
                if list(z.frame) != list(range(21)) or list(p.frame) != list(range(21)):
                    raise ValueError(f"Missing shape path {source} ID{network}")
                raw = z[coordinate].to_numpy(float)
                q = direction[0] * p.ex.to_numpy(float) + direction[1] * p.ey.to_numpy(float)
                for curve in (raw, q):
                    threshold = max(1e-10, .05 * float(np.max(np.abs(curve))))
                    if not np.isfinite(curve).all() or abs(curve[-1]) <= threshold:
                        raise ValueError(f"Unstable fixed example {source} ID{network} {coordinate}")
                raw = (raw - raw[0]) / (raw[-1] - raw[0])
                q = (q - q[0]) / (q[-1] - q[0])
                if bend:
                    chord = np.linspace(0, 1, 21)
                    raw, q = raw - chord, q - chord
                axis.plot(range(21), raw, color=color, linewidth=1.6, label=f"ID {network} latent")
                axis.plot(range(21), q, color=color, linewidth=1.3, linestyle="--", alpha=.8,
                          label=f"ID {network} strain mixture")
            source_short = "Node" if source == "node_low" else "Stiffness"
            axis.set_title(f"{source_short}: {AXIS_LABELS[coordinate]} vs. {EXPRESSION[source, coordinate]}", fontsize=9.2)
            axis.text(.02, .98, "abcd"[2 * row + column], transform=axis.transAxes,
                      va="top", ha="left", fontsize=10, weight="semibold")
            axis.axhline(0, color="#777777", linewidth=.7, zorder=0)
            axis.grid(alpha=.14)
            if row == 1:
                axis.set_xlabel("Frame")
            if column == 0:
                axis.set_ylabel("Residual" if bend else "Normalized change")
            if column == 1:
                axis.legend(handles=[Line2D([0], [0], color=color, lw=2, label=f"ID {network}")
                                     for color, network in zip(COLORS, ids)], frameon=False,
                            fontsize=7, loc="best")
    figure.suptitle("Early strain mixtures" if not bend else "Early bend residuals", fontsize=12, weight="semibold")
    save(figure, "physical_bends" if bend else "physical_shapes")


def main() -> None:
    apply_editorial_style("light")
    initial_ordering()
    exposure_control()
    shape_panels(False)
    shape_panels(True)


if __name__ == "__main__":
    main()
