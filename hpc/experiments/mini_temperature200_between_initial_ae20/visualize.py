"""Render all frozen AE20 between-original outcomes after final collection."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import IDS, MODEL_SRC, OUT, PRIOR, ROOT, read, require, sha

sys.path.insert(0, str(MODEL_SRC))
from lss.plotting import PAPER_COLORS, apply_editorial_style
from lss.engineering.early_path_metrics import nonaffine_motion

OLD_VISUALIZE = ROOT / "hpc/experiments/mini_temperature200_between_initial_direction/visualize.py"
spec = importlib.util.spec_from_file_location("ae1_between_visual_geometry", OLD_VISUALIZE)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

FIG = OUT / "visualizations"
DIRECTIONS = ("pc1_positive_p", "full_ols_positive_p", "single_coordinate_positive_p")
LABELS = {"pc1_positive_p": "Higher-p PC1",
          "full_ols_positive_p": "Higher-p full OLS",
          "single_coordinate_positive_p": "Higher-p single z₀"}


def arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def check_sources() -> tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    protocol = read(OUT / "protocol.json")
    calibration = read(OUT / "calibration.json")
    frozen = read(OUT / "frozen_designs.json")
    summary = read(OUT / "summary.json")
    require(protocol["cohort"]["ordered_ids"] == list(IDS) and
            protocol["calibration"]["direction_ids"] == list(DIRECTIONS) and
            calibration["protocol_sha256"] == sha(OUT / "protocol.json") and
            frozen["protocol_sha256"] == sha(OUT / "protocol.json") and
            frozen["calibration_sha256"] == sha(OUT / "calibration.json") and
            summary["frozen_designs_sha256"] == sha(OUT / "frozen_designs.json") and
            summary["physical_results_sha256"] == sha(OUT / "physical_results.csv") and
            summary["paired_results_sha256"] == sha(OUT / "paired_results.csv"),
            "Frozen AE20 source or collection hash mismatch")
    require(summary["logical_conditions_total"] == 150 and
            summary["pairs_total"] == 72 and len(frozen["designs"]) == 144,
            "AE20 logical matrix incomplete")
    physical = pd.read_csv(OUT / "physical_results.csv")
    paired = pd.read_csv(OUT / "paired_results.csv")
    latent = pd.read_csv(OUT / "calibration_rows.csv")
    require(len(physical) == 150 and len(paired) == 72 and len(latent) == 80 and
            sha(OUT / "calibration_rows.csv") == calibration["calibration_rows_sha256"],
            "Collected AE20 rows incomplete")
    require(set(latent.trajectory_id) == set(range(40, 120)) and
            set(paired.direction_id) == set(DIRECTIONS),
            "Calibration/exposed identity changed")
    return protocol, calibration, frozen, physical, paired, latent


def latent_figure(calibration: dict, latent: pd.DataFrame, manifest: dict) -> Path:
    z = latent[["z0", "z1"]].to_numpy(float)
    p = latent.original_physical_p_fit_80_100.to_numpy(float)
    calibration_mask = latent.split.eq("calibration").to_numpy()
    exposed_mask = latent.split.eq("exposed").to_numpy()
    require(calibration_mask.sum() == 40 and exposed_mask.sum() == 40,
            "AE20 calibration/exposed latent count changed")
    middle = list(IDS)
    low = [100, 119, 86, 98, 106, 90]
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    vmin, vmax = float(np.min(p)), float(np.max(p))
    scattered = ax.scatter(z[calibration_mask, 0], z[calibration_mask, 1],
                           c=p[calibration_mask], cmap="coolwarm", vmin=vmin, vmax=vmax,
                           s=39, edgecolor="white", linewidth=.4, label="Calibration 40–79", zorder=2)
    ax.scatter(z[exposed_mask, 0], z[exposed_mask, 1], c=p[exposed_mask],
               cmap="coolwarm", vmin=vmin, vmax=vmax, s=33, marker="o", alpha=.7,
               edgecolor="white", linewidth=.35, label="Exposed 80–119", zorder=2)
    for index in middle:
        row = latent.loc[latent.trajectory_id.eq(index)].iloc[0]
        point = (float(row.z0), float(row.z1))
        ax.scatter(*point, s=100, facecolors="none", edgecolors=PAPER_COLORS["ink"],
                   linewidth=1.45, zorder=4)
        ax.annotate(str(index), point, xytext=(5, 5), textcoords="offset points",
                    fontsize=9, color=PAPER_COLORS["ink"], fontweight="bold")
    # Small open diamonds distinguish the separate six-network lowest-p gradient cohort.
    low_rows = latent.loc[latent.trajectory_id.isin(low)]
    ax.scatter(low_rows.z0, low_rows.z1, s=45, marker="D", facecolors="none",
               edgecolors=PAPER_COLORS["purple"], linewidth=1.1,
               label="Lowest-p audit originals", zorder=3)
    center = z[calibration_mask].mean(axis=0)
    span = float(np.linalg.norm(z.max(axis=0) - z.min(axis=0)))
    colors = (PAPER_COLORS["red"], PAPER_COLORS["green"], PAPER_COLORS["purple"])
    offsets = ((7, 5), (7, -12), (7, 12))
    direction_records = {}
    tips = []
    for name, color, offset in zip(DIRECTIONS, colors, offsets):
        entry = calibration["directions"][name]
        u = np.asarray(entry["unit"], dtype=float)
        tip = center + .28 * span * u
        tips.append(tip)
        ax.annotate("", xy=tip, xytext=center,
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.4}, zorder=5)
        score = entry["calibration_score"]
        ax.annotate(f"{LABELS[name]} (r={score['pearson_r']:.3f})", tip,
                    xytext=offset, textcoords="offset points",
                    fontsize=9, color=color, fontweight="bold")
        direction_records[name] = {"unit": u.tolist(),
                                   "calibration_pearson_r": score["pearson_r"],
                                   "calibration_r2": score["r2"],
                                   "calibration_valid": score["valid"],
                                   "calibration_total": score["total"]}
    plotted = np.vstack((z, tips))
    padding = .07 * np.ptp(plotted, axis=0)
    ax.set(xlabel="Initial latent z₀", ylabel="Initial latent z₁",
           xlim=(plotted[:, 0].min()-padding[0], plotted[:, 0].max()+padding[0]),
           ylim=(plotted[:, 1].min()-padding[1], plotted[:, 1].max()+padding[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)
    ax.legend(loc="best", frameon=False, fontsize=8)
    cb = fig.colorbar(scattered, ax=ax, fraction=.043, pad=.025)
    cb.set_label("Original physical p · fitted frames 80–100")
    fig.suptitle("Frozen AE20 initial latent and calibration directions",
                 x=.08, y=.985, ha="left", fontsize=16)
    fig.text(.08, .035,
             "Arrows point toward higher fitted p association on calibration originals. "
             "They are response-calibrated readouts, not physical trajectories or autonomous forecasts.",
             fontsize=9)
    fig.subplots_adjust(left=.10, right=.88, top=.93, bottom=.11)
    path = FIG / "initial_latent_three_directions.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    manifest["latent_map"] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                              "directions": direction_records,
                              "labeled_middle_ids": middle, "marked_lowest_p_ids": low}
    return path


def paired_figure(paired: pd.DataFrame, latent: pd.DataFrame,
                  direction: str, manifest: dict) -> Path:
    subset_all = paired.loc[paired.direction_id.eq(direction)]
    require(len(subset_all) == 24, f"Paired direction incomplete: {direction}")
    values = subset_all[["delta_p_high", "delta_p_low"]].to_numpy(float)
    finite = np.isfinite(values)
    extent = max(float(np.max(np.abs(values[finite]))) * 1.12, 1e-6) if finite.any() else 1e-6
    original_p = dict(zip(latent.trajectory_id, latent.original_physical_p_fit_80_100))
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), sharex=True, sharey=True)
    counts = {}
    for row, count in enumerate((4, 8)):
        for column, amplitude in enumerate(("0.02", "0.10")):
            ax = axes[row, column]
            subset = subset_all.loc[subset_all.edge_count.eq(count) &
                                    np.isclose(pd.to_numeric(subset_all.amplitude), float(amplitude))]
            require(len(subset) == 6 and set(subset.trajectory_id) == set(IDS),
                    f"Paired panel incomplete: {direction}/{count}/{amplitude}")
            by_id = {int(item.trajectory_id): item for item in subset.itertuples()}
            ax.axvline(0, color=PAPER_COLORS["slate"], lw=1)
            both = opposite = valid = 0
            for y, index in enumerate(IDS):
                item = by_id[index]
                if bool(item.physical_pair_valid):
                    high, low = float(item.delta_p_high), float(item.delta_p_low)
                    require(np.isfinite(high) and np.isfinite(low),
                            f"Valid pair has nonfinite p: {direction}/{index}")
                    valid += 1
                    both += high > 0 and low < 0
                    opposite += high * low < 0
                    ax.plot([low, high], [y, y], color=PAPER_COLORS["light"], lw=1.8, zorder=1)
                    ax.scatter(high, y, color=PAPER_COLORS["red"], marker="o", s=45, zorder=3)
                    ax.scatter(low, y, color=PAPER_COLORS["purple"], marker="D", s=39, zorder=3)
                else:
                    ax.scatter(0, y, color=PAPER_COLORS["slate"], marker="x", s=55, zorder=3)
                    ax.annotate("failed pair", (0, y), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=7, color=PAPER_COLORS["slate"])
            ax.set_title(f"Top {count} · budget {amplitude} × median K · both correct {both}/{valid} · opposite {opposite}/{valid}",
                         loc="left", fontsize=9.3)
            ax.set_yticks(range(6), [f"ID {index}  p₀={original_p[index]:+.3f}" for index in IDS])
            ax.set_ylim(5.5, -.5)
            ax.set_xlim(-extent, extent)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
            ax.grid(axis="x", alpha=.25)
            counts[f"top{count}_{amplitude}"] = {"valid": valid, "total": 6,
                                                  "both_expected_signs": both,
                                                  "opposite_p_signs": opposite}
    for ax in axes[-1]:
        ax.set_xlabel("Measured physical Δp relative to original", labelpad=12)
    fig.suptitle(f"Every paired physical response · {LABELS[direction]}",
                 x=.06, y=.975, ha="left", fontsize=16)
    fig.text(.06, .929,
             "Orange circles: higher-p target; purple diamonds: lower-p target. "
             "Paired edits; p fitted over frames 80–100. Zero = baseline; × = failed pair.",
             fontsize=9.5)
    fig.subplots_adjust(left=.18, right=.98, top=.87, bottom=.10, wspace=.22, hspace=.35)
    path = FIG / f"paired_physical_delta_p_{direction}_all24.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    manifest["paired_p"][direction] = {"path": str(path.relative_to(ROOT)),
                                       "sha256": sha(path), "panel_counts": counts,
                                       "shared_axis_half_range": extent}
    return path


def trajectory_path(design: dict) -> Path:
    reused = design.get("reused_prior")
    if reused is not None:
        path = Path(reused["trajectory_path"])
        require(sha(path) == reused["trajectory_sha256"],
                f"Reused trajectory changed: {design['design_id']}")
        return path
    return OUT / "runs" / design["physical_run_id"] / "trajectory.npz"


def motion_info(index: int, protocol: dict, frozen: dict,
                physical: pd.DataFrame) -> dict:
    source = protocol["inputs"][str(index)]
    reference_path = Path(source["reference"]["path"])
    require(sha(reference_path) == source["reference"]["sha256"],
            f"Original reference changed: {index}")
    reference = arrays(reference_path)
    designs = [row for row in frozen["designs"] if row["trajectory_id"] == index and
               row["direction_id"] == "single_coordinate_positive_p" and
               row["edge_count"] == 4 and row["amplitude"] == "0.10"]
    require(len(designs) == 2 and {row["orientation"] for row in designs} == {"high", "low"},
            f"Single-z0 motion designs incomplete: {index}")
    design_by_orientation = {row["orientation"]: row for row in designs}
    selected = {tuple(sorted(change["pair"])) for change in design_by_orientation["high"]["changes"]}
    require(len(selected) == 4 and selected ==
            {tuple(sorted(change["pair"])) for change in design_by_orientation["low"]["changes"]},
            f"High/low selected spring mismatch: {index}")
    original_network = source["original"]["original_network"]
    require(sha(Path(original_network["path"])) == original_network["sha256"],
            f"Original spring network changed: {index}")
    pairs = old.read_bonds(Path(original_network["path"]))
    by_id = {row.design_id: row for row in physical.loc[physical.trajectory_id.eq(index)].itertuples()}
    baseline = source["baseline"]
    base_id = baseline["design_id"]
    base_row = by_id[base_id]
    require(bool(base_row.physical_valid) and
            sha(Path(baseline["trajectory_path"])) == baseline["trajectory_sha256"],
            f"Baseline trajectory invalid: {index}")
    base = arrays(Path(baseline["trajectory_path"]))
    data = {"baseline": base}
    provenance = {"baseline": {"trajectory_sha256": sha(Path(baseline["trajectory_path"])),
                               "result_sha256": baseline["result_sha256"]}}
    for orientation, design in design_by_orientation.items():
        row = by_id[design["design_id"]]
        if not bool(row.physical_valid):
            data[orientation] = None
            provenance[orientation] = {"status": str(row.status), "result_sha256": str(row.result_sha256)}
            continue
        path = trajectory_path(design)
        require(sha(path) == row.trajectory_sha256,
                f"Edited physical trajectory changed: {design['design_id']}")
        data[orientation] = arrays(path)
        provenance[orientation] = {"trajectory_sha256": sha(path),
                                   "result_sha256": str(row.result_sha256)}
    original = nonaffine_motion(reference["positions"], reference["boxes"],
                                reference["positions"][0])[100]
    base_motion = nonaffine_motion(base["positions"], base["boxes"],
                                   reference["positions"][0])[100]
    extra = {}
    p = {"baseline": float(base_row.p_boundary_fit_80_100)}
    for orientation, design in design_by_orientation.items():
        if data[orientation] is None:
            continue
        extra[orientation] = (nonaffine_motion(data[orientation]["positions"],
                                               data[orientation]["boxes"],
                                               reference["positions"][0])[100] - base_motion)
        p[orientation] = float(by_id[design["design_id"]].p_boundary_fit_80_100)
    return {"index": index, "pairs": pairs, "selected": selected,
            "pos": base["positions"][100], "box": base["boxes"][100],
            "original": original, "extra": extra, "p": p,
            "provenance": provenance, "reference_sha256": sha(reference_path),
            "original_network_sha256": original_network["sha256"]}


def motion_figure(protocol: dict, frozen: dict, physical: pd.DataFrame,
                  manifest: dict) -> Path:
    infos = [motion_info(index, protocol, frozen, physical) for index in IDS]
    fig, axes = plt.subplots(6, 3, figsize=(14.5, 24.5))
    records = []
    for row, info in enumerate(infos):
        length = min(info["box"][1] - info["box"][0], info["box"][3] - info["box"][2])
        original_norm = np.percentile(np.linalg.norm(info["original"], axis=1), 95)
        edit_norms = [np.linalg.norm(value, axis=1) for value in info["extra"].values()]
        require(original_norm > 0, f"Zero original physical arrows: {info['index']}")
        original_scale = .07 * length / original_norm
        edit_scale = (.07 * length / np.percentile(np.concatenate(edit_norms), 95)) if edit_norms else None
        old.draw_network(axes[row, 0], info, info["original"], PAPER_COLORS["blue"],
                         original_scale, f"ID {info['index']} · original motion",
                         f"p₀ = {info['p']['baseline']:+.6f}\narrows ×{original_scale:.2g}")
        for column, orientation, color in ((1, "high", PAPER_COLORS["red"]),
                                           (2, "low", PAPER_COLORS["purple"])):
            ax = axes[row, column]
            if orientation in info["extra"]:
                p = info["p"][orientation]
                target = "Higher-p target" if orientation == "high" else "Lower-p target"
                old.draw_network(ax, info, info["extra"][orientation], color,
                                 edit_scale, f"{target} · extra motion",
                                 f"p = {p:+.6f}   Δp = {p-info['p']['baseline']:+.6f}\narrows ×{edit_scale:.2g}")
            else:
                ax.text(.5, .5, "Physical run failed", transform=ax.transAxes,
                        ha="center", va="center", color=PAPER_COLORS["slate"])
                ax.set_xticks([]); ax.set_yticks([])
    
        records.append({"trajectory_id": info["index"],
                        "selected_pairs": [list(pair) for pair in sorted(info["selected"])],
                        "reference_sha256": info["reference_sha256"],
                        "original_network_sha256": info["original_network_sha256"],
                        "physical": info["provenance"], "p": info["p"],
                        "original_arrow_magnification": original_scale,
                        "shared_high_low_arrow_magnification": edit_scale})
    fig.suptitle("Physical frame-100 response · single-z₀ top-four large edits",
                 x=.035, y=.995, ha="left", fontsize=17)
    fig.text(.035, .980,
             "Original nonaffine motion (blue); edited extra motion relative to same-network baseline "
             "(orange/purple). Gold = selected springs. Large budget, a = 0.10.", fontsize=10)
    fig.subplots_adjust(left=.035, right=.985, top=.967, bottom=.055,
                        wspace=.08, hspace=.43)
    fig.text(.035, .022,
             "p uses fixed original sides and frame-80–100 strain fits. High/low extra arrows share "
             "one magnification per row; original arrows use their printed scale. All six originals shown.",
             fontsize=9)
    path = FIG / "physical_motion_single_coordinate_top4_large.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    manifest["motion_single_coordinate_top4_large"] = {
        "path": str(path.relative_to(ROOT)), "sha256": sha(path),
        "frame": 100, "records": records}
    return path


def main() -> None:
    protocol, calibration, frozen, physical, paired, latent = check_sources()
    FIG.mkdir(exist_ok=True)
    apply_editorial_style()
    manifest = {"script_sha256": sha(Path(__file__)),
                "prior_geometry_visualizer_sha256": sha(OLD_VISUALIZE),
                "protocol_sha256": sha(OUT / "protocol.json"),
                "calibration_sha256": sha(OUT / "calibration.json"),
                "calibration_rows_sha256": sha(OUT / "calibration_rows.csv"),
                "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
                "summary_sha256": sha(OUT / "summary.json"),
                "physical_results_sha256": sha(OUT / "physical_results.csv"),
                "paired_results_sha256": sha(OUT / "paired_results.csv"),
                "ordered_network_ids": list(IDS),
                "claim_boundary": "Measured physical responses for frozen response-calibrated edits on exposed originals; no autonomous position forecast or held-out reliability claim.",
                "paired_p": {}}
    figures = [latent_figure(calibration, latent, manifest)]
    figures += [paired_figure(paired, latent, direction, manifest) for direction in DIRECTIONS]
    figures.append(motion_figure(protocol, frozen, physical, manifest))
    manifest_path = FIG / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                        allow_nan=False) + "\n")
    print(json.dumps({"figures": [str(path) for path in figures],
                      "manifest_sha256": sha(manifest_path)}))


if __name__ == "__main__":
    main()
