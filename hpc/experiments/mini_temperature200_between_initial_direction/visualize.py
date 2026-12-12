"""Render the declared AE1 initial-direction study without changing its results."""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_between_initial_direction"
FIG = OUT / "visualizations"
PRIOR = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort"
sys.path.insert(0, str(PRIOR / "code_snapshot/src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style
from lss.engineering.early_path_metrics import boundary_p, nonaffine_motion
from lss.engineering.latent_direction import encode_with_k, grouped_springs, restore_ae
from lss.engineering.local_path_model import geometry_simulation_from_physical


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def condition(designs: list[dict], index: int, count: int, amplitude: float,
              direction: str) -> dict:
    rows = [row for row in designs if row["trajectory_id"] == index and
            row["edge_count"] == count and row["direction"] == direction and
            row["amplitude_median_k"] == amplitude]
    require(len(rows) == 1, f"Condition identity changed: {index}/{count}/{amplitude}/{direction}")
    return rows[0]


def archived_early_p(analysis: dict) -> dict[int, float]:
    path = ROOT / "notebooks/results/mini_temperature200_frames500/joint_low/test/per_network.csv"
    require(sha(path) == analysis["source_sha256"]["archived_true_boundary_strains"],
            "Archived response source changed")
    table = pd.read_csv(path, usecols=["mode", "source", "source_validation_index", "frame",
                                       "true_boundary_strain_x", "true_boundary_strain_y"])
    table = table.loc[table["mode"].eq("ae_reconstruction") &
                      table["source"].eq("stiffness_low")]
    response = {}
    for index, group in table.groupby("source_validation_index"):
        fit = group.loc[group.frame.between(80, 100)].sort_values("frame")
        require(np.array_equal(fit.frame.to_numpy(), np.arange(80, 101)),
                f"Archived early-p window changed: {index}")
        sx = np.polyfit(fit.frame, fit.true_boundary_strain_x, 1)[0]
        sy = np.polyfit(fit.frame, fit.true_boundary_strain_y, 1)[0]
        require(abs(sx) > 1e-12, f"Archived axial fit undefined: {index}")
        response[int(index) + 40] = float(-sy / sx)
    require(set(response) == set(range(40, 120)), "Archived early-p coverage changed")
    return response


def exact_latent_shifts(protocol: dict, designs: list[dict], ids: list[int]) -> dict:
    """Encode the actual frozen K edits at frame zero, including transverse shift."""
    torch.set_num_threads(1)
    bundle = restore_ae(protocol["model"]["checkpoint"], dtype=torch.float64)
    records = {}
    u = np.asarray(protocol["direction"]["positive_p_pc1_unit"], dtype=float)
    for index in ids:
        source = protocol["inputs"]["selected_original_sources"][str(index)]
        graph_path = Path(source["cached_graph"]["path"])
        require(sha(graph_path) == source["cached_graph"]["sha256"],
                f"Original graph changed: {index}")
        template = list(torch.load(graph_path, map_location="cpu", weights_only=False))[:101]
        reference = arrays(OUT / f"networks/{index}/reference.npz")
        original_springs = read_json(OUT / f"networks/{index}/selection.json")["original_springs"]
        kmap = {tuple(row["pair"]): row["original_k"] for row in original_springs}
        simulation = geometry_simulation_from_physical(
            template, reference["positions"][0], reference["boxes"][0],
            reference["positions"], reference["boxes"], kmap,
            source="stiffness_low", index=index)
        pairs, group_index, _ = grouped_springs(simulation)
        require(set(pairs) == set(kmap), f"Spring inventory changed: {index}")
        original_k = torch.tensor([kmap[pair] for pair in pairs], dtype=torch.float64)
        with torch.no_grad():
            z0 = encode_with_k(bundle, simulation, frame=0, group_index=group_index,
                               physical_k=original_k).detach().numpy()
        selection = read_json(OUT / f"networks/{index}/selection.json")
        require(np.max(np.abs(z0 - selection["z0_original"])) < 1e-9,
                f"Original latent changed: {index}")
        shifts = {}
        for count in (4, 8):
            for direction in ("high", "low"):
                design = condition(designs, index, count, .10, direction)
                edited_k = original_k.clone()
                for change in design["changes"]:
                    edited_k[pairs.index(tuple(change["pair"]))] = change["new_k"]
                with torch.no_grad():
                    z1 = encode_with_k(bundle, simulation, frame=0,
                                       group_index=group_index,
                                       physical_k=edited_k).detach().numpy()
                delta = z1 - z0
                require(abs(float(delta @ u) - design["actual_finite_positive_pc1_shift"]) < 1e-9,
                        f"Saved finite PC1 shift changed: {design['design_id']}")
                shifts[f"top{count}_{direction}"] = delta.tolist()
        records[index] = {"z0": z0.tolist(), "shifts": shifts}
    return records


def latent_figure(protocol: dict, analysis: dict, designs: list[dict], ids: list[int],
                  manifest: dict) -> Path:
    latents_path = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/initial_latents.csv"
    require(sha(latents_path) == analysis["source_sha256"]["ae_initial_latents"],
            "Frozen latent table changed")
    table = pd.read_csv(latents_path)
    table = table.loc[table.source.eq("stiffness_low")].sort_values("trajectory_id")
    require(np.array_equal(table.trajectory_id.to_numpy(), np.arange(40, 120)),
            "Initial latent coverage changed")
    p = archived_early_p(analysis)
    z = table[["z0", "z1"]].to_numpy(dtype=float)
    cal = table.trajectory_id.to_numpy() < 80
    shifts = exact_latent_shifts(protocol, designs, ids)
    for index in ids:
        row = table.loc[table.trajectory_id.eq(index)].iloc[0]
        require(np.max(np.abs(shifts[index]["z0"] - row[["z0", "z1"]].to_numpy(dtype=float))) < 2e-5,
                f"Saved initial latent differs from geometry encoding: {index}")
    fig = plt.figure(figsize=(16.5, 11.0))
    layout = fig.add_gridspec(3, 4, left=.06, right=.96, top=.87, bottom=.13,
                             wspace=.50, hspace=.47)
    ax = fig.add_subplot(layout[:, :2])
    color = np.asarray([p[int(i)] for i in table.trajectory_id])
    ax.scatter(z[~cal, 0], z[~cal, 1], s=19, color=PAPER_COLORS["light"],
               alpha=.7, label="Exposed originals 80–119", zorder=1)
    plotted = ax.scatter(z[cal, 0], z[cal, 1], s=36, c=color[cal],
                         cmap="coolwarm", edgecolors="white", linewidths=.35,
                         label="Calibration originals 40–79", zorder=2)
    label_offsets = {92: (9, -14), 96: (9, 10), 89: (9, -13),
                     80: (9, -11), 94: (9, 8), 118: (9, 8)}
    for index in ids:
        point = np.asarray(shifts[index]["z0"])
        ax.scatter(*point, s=72, facecolor=PAPER_COLORS["ink"], edgecolor="white", lw=.7,
                   zorder=4)
        ax.annotate(str(index), point, xytext=label_offsets[index],
                    textcoords="offset points", fontsize=9, color=PAPER_COLORS["ink"],
                    fontweight="bold")
    u = np.asarray(protocol["direction"]["positive_p_pc1_unit"])
    center = np.asarray(protocol["direction"]["mean_z"])
    span = float(np.linalg.norm(z.max(0) - z.min(0)))
    start = center - .13 * span * u
    ax.annotate("higher-p PC1", start + .26 * span * u, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": PAPER_COLORS["red"], "lw": 2},
                color=PAPER_COLORS["red"], fontsize=9, ha="right", va="bottom")
    ax.annotate("lower-p PC1", start, xytext=start + .26 * span * u,
                arrowprops={"arrowstyle": "-|>", "color": PAPER_COLORS["purple"], "lw": 2},
                color=PAPER_COLORS["purple"], fontsize=9, ha="left", va="top")
    ax.set(xlabel="Initial latent z₀", ylabel="Initial latent z₁",
           title="Original networks in frozen AE1 latent space")
    ax.grid(alpha=.25)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    cb = fig.colorbar(plotted, ax=ax, fraction=.045, pad=.02)
    cb.set_label("Original physical p, fitted frames 80–100")
    per_inset = {}
    for rank, index in enumerate(ids):
        small = fig.add_subplot(layout[rank // 2, 2 + rank % 2])
        d = shifts[index]["shifts"]
        vectors = np.asarray(list(d.values()), dtype=float)
        radius = max(float(np.max(np.abs(vectors))), 1e-7) * 1.18
        for count, style in ((4, "-"), (8, "--")):
            for direction, color_name in (("high", "red"), ("low", "purple")):
                shift = np.asarray(d[f"top{count}_{direction}"])
                small.annotate("", xy=shift, xytext=(0, 0),
                               arrowprops={"arrowstyle": "-|>", "lw": 1.75,
                                           "linestyle": style,
                                           "color": PAPER_COLORS[color_name]})
        small.axhline(0, color=PAPER_COLORS["grid"], lw=.8)
        small.axvline(0, color=PAPER_COLORS["grid"], lw=.8)
        small.set_xlim(-radius, radius)
        small.set_ylim(-radius, radius)
        small.set_aspect("equal", adjustable="box")
        small.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))
        small.tick_params(labelsize=7)
        small.set_title(f"ID {index} · exact Δz at frame 0", fontsize=9, loc="left")
        per_inset[str(index)] = {"axis_half_range": radius, **shifts[index]}
    fig.suptitle("Initial-latent direction and achieved encoding shifts",
                 x=.06, y=.97, ha="left", fontsize=17)
    score = analysis["calibration"]["calibration_score"]
    fig.text(.06, .925,
             f"PC1 explains {analysis['calibration']['pc1_variance_fraction']:.3%} of calibration z variance; "
             f"early-p calibration Pearson r = {score['pearson_r']:.3f} (40/40). "
             "Six labeled exposed originals were fixed before intervention results.", fontsize=10)
    fig.text(.06, .045,
             "Insets show actual unscaled Δz in each local coordinate frame (different axis ranges). "
             "Orange = higher-p edit, purple = lower-p edit; solid = top4, dashed = top8; large budget only. "
             "Direction is a response-calibrated readout, not an autonomous forecast.", fontsize=9)
    path = FIG / "initial_latent_direction.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    manifest["latent_map"] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                              "initial_latents_sha256": sha(latents_path),
                              "archived_response_sha256": analysis["source_sha256"]["archived_true_boundary_strains"],
                              "exact_large_edit_shifts_and_inset_ranges": per_inset}
    return path


def clip(a: np.ndarray, b: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    delta = b - a
    lo, hi = box[[0, 2]], box[[1, 3]]
    low, high = 0.0, 1.0
    for axis in (0, 1):
        if abs(delta[axis]) < 1e-14:
            if a[axis] < lo[axis] or a[axis] > hi[axis]:
                return None
        else:
            bounds = sorted(((lo[axis] - a[axis]) / delta[axis],
                             (hi[axis] - a[axis]) / delta[axis]))
            low, high = max(low, bounds[0]), min(high, bounds[1])
            if high <= low:
                return None
    return np.stack((a + low * delta, a + high * delta))


def periodic_segments(pos: np.ndarray, box: np.ndarray,
                      pairs: list[tuple[int, int]]) -> list[np.ndarray]:
    lengths = box[[1, 3]] - box[[0, 2]]
    segments = []
    for i, j in pairs:
        delta = pos[j] - pos[i]
        delta -= np.round(delta / lengths) * lengths
        for ix, iy in product((-1, 0, 1), repeat=2):
            a = pos[i] + np.asarray([ix, iy]) * lengths
            segment = clip(a, a + delta, box)
            if segment is not None:
                segments.append(segment)
    return segments


def read_bonds(path: Path) -> list[tuple[int, int]]:
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("Bonds"))
    pairs = []
    for line in lines[start + 1:]:
        fields = line.split("#")[0].split()
        if not fields:
            if pairs:
                break
            continue
        if len(fields) < 4:
            break
        pairs.append((int(fields[2]) - 1, int(fields[3]) - 1))
    require(len(pairs) > 0 and len(pairs) == len(set(map(tuple, map(sorted, pairs)))),
            f"Original bonds invalid: {path}")
    return pairs


def physical_trajectory(design: dict) -> tuple[dict, dict]:
    folder = OUT / "runs" / design["physical_run_id"]
    result_path = folder / "result.json"
    result = read_json(result_path)
    path = folder / "trajectory.npz"
    require(result["valid"] and result["trajectory_npz_sha256"] == sha(path),
            f"Physical trajectory invalid or changed: {design['design_id']}")
    data = arrays(path)
    require(data["positions"].shape[0] == 101 and
            np.array_equal(data["steps"], np.arange(101) * 200),
            f"Physical cadence changed: {design['design_id']}")
    return data, {"result_sha256": sha(result_path), "trajectory_npz_sha256": sha(path),
                  "physical_run_id": design["physical_run_id"]}


def network_motion(protocol: dict, designs: list[dict], index: int, count: int,
                   reported: dict[str, dict]) -> dict:
    reference_path = OUT / f"networks/{index}/reference.npz"
    reference = arrays(reference_path)
    sides = {name: reference[f"side_{name}"] for name in ("left", "right", "top", "bottom")}
    base = next(row for row in designs if row["trajectory_id"] == index and row["arm"] == "baseline")
    high = condition(designs, index, count, .10, "high")
    low = condition(designs, index, count, .10, "low")
    chosen = {tuple(sorted(change["pair"])) for change in high["changes"]}
    require(chosen == {tuple(sorted(change["pair"])) for change in low["changes"]} and
            len(chosen) == count, f"High/low selected pairs changed: {index}/{count}")
    entries = {"baseline": base, "high": high, "low": low}
    data, provenance = {}, {}
    for name, design in entries.items():
        data[name], provenance[name] = physical_trajectory(design)
        require(np.max(np.abs(data[name]["positions"][0] - reference["positions"][0])) < 1e-12,
                f"Frame-zero physical coordinates changed: {design['design_id']}")
    original = nonaffine_motion(reference["positions"], reference["boxes"],
                                reference["positions"][0])[100]
    base_motion = nonaffine_motion(data["baseline"]["positions"],
                                   data["baseline"]["boxes"], reference["positions"][0])
    extra = {name: nonaffine_motion(data[name]["positions"], data[name]["boxes"],
                                    reference["positions"][0])[100] - base_motion[100]
             for name in ("high", "low")}
    p = {name: boundary_p(item["positions"], sides)["p_boundary_fit_80_100"]
         for name, item in data.items()}
    for name, design in entries.items():
        metric = reported[design["design_id"]]
        require(abs(p[name] - float(metric["p_boundary_fit_80_100"])) < 1e-10,
                f"Collected p mismatch: {design['design_id']}")
    source = protocol["inputs"]["selected_original_sources"][str(index)]["original_network"]
    require(sha(Path(source["path"])) == source["sha256"], f"Original network changed: {index}")
    pairs = read_bonds(Path(source["path"]))
    return {"index": index, "count": count, "pairs": pairs, "selected": chosen,
            "pos": data["baseline"]["positions"][100],
            "box": data["baseline"]["boxes"][100], "original": original,
            "extra": extra, "p": p, "provenance": provenance,
            "reference_sha256": sha(reference_path), "network_sha256": source["sha256"]}


def draw_network(ax, info: dict, motion: np.ndarray, color: str, scale: float,
                 title: str, subtitle: str) -> None:
    pos, box = info["pos"], info["box"]
    selected = [pair for pair in info["pairs"] if tuple(sorted(pair)) in info["selected"]]
    ax.add_collection(LineCollection(periodic_segments(pos, box, info["pairs"]),
                                     colors=PAPER_COLORS["light"], linewidths=.35,
                                     alpha=.72, zorder=1))
    ax.add_collection(LineCollection(periodic_segments(pos, box, selected),
                                     colors=PAPER_COLORS["gold"], linewidths=1.6,
                                     zorder=3))
    ax.scatter(pos[:, 0], pos[:, 1], s=2.2, color=PAPER_COLORS["slate"],
               alpha=.65, zorder=4)
    ax.quiver(pos[:, 0], pos[:, 1], motion[:, 0] * scale, motion[:, 1] * scale,
              angles="xy", scale_units="xy", scale=1, color=color, width=.0038,
              headwidth=3.4, headlength=4.4, alpha=.89, zorder=5)
    lx, ly = box[1] - box[0], box[3] - box[2]
    ax.set_xlim(box[0] - .035 * lx, box[1] + .035 * lx)
    ax.set_ylim(box[2] - .035 * ly, box[3] + .035 * ly)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=9, pad=5)
    ax.text(.01, -.055, subtitle, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.7, linespacing=1.22, clip_on=False)


def motion_figure(protocol: dict, designs: list[dict], ids: list[int], count: int,
                  reported: dict[str, dict], manifest: dict) -> Path:
    infos = [network_motion(protocol, designs, index, count, reported) for index in ids]
    fig, axes = plt.subplots(6, 3, figsize=(14.5, 24.5))
    records = []
    for row, info in enumerate(infos):
        length = min(info["box"][1] - info["box"][0], info["box"][3] - info["box"][2])
        norm_original = np.percentile(np.linalg.norm(info["original"], axis=1), 95)
        norm_edit = np.percentile(np.concatenate([
            np.linalg.norm(info["extra"][name], axis=1) for name in ("high", "low")]), 95)
        require(norm_original > 0 and norm_edit > 0, f"Zero physical arrows: {info['index']}")
        original_scale = .07 * length / norm_original
        shared_edit_scale = .07 * length / norm_edit
        p0 = info["p"]["baseline"]
        draw_network(axes[row, 0], info, info["original"], PAPER_COLORS["blue"],
                     original_scale, f"ID {info['index']} · original motion",
                     f"p₀ = {p0:+.6f}\narrows ×{original_scale:.2g}")
        for column, name, color in ((1, "high", PAPER_COLORS["red"]),
                                    (2, "low", PAPER_COLORS["purple"])):
            edit_p = info["p"][name]
            target = "Higher-p target" if name == "high" else "Lower-p target"
            draw_network(axes[row, column], info, info["extra"][name], color,
                         shared_edit_scale, f"{target} · extra motion",
                         f"p = {edit_p:+.6f}   Δp = {edit_p-p0:+.6f}\narrows ×{shared_edit_scale:.2g}")
        records.append({"trajectory_id": info["index"], "reference_sha256": info["reference_sha256"],
                        "original_network_sha256": info["network_sha256"],
                        "selected_pairs": [list(x) for x in sorted(info["selected"])],
                        "physical": info["provenance"], "p": info["p"],
                        "original_arrow_magnification": original_scale,
                        "shared_high_low_arrow_magnification": shared_edit_scale})
    fig.suptitle(f"Physical frame-100 response · top {count} initial-PC1 gradient springs",
                 x=.035, y=.995, ha="left", fontsize=17)
    fig.text(.035, .980,
             "Original nonaffine motion (blue); edited extra motion relative to the same-network "
             "baseline (orange/purple). Gold = selected springs. Large symmetric budget, a = 0.10.",
             fontsize=10)
    fig.subplots_adjust(left=.035, right=.985, top=.967, bottom=.055,
                        wspace=.08, hspace=.43)
    fig.text(.035, .022,
             "p uses fixed original sides and frame-80–100 strain fits. High/low extra arrows share "
             "one magnification per row; original arrows use the separately printed scale. "
             "All six declared originals appear.", fontsize=9)
    path = FIG / f"physical_motion_top{count}_large.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    manifest[f"motion_top{count}"] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                                      "frame": 100, "records": records}
    return path


def paired_figure(pairs: pd.DataFrame, ids: list[int], manifest: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.1), sharex=True, sharey=True)
    extent = float(np.max(np.abs(pairs[["delta_p_high", "delta_p_low"]].to_numpy(dtype=float))))
    extent = max(extent * 1.12, 1e-6)
    counts = {}
    for row, count in enumerate((4, 8)):
        for column, amplitude in enumerate((.02, .10)):
            ax = axes[row, column]
            subset = pairs.loc[pairs.edge_count.eq(count) &
                               np.isclose(pairs.amplitude_median_k, amplitude)]
            require(set(subset.trajectory_id) == set(ids) and len(subset) == 6,
                    f"Paired p panel incomplete: {count}/{amplitude}")
            ax.axvline(0, color=PAPER_COLORS["slate"], lw=.9)
            both = 0
            for y, index in enumerate(ids):
                item = subset.loc[subset.trajectory_id.eq(index)].iloc[0]
                high, low = float(item.delta_p_high), float(item.delta_p_low)
                both += high > 0 and low < 0
                ax.plot([low, high], [y, y], color=PAPER_COLORS["light"], lw=2,
                        zorder=1)
                ax.scatter(high, y, color=PAPER_COLORS["red"], marker="o", s=42,
                           zorder=3)
                ax.scatter(low, y, color=PAPER_COLORS["purple"], marker="D", s=36,
                           zorder=3)
            ax.set_title(f"Top {count} · budget {amplitude:.2f} × median K · both signs {both}/6",
                         loc="left", fontsize=10)
            ax.set_yticks(range(6), [f"ID {x}" for x in ids])
            ax.set_ylim(5.5, -.5)
            ax.set_xlim(-extent, extent)
            ax.grid(axis="x", alpha=.25)
            counts[f"top{count}_{amplitude:.2f}"] = both
    for ax in axes[-1]:
        ax.set_xlabel("Physical Δp from same-network baseline · fitted frames 80–100")
    fig.suptitle("Every declared high/low pair: physical p shifts from its original network",
                 x=.06, y=.97, ha="left", fontsize=16)
    fig.text(.06, .922, "Orange circles: higher-p latent target. Purple diamonds: lower-p latent target. "
             "Horizontal line connects the paired edits; zero is unchanged baseline.", fontsize=10)
    fig.subplots_adjust(left=.12, right=.975, top=.87, bottom=.10, wspace=.22, hspace=.34)
    path = FIG / "paired_physical_delta_p_all24.png"
    fig.savefig(path, dpi=210)
    plt.close(fig)
    manifest["paired_p"] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path),
                             "both_expected_sign_counts": counts,
                             "shared_delta_p_axis_half_range": extent}
    return path


def main() -> None:
    protocol = read_json(OUT / "protocol.json")
    frozen = read_json(OUT / "frozen_designs.json")
    analysis_path = Path(protocol["analysis"]["path"])
    analysis = read_json(analysis_path)
    summary = read_json(OUT / "summary.json")
    require(sha(analysis_path) == protocol["analysis"]["sha256"] and
            frozen["protocol_sha256"] == sha(OUT / "protocol.json") and
            summary["frozen_designs_sha256"] == sha(OUT / "frozen_designs.json"),
            "Frozen source/report hash mismatch")
    ids = protocol["cohort"]["ordered_ids"]
    require(ids == [92, 96, 89, 80, 94, 118] and
            summary["logical_conditions_physical_valid"] == 54 and
            summary["pairs_valid"] == 24,
            "Physical result set incomplete")
    physical_path, pairs_path = OUT / "physical_results.csv", OUT / "paired_results.csv"
    require(sha(physical_path) == summary["physical_results_sha256"] and
            sha(pairs_path) == summary["paired_results_sha256"],
            "Collected physical tables changed")
    physical = pd.read_csv(physical_path)
    pairs = pd.read_csv(pairs_path)
    require(len(physical) == 54 and len(pairs) == 24 and
            bool(physical.physical_valid.all()) and bool(pairs.physical_pair_valid.all()),
            "Incomplete physical table")
    reported = {row["design_id"]: row for row in physical.to_dict("records")}
    FIG.mkdir(exist_ok=True)
    apply_editorial_style()
    manifest = {"script_sha256": sha(Path(__file__)),
                "protocol_sha256": sha(OUT / "protocol.json"),
                "analysis_sha256": sha(analysis_path),
                "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
                "summary_sha256": sha(OUT / "summary.json"),
                "physical_results_sha256": sha(physical_path),
                "paired_results_sha256": sha(pairs_path),
                "ordered_network_ids": ids,
                "claim_boundary": "Response-calibrated direction and exposed development originals; physical arrows are measurements, latent shifts are exact frozen-model encodings; no autonomous position prediction."}
    figures = [latent_figure(protocol, analysis, frozen["designs"], ids, manifest)]
    figures += [motion_figure(protocol, frozen["designs"], ids, count, reported, manifest)
                for count in (4, 8)]
    figures.append(paired_figure(pairs, ids, manifest))
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                                  allow_nan=False) + "\n")
    print(json.dumps({"figures": [str(path) for path in figures],
                      "manifest_sha256": sha(FIG / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
