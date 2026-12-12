"""Illustrate the frozen within and calibrated-between node edits on network 90."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src")]
from graph_utils import draw_graph, pyg_to_networkx
from lss.engineering.matched_direction_plotting import draw_five_network_centres
from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes


OUT = Path(__file__).resolve().parent
RESULTS = ROOT / "notebooks/results"
LATENT = RESULTS / "narrative03_200md/physical_to_latent_20_vs_40/latent40.csv"
CALIBRATION = RESULTS / "ae40_matched_inter_direction_v1/calibration_paths.csv"
SELECTION = RESULTS / "ae40_matched_inter_direction_expand30_v1/stage1/network_00090/selection.json"
FROZEN = RESULTS / "ae40_matched_inter_direction_expand30_v1/frozen_designs.json"
BETWEEN_EFFECTS = RESULTS / "ae40_matched_inter_direction_expand30_v1/physical_effects.csv"
WITHIN = RESULTS / "mini_temperature200_ae40_node_fixedk40/physical_results_pooled40.csv"
BASE_NETWORK = RESULTS / "ae40_matched_inter_direction_expand30_v1/frozen_inputs/node_low_00090_000/network.lmp"
MANIFEST = RESULTS / "mini_temperature200_frames500/data_manifest.json"
FIGURE5 = OUT / "within_between_response.pdf"
FIGURE5_SHA = "f3c419502a253f8f20ae6508277c44c2fa56b31718817a4d64c3389ec6ea56b8"
ARROW_FACTOR = 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_atoms(path: Path, count: int) -> np.ndarray:
    lines = path.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("Atoms #")) + 2
    atoms = np.empty((count, 2), dtype=float)
    ids = set()
    for line in lines[first:first + count]:
        fields = line.split()
        node = int(fields[0]) - 1
        atoms[node] = [float(fields[4]), float(fields[5])]
        ids.add(node)
    assert ids == set(range(count))
    return atoms


def main() -> None:
    assert sha256(FIGURE5) == FIGURE5_SHA
    selection = json.loads(SELECTION.read_text())
    assert selection["trajectory_id"] == 90 and selection["model_seed"] == 123
    assert selection["model_sha256"] == "e0275e1dbc8fd7695a003c92765dcee36d18d14ee0d22ae09e66ae1c9460f6c0"
    assert sha256(BASE_NETWORK) == selection["network_sha256"]

    path = pd.read_csv(LATENT).loc[lambda d: d.source.eq("node_low") & d.trajectory_id.eq(90)]
    path = path.sort_values("frame")
    assert path.frame.tolist() == list(range(21))
    assert np.allclose(path.iloc[0][["dz0", "dz1"]].to_numpy(float), 0, atol=1e-12)
    path_xy = path[["dz0", "dz1"]].to_numpy(float)

    calibration = pd.read_csv(CALIBRATION)
    assert set(calibration.trajectory_id) == set(range(60, 80))
    target = float(selection["target_progress"]["5"])
    matched_points = np.array([
        [np.interp(target, group.progress, group.z0),
         np.interp(target, group.progress, group.z1)]
        for ident in range(60, 80)
        for group in [calibration.loc[calibration.trajectory_id.eq(ident)].sort_values("progress")]
    ])
    low = matched_points[np.asarray(selection["low_ids"], dtype=int) - 60]
    high = matched_points[np.asarray(selection["high_ids"], dtype=int) - 60]
    assert np.allclose(low.mean(axis=0), selection["interpolated_low_mean"]["5"], atol=1e-10)
    assert np.allclose(high.mean(axis=0), selection["interpolated_high_mean"]["5"], atol=1e-10)

    physical = pd.read_csv(WITHIN)
    original_rows = physical.loc[physical.trajectory_id.eq(90)
                                 & physical.arm.eq("nodes_only")
                                 & physical.objective.eq("intra")
                                 & physical.kind.eq("baseline")]
    assert len(original_rows) == 1 and original_rows.valid.iloc[0]
    original_p = float(original_rows.iloc[0].p_boundary_fit_10_50)
    within_rows = physical.loc[physical.trajectory_id.eq(90)
                               & physical.arm.eq("nodes_only")
                               & physical.objective.eq("intra")
                               & physical.kind.eq("top")
                               & physical.polarity.eq(-1)]
    assert len(within_rows) == 1 and within_rows.valid.iloc[0]
    within_row = within_rows.iloc[0]
    within_ids = list(map(int, json.loads(within_row.node_ids)))
    within_delta = np.asarray(json.loads(within_row.delta_xy), dtype=float)
    assert len(within_ids) == len(within_delta) == 7

    frozen = json.loads(FROZEN.read_text())
    assert frozen["model_sha256"] == selection["model_sha256"]
    between_rows = [item for item in frozen["designs"] if item["trajectory_id"] == 90
                    and item["kind"] == "top" and item["polarity"] == -1]
    assert len(between_rows) == 1
    between = between_rows[0]
    between_ids = [int(change["node_id"]) for change in between["node_changes"]]
    between_delta = np.asarray([change["actual_delta_xy"] for change in between["node_changes"]], dtype=float)
    assert len(between_ids) == len(between_delta) == 7
    assert set(within_ids) & set(between_ids) == {49, 142}
    assert selection["selected_item_ids"]["node"] == between_ids
    between_effect_rows = pd.read_csv(BETWEEN_EFFECTS)
    between_effect_rows = between_effect_rows.loc[between_effect_rows.trajectory_id.eq(90)
                                                  & between_effect_rows.kind.eq("top")
                                                  & between_effect_rows.polarity.eq(-1)]
    assert len(between_effect_rows) == 1 and between_effect_rows.valid.iloc[0]
    assert between_effect_rows.design_id.iloc[0] == between["design_id"]
    assert np.isclose(original_p, float(between_effect_rows.baseline_p_boundary_fit_10_50.iloc[0]), atol=1e-12)
    between_p = float(between_effect_rows.p_boundary_fit_10_50.iloc[0])
    within_p = float(within_row.p_boundary_fit_10_50)

    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"]["node_low"]["records"][90]
    trajectory_path = Path(record["trajectory_path"])
    assert sha256(trajectory_path) == record["trajectory_sha256"] == selection["trajectory_sha256"]
    graph = torch.load(trajectory_path, map_location="cpu", weights_only=False)[0].clone()
    assert graph.x.shape[0] == 188
    xy = original_atoms(BASE_NETWORK, 188)
    graph.x[:, :2] = torch.as_tensor(xy, dtype=graph.x.dtype)
    networkx_graph = pyg_to_networkx(graph)

    apply_editorial_style("light")
    blue, orange = PAPER_COLORS["blue"], PAPER_COLORS["orange"]
    ink, light = PAPER_COLORS["ink"], PAPER_COLORS["light"]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.0),
                             gridspec_kw={"height_ratios": [1, 1.08]}, layout="constrained")

    ax = axes[0, 0]
    ax.plot(path_xy[:, 0], path_xy[:, 1], color=blue, linewidth=2, zorder=2)
    ax.scatter(path_xy[:, 0], path_xy[:, 1], s=11, color=blue, alpha=.48, zorder=3)
    for frame, offset in ((0, (2, -12)), (5, (2, 7)), (20, (-24, 5))):
        point = path_xy[frame]
        ax.scatter(*point, s=37, color=blue, edgecolor="white", linewidth=.5, zorder=4)
        ax.annotate(str(frame), point, xytext=offset, textcoords="offset points", fontsize=8, color=ink)
    chord = path_xy[5] - path_xy[4]
    tangent_scale = 1.3
    ax.annotate("", xy=path_xy[5] - tangent_scale * chord, xytext=path_xy[5],
                arrowprops={"arrowstyle": "-|>", "lw": 2, "color": ink, "mutation_scale": 13})
    ax.annotate("against forward motion", path_xy[5] - tangent_scale * chord,
                xytext=(-15, 10), textcoords="offset points", fontsize=8, color=ink)
    ax.set(xlabel=r"Frame-0-subtracted $\Delta z_0$", ylabel=r"$\Delta z_1$",
           title="a  Within: one deformation path",
           xlim=(-.03, .96), ylim=(-.11, .065))
    style_axes(ax)

    ax = axes[0, 1]
    draw_five_network_centres(ax, selection, matched_points)
    ax.get_legend().remove()
    for annotation in list(ax.texts):
        annotation.remove()
    ax.collections[0].remove()  # the other ten calibration networks are not needed here
    high_mean, low_mean = high.mean(axis=0), low.mean(axis=0)
    ax.annotate("", xy=low_mean, xytext=high_mean,
                arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": ink,
                            "mutation_scale": 18, "shrinkA": 1, "shrinkB": 12})
    ax.annotate("toward lower $p$", .5 * (low_mean + high_mean),
                xytext=(6, 9), textcoords="offset points", fontsize=9, color=ink)
    ax.set(aspect="auto", xlabel=r"Raw $z_0$", ylabel=r"Raw $z_1$",
           title="b  Between: networks at equal compression")
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=blue, label="Low-$p$ five"),
        Line2D([], [], marker="o", linestyle="none", color=orange, label="High-$p$ five"),
        Line2D([], [], marker="X", linestyle="none", color=ink, label="Group means"),
    ], loc="upper right", fontsize=7.5, frameon=False)
    style_axes(ax)

    for ax, ids, delta, color, letter, title, edited_p in (
        (axes[1, 0], within_ids, within_delta, blue, "c", "Within − edit", within_p),
        (axes[1, 1], between_ids, between_delta, orange, "d", "Between lower-$p$ edit", between_p),
    ):
        draw_graph(networkx_graph, periodic_edges=False, node_color=light, node_size=4,
                   show_labels=False, ax=ax, show=False)
        for label in list(ax.texts):
            label.remove()
        for collection in ax.collections:
            collection.set_alpha(.35)
        starts = xy[ids]
        for start, move in zip(starts, delta):
            ax.annotate("", xy=start + ARROW_FACTOR * move, xytext=start,
                        arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": color,
                                    "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})
        ax.scatter(starts[:, 0], starts[:, 1], s=19, facecolor=ink,
                   edgecolor="white", linewidth=.4, zorder=5)
        ax.set(xlim=(-7.9, 7.9), ylim=(-7.9, 7.9), aspect="equal",
               xlabel="Original $x$", ylabel="Original $y$",
               title=f"{letter}  {title}")
        ax.text(.98, .98, f"7 nodes · arrows ×{ARROW_FACTOR}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=ink,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        ax.text(.98, .92, rf"physical $p$: {original_p:.5f}→{edited_p:.5f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=ink,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        ax.grid(False)
        style_axes(ax)

    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"edit_directions_and_nodes.{extension}",
                    bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    assert sha256(FIGURE5) == FIGURE5_SHA

    provenance = {
        "figure": "edit_directions_and_nodes.pdf",
        "source": "Frozen AE40 node_low network 90; frame-5 top row illustrates opposite directions for two distinct objective constructions; bottom row shows frozen actual negative node edits on the same original network",
        "model_seed": 123,
        "model_sha256": selection["model_sha256"],
        "network_id": 90,
        "trajectory_sha256": record["trajectory_sha256"],
        "original_network_sha256": sha256(BASE_NETWORK),
        "within_design_id": within_row.design_id,
        "between_design_id": between["design_id"],
        "edit_polarity": -1,
        "physical_p_original": original_p,
        "physical_p_within_edit": within_p,
        "physical_p_between_edit": between_p,
        "within_node_ids": within_ids,
        "between_node_ids": between_ids,
        "shared_node_ids": [49, 142],
        "physical_arrow_enlargement_factor": ARROW_FACTOR,
        "latent_tangent": "Frame-4 to frame-5 chord, drawn in the opposite direction at 1.3× from frame 5 for visibility; not a physical node edit or complete objective",
        "between_calibration": "Five low-p and five high-p calibration trajectories, IDs 60–79, interpolated at network-90 frame-5 compression progress; arrow joins high-p group mean to low-p group mean in raw z",
        "actual_edits": "Within physical delta_xy from pooled original-ten intra/top/- row; between actual_delta_xy from frozen-designs top/- row; arrows enlarged uniformly, original geometry and nonperiodic graph edges shown",
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                          (LATENT, CALIBRATION, SELECTION, FROZEN, BETWEEN_EFFECTS, WITHIN, BASE_NETWORK, MANIFEST)},
        "output_sha256": {ext: sha256(OUT / f"edit_directions_and_nodes.{ext}") for ext in ("pdf", "png")},
        "figure5_pdf_sha256_before_after": FIGURE5_SHA,
    }
    (OUT / "edit_directions_and_nodes_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
