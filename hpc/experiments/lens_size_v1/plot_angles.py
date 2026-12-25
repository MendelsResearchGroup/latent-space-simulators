"""Before/after angular-gap motif for the frozen ID 228 position edit."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, Wedge

from hpc.experiments.lens_size_v1.plot_example import BASE, CASE, OUT, PAPER, INK, MUTED, ORANGE, BLUE, lammps, style


def neighborhoods(pos, edges, span):
    result = []
    for node in range(len(pos)):
        neighbors = np.r_[edges[edges[:, 0] == node, 1], edges[edges[:, 1] == node, 0]]
        vectors = pos[neighbors] - pos[node]
        vectors -= span * np.round(vectors / span)
        angles = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2 * np.pi)
        order = np.argsort(angles)
        angles, neighbors, vectors = angles[order], neighbors[order], vectors[order]
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        k = int(np.argmax(gaps))
        result.append(dict(neighbors=neighbors, vectors=vectors, gap=float(gaps[k]),
                           start=float(angles[k]), end=float(angles[k] + gaps[k])))
    return result


def full(ax, pos, edges, bounds, flagged, sample, title, subtitle):
    span = bounds[:, 1] - bounds[:, 0]
    local = np.all(np.abs(pos[edges[:, 1]] - pos[edges[:, 0]]) < span / 2, axis=1)
    ax.add_collection(LineCollection(pos[edges[local]], colors="#9aa9ab",
                                     linewidths=.62, alpha=.4, zorder=1))
    ax.scatter(pos[:, 0], pos[:, 1], color="#627f88", s=9, alpha=.72, zorder=2)
    ax.scatter(pos[flagged, 0], pos[flagged, 1], color=ORANGE, s=35,
               edgecolor=PAPER, linewidth=.6, zorder=4)
    ax.add_patch(Circle(pos[sample], .30, fill=False, color=BLUE, lw=2.1, zorder=5))
    ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14)
    ax.text(0, 1.005, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)


def motif(ax, record, sample, before):
    vec = record["vectors"]
    gap = np.degrees(record["gap"])
    start, end = np.degrees([record["start"], record["end"]])
    ax.add_patch(Wedge((0, 0), .92, start, end, width=.65,
                       facecolor=BLUE if before else ORANGE, alpha=.12, zorder=0))
    ax.add_patch(Arc((0, 0), 1.95, 1.95, theta1=start, theta2=end,
                     color=BLUE if before else ORANGE, lw=2.1, zorder=4))
    ax.add_collection(LineCollection(np.stack([np.zeros_like(vec), vec], axis=1),
                                     colors="#849ba1", linewidths=1.35, zorder=1))
    ax.scatter(vec[:, 0], vec[:, 1], s=63, facecolor="#657f87",
               edgecolor=PAPER, linewidth=.7, zorder=3)
    ax.scatter([0], [0], s=116, facecolor=ORANGE, edgecolor=PAPER,
               linewidth=1.25, zorder=5)
    direction = np.radians((start + end) / 2)
    label_at = 1.35 * np.array([np.cos(direction), np.sin(direction)])
    ax.text(*label_at, f"{gap:.0f}°", color=BLUE if before else ORANGE,
            ha="center", va="center", fontsize=14, fontweight="bold", zorder=7,
            bbox=dict(facecolor=PAPER, edgecolor="none", alpha=.85, pad=1.5))
    ax.set(xlim=(-2.45, 2.45), ylim=(-2.45, 2.45), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_title(f"Node {sample + 1} · {'before' if before else 'after'}",
                 loc="left", fontsize=15, fontweight="bold", pad=14)
    ax.text(0, 1.005, "Same five incident bonds · minimum image directions",
            transform=ax.transAxes, fontsize=10, color=MUTED)


def main():
    style()
    plan = json.loads((BASE / "plan.json").read_text())
    job = next(item for item in plan["jobs"] if item["case"] == CASE)
    folder = BASE / CASE
    before, edges, bounds = lammps(Path(job["original"]["folder"]) / "network.lmp")
    after, edited_edges, edited_bounds = lammps(folder / "edited/network.lmp")
    assert np.array_equal(edges, edited_edges) and np.array_equal(bounds, edited_bounds)
    span = bounds[:, 1] - bounds[:, 0]
    old = neighborhoods(before, edges, span)
    new = neighborhoods(after, edges, span)
    old_flagged = [i for i, row in enumerate(old) if row["gap"] > np.pi + 1e-10]
    flagged = [i for i, row in enumerate(new) if row["gap"] > np.pi + 1e-10]
    assert len(old_flagged) == 0 and len(flagged) == 14
    # Geometry-only selection: largest angular-gap increase among edited motifs
    # with center at least 2.2 length units from every cell boundary.
    margin = np.min(np.column_stack((before - bounds[:, 0], bounds[:, 1] - before)), axis=1)
    eligible = [i for i in flagged if margin[i] > 2.2]
    assert eligible
    sample = max(eligible, key=lambda i: new[i]["gap"] - old[i]["gap"])
    assert set(old[sample]["neighbors"]) == set(new[sample]["neighbors"])
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 12.2), layout="constrained")
    full(axs[0, 0], before, edges, bounds, flagged, sample, "Original network",
         "0 nodes with an incident gap above 180°")
    full(axs[0, 1], after, edges, bounds, flagged, sample, "Position edit",
         "14 nodes with an incident gap above 180°")
    motif(axs[1, 0], old[sample], sample, True)
    motif(axs[1, 1], new[sample], sample, False)
    fig.suptitle("A local spring-direction motif emerges", x=.06, ha="left",
                 fontsize=20, fontweight="bold")
    fig.text(.06, .012, "ID 228 · seed 123 · orange marks the same 14 nodes in both networks; "
             "blue ring selects the magnified node. Cell-crossing bonds are omitted in the full views.",
             color=MUTED, fontsize=10)
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "network_228_angles.png"
    fig.savefig(output, dpi=185, bbox_inches="tight", pad_inches=.24)
    plt.close(fig)
    print(json.dumps(dict(path=str(output), original_count=len(old_flagged),
        edited_count=len(flagged), highlighted_node_ids=[i + 1 for i in flagged],
        example_node_id=sample + 1, original_gap_degrees=np.degrees(old[sample]["gap"]),
        edited_gap_degrees=np.degrees(new[sample]["gap"]))))


if __name__ == "__main__":
    main()
