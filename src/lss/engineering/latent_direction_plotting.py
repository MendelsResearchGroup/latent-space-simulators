"""Compact displays for the frozen one-network stiffness-direction study."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from lss.plotting import PAPER_COLORS


def plot_latent_direction(calibration, target, edits, pc):
    """Show endpoint-colored calibration coordinates and the surrogate edit path."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), constrained_layout=True)
    ax, zoom = axes
    dots = ax.scatter(calibration.z0, calibration.z1,
                      c=calibration.physical_p_ratio, cmap="coolwarm", s=25,
                      edgecolors="none", alpha=.9, zorder=2)
    fig.colorbar(dots, ax=ax, label="Measured endpoint p-ratio")
    z = np.array([target.z0, target.z1], dtype=float)
    ax.scatter(*z, marker="*", s=190, color=PAPER_COLORS["ink"],
               edgecolor="white", linewidth=.7, label="Target ID 81", zorder=5)
    span = max(np.ptp(calibration.z0), np.ptp(calibration.z1))
    direction = -np.asarray(pc, dtype=float)
    direction /= np.linalg.norm(direction)
    ax.annotate("", xy=z + .18 * span * direction, xytext=z,
                arrowprops={"arrowstyle": "-|>", "lw": 2, "color": PAPER_COLORS["purple"]},
                zorder=4)
    ax.text(*(z + .20 * span * direction), "lower proxy p",
            color=PAPER_COLORS["purple"], fontsize=9)
    path = edits.sort_values("budget")
    ax.plot(path.z0, path.z1, "-o", color=PAPER_COLORS["green"],
            ms=4, lw=1.7, label="Top-four edit path", zorder=4)
    ax.set(xlabel="Initial latent z₀", ylabel="Initial latent z₁", aspect="equal",
           title="Calibration geometry and target edit")
    ax.legend(loc="best")
    zoom.plot(path.z0, path.z1, "-o", color=PAPER_COLORS["green"],
              ms=5, lw=1.8, zorder=3)
    zoom.scatter(*z, marker="*", s=150, color=PAPER_COLORS["ink"], zorder=4)
    for row in path.itertuples():
        if row.budget in (0, .01, .05):
            zoom.annotate(f"{row.budget:.3g}", (row.z0, row.z1),
                          xytext=(5, 5 if row.budget == .01 else -10),
                          textcoords="offset points", fontsize=8)
    all_x = np.r_[path.z0.to_numpy(), z[0]]
    all_y = np.r_[path.z1.to_numpy(), z[1]]
    width = max(np.ptp(all_x), np.ptp(all_y), 1e-7) * 1.45
    center = np.array([(all_x.min() + all_x.max()) / 2,
                       (all_y.min() + all_y.max()) / 2])
    zoom.set(xlim=(center[0] - width / 2, center[0] + width / 2),
             ylim=(center[1] - width / 2, center[1] + width / 2),
             xlabel="Initial latent z₀", ylabel="Initial latent z₁", aspect="equal",
             title="Top-four edit path (zoom)")
    zoom.xaxis.set_major_locator(MaxNLocator(5))
    return fig, axes


def plot_signed_gradients(edges, count=12):
    """Compare signed proxy gradients and allowed budget-0.01 changes."""
    top = edges.sort_values("feasible_rank").head(count).iloc[::-1]
    labels = [f"({int(r.node_i)}, {int(r.node_j)})" for r in top.itertuples()]
    y = np.arange(len(top))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1),
                             sharey=True, constrained_layout=True)
    colors = [PAPER_COLORS["red"] if v > 0 else PAPER_COLORS["blue"]
              for v in top.gw]
    axes[0].barh(y, top.gw, color=colors)
    axes[0].axvline(0, color=PAPER_COLORS["ink"], lw=.7)
    axes[0].set(xlabel="∂ proxy p / ∂w", title="Signed sensitivity")
    axes[1].barh(y, top.feasible_dw_at_01,
                 color=[PAPER_COLORS["blue"] if v > 0 else PAPER_COLORS["red"]
                        for v in top.feasible_dw_at_01])
    axes[1].axvline(0, color=PAPER_COLORS["ink"], lw=.7)
    axes[1].set(xlabel="Allowed Δw at budget 0.01", title="Feasible edit")
    axes[0].set(yticks=y, yticklabels=labels, ylabel="Edge (zero-based nodes)")
    return fig, axes


def plot_budget_response(edits):
    """Display recomputed surrogate change beside its local linear estimate."""
    path = edits.sort_values("budget")
    fig, ax = plt.subplots(figsize=(5.8, 3.7), constrained_layout=True)
    ax.plot(path.budget, path.proxy_change, "-o", label="Re-encoded proxy",
            color=PAPER_COLORS["green"])
    ax.plot(path.budget, path.linear_proxy_change, "--s", label="Linear estimate",
            color=PAPER_COLORS["purple"], markersize=4)
    ax.axhline(0, color=PAPER_COLORS["ink"], lw=.7)
    ax.set(xlabel="Per-edge |Δw| cap", ylabel="Change in proxy p-ratio",
           title="Model proxy under small edits")
    ax.legend()
    return fig, ax


def plot_periodic_signed_edges(node_xy, box_xy, pairs, edges, count=12):
    """Draw the original periodic graph with feasible signed edge edits."""
    node_xy = np.asarray(node_xy, dtype=float)
    box_xy = np.asarray(box_xy, dtype=float)
    pairs = np.asarray(pairs, dtype=int)
    if box_xy.shape != (2, 2) or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("Expected box_xy (2,2) and pairs (n,2)")
    lo, hi = box_xy[:, 0], box_xy[:, 1]
    lengths = hi - lo
    xy = lo + np.mod(node_xy - lo, lengths)
    starts = xy[pairs[:, 0]]
    delta = xy[pairs[:, 1]] - starts
    delta -= np.round(delta / lengths) * lengths
    offsets = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]) * lengths

    def segments(indices):
        return np.concatenate([
            np.stack([starts[indices] + offset,
                      starts[indices] + delta[indices] + offset], axis=1)
            for offset in offsets
        ])

    fig, ax = plt.subplots(figsize=(7.1, 6.5), constrained_layout=True)
    ax.add_collection(LineCollection(segments(np.arange(len(pairs))),
                     colors=PAPER_COLORS["light"], linewidths=.45, alpha=.65,
                     zorder=1))
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color=PAPER_COLORS["ink"],
               alpha=.58, linewidths=0, zorder=2)
    lookup = {tuple(sorted(pair)): index for index, pair in enumerate(pairs)}
    top = edges.sort_values("feasible_rank").head(count)
    for row in top.itertuples():
        pair = tuple(sorted((int(row.node_i), int(row.node_j))))
        index = lookup[pair]
        change = float(row.feasible_dw_at_01)
        color = (PAPER_COLORS["blue"] if change > 0 else
                 PAPER_COLORS["red"] if change < 0 else PAPER_COLORS["slate"])
        ax.add_collection(LineCollection(segments(np.array([index])),
                         colors=color, linewidths=2.8 if row.top4 else 1.6,
                         alpha=1 if row.top4 else .85, zorder=3))
        midpoint = lo + np.mod(starts[index] + .5 * delta[index] - lo, lengths)
        dx = -3 if midpoint[0] > hi[0] - .7 else 3
        dy = -8 if midpoint[1] > hi[1] - .7 else 3
        if int(row.feasible_rank) == 1:
            dy = -11
        ax.annotate(f"{pair[0]}–{pair[1]}", midpoint, xytext=(dx, dy),
                    ha="right" if dx < 0 else "left",
                    textcoords="offset points", fontsize=6.8,
                    color=color, weight="bold" if row.top4 else "normal",
                    zorder=4)
    ax.add_patch(Rectangle(lo, *lengths, fill=False,
                           edgecolor=PAPER_COLORS["slate"], lw=.8, zorder=5))
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal",
           title="Top 12 feasible signed spring edits",
           xlabel="Original x", ylabel="Original y")
    ax.plot([], [], color=PAPER_COLORS["blue"], lw=2, label="Increase w")
    ax.plot([], [], color=PAPER_COLORS["red"], lw=2, label="Decrease w")
    ax.plot([], [], color=PAPER_COLORS["slate"], lw=2, label="Bound-saturated")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8,
              title="Thick: selected top four")
    return fig, ax
