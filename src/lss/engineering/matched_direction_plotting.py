"""Read-only figures for the frozen matched-direction node-edit studies."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from lss.plotting import PAPER_COLORS


PLUS = PAPER_COLORS["orange"]
MINUS = PAPER_COLORS["blue"]
NEUTRAL = PAPER_COLORS["light"]
INK = PAPER_COLORS["ink"]


def plot_cohort_effects(effects):
    """All frozen signed edits: guided dots and equal-budget uniform controls."""
    ids = sorted(effects.trajectory_id.unique())
    fig, ax = plt.subplots(figsize=(15.1, 4.9), constrained_layout=True)
    for sign, offset, color in ((1, -.17, PLUS), (-1, .17, MINUS)):
        subset = effects.loc[effects.polarity.eq(sign)]
        controls = subset.loc[subset.kind.eq("random")]
        guided = subset.loc[subset.kind.eq("top")]
        ax.scatter(controls.trajectory_id + offset, controls.delta_p,
                   s=13, color=color, alpha=.19, linewidths=0, zorder=2)
        ax.scatter(guided.trajectory_id + offset, guided.delta_p,
                   s=45, color=color, edgecolor="white", linewidth=.45, zorder=4)
    for i in ids:
        pair = effects.loc[effects.trajectory_id.eq(i) & effects.kind.eq("top")]
        yplus = float(pair.loc[pair.polarity.eq(1), "delta_p"].iloc[0])
        yminus = float(pair.loc[pair.polarity.eq(-1), "delta_p"].iloc[0])
        ax.plot([i - .17, i + .17], [yplus, yminus], color=NEUTRAL, lw=.8, zorder=1)
    for i in (98, 115):
        ax.axvspan(i - .48, i + .48, color=PAPER_COLORS["grid"], alpha=.38, zorder=0)
    ax.axhline(0, color=INK, lw=.8)
    ax.set(xlim=(min(ids) - .7, max(ids) + .7), xticks=ids,
           xlabel="Original network ID", ylabel="Physical Δp from fresh original baseline",
           title="30-network extension · guided paired edits and uniform controls")
    ax.tick_params(axis="x", labelrotation=60, labelsize=8)
    ax.grid(axis="y", alpha=.35)
    handles = [Line2D([], [], marker="o", linestyle="", color=PLUS, markersize=7,
                      label="Guided higher-p edit"),
               Line2D([], [], marker="o", linestyle="", color=MINUS, markersize=7,
                      label="Guided lower-p edit"),
               Line2D([], [], marker="o", linestyle="", color=NEUTRAL, markersize=5,
                      label="Faint dots: uniform controls (same budget)"),
               Line2D([], [], color=PAPER_COLORS["grid"], lw=6,
                      label="Both guided directions reversed")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    ax.text(.01, .98, "Guided sign 56/60  ·  paired order 28/30  ·  signed control median wins 54/60",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    return fig


def draw_five_network_centres(ax, selection, matched_points):
    """Show the actual frame-5 calibration group means and their difference."""
    points = np.asarray(matched_points, dtype=float)
    low_ids = np.asarray(selection["low_ids"], dtype=int) - 60
    high_ids = np.asarray(selection["high_ids"], dtype=int) - 60
    other = np.setdiff1d(np.arange(20), np.r_[low_ids, high_ids])
    low = points[low_ids]
    high = points[high_ids]
    low_mean = low.mean(axis=0)
    high_mean = high.mean(axis=0)
    assert np.allclose(low_mean, selection["interpolated_low_mean"]["5"], atol=1e-10)
    assert np.allclose(high_mean, selection["interpolated_high_mean"]["5"], atol=1e-10)
    difference = high_mean - low_mean
    assert np.allclose(difference / np.linalg.norm(difference),
                       selection["directions"]["5"], atol=1e-10)

    ax.scatter(points[other, 0], points[other, 1], s=35, color=NEUTRAL,
               edgecolor="white", linewidth=.5, label="Other 10 networks", zorder=1)
    for group, mean, color in ((low, low_mean, MINUS), (high, high_mean, PLUS)):
        for point in group:
            ax.plot([point[0], mean[0]], [point[1], mean[1]],
                    color=color, lw=.9, alpha=.3, zorder=1)
    ax.scatter(low[:, 0], low[:, 1], s=53, color=MINUS,
               edgecolor="white", linewidth=.8, label="Low-p 5 networks", zorder=3)
    ax.scatter(high[:, 0], high[:, 1], s=53, color=PLUS,
               edgecolor="white", linewidth=.8, label="High-p 5 networks", zorder=3)
    ax.annotate("", xy=high_mean, xytext=low_mean,
                arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": INK,
                            "mutation_scale": 18, "shrinkA": 1, "shrinkB": 12}, zorder=6)
    ax.scatter(*low_mean, marker="X", s=150, color=MINUS,
               edgecolor=INK, linewidth=.65, label="Low-p average (5 networks)", zorder=5)
    ax.scatter(*high_mean, marker="X", s=150, color=PLUS,
               edgecolor=INK, linewidth=.65, label="High-p average (5 networks)", zorder=5)
    ax.annotate("toward higher p", .5 * (low_mean + high_mean),
                xytext=(6, 9), textcoords="offset points", fontsize=9, color=INK)
    ax.set(xlabel="Raw latent z₀", ylabel="Raw latent z₁", aspect="equal",
           title="ID 90 · frame 5, same compression")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)


def plot_five_network_centres(selection, matched_points):
    """Compact standalone rendering of the same matched frame-5 calibration panel."""
    fig, ax = plt.subplots(figsize=(7.2, 5.5), constrained_layout=True)
    draw_five_network_centres(ax, selection, matched_points)
    return fig


def plot_direction_mechanism(selection, matched_points, projections):
    """Frame-5 matched calibration group means beside five-frame edit projections."""
    frames = (1, 5, 10, 20, 50)
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 5.1), constrained_layout=True)
    ax, score = axes
    draw_five_network_centres(ax, selection, matched_points)

    for sign, color, label in ((1, PLUS, "Higher-p edit"), (-1, MINUS, "Lower-p edit")):
        rows = projections.loc[projections.trajectory_id.eq(90) & projections.polarity.eq(sign)]
        vals = [float(rows.loc[rows.frame.eq(f), "signed_projection"].iloc[0]) for f in frames]
        score.plot(frames, vals, "-o", color=color, lw=1.8, ms=5, label=label)
        mean_score = float(rows.conditional_ae_delta_q.iloc[0]) * sign
        score.axhline(mean_score, color=color, lw=.9, linestyle=":")
    score.axhline(0, color=INK, lw=.8)
    score.set(xlabel="Observed frame", ylabel="Latent change toward requested direction",
              xticks=frames, title="ID 90 · local contributions to the five-frame objective")
    score.grid(axis="y", alpha=.3)
    score.legend(fontsize=8)
    score.text(.03, .04, "Dotted lines: five-frame mean.\nLate-frame contributions can oppose the mean.",
               transform=score.transAxes, fontsize=8, va="bottom")
    return fig


def plot_three_examples(graphs, designs, selections, effects):
    """Local frame-5 latent shifts beside amplified full-network and actual local edits."""
    from graph_utils import draw_graph, pyg_to_networkx, remove_periodic_edges

    ids = (90, 94, 98)
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 12.3), constrained_layout=True)
    for row, network_id in enumerate(ids):
        plus = designs[(network_id, 1)]
        minus = designs[(network_id, -1)]
        graph = pyg_to_networkx(graphs[network_id])
        plain = remove_periodic_edges(graph)
        xy = {node: np.asarray(data["pos"], dtype=float) for node, data in graph.nodes(data=True)}
        moves = {sign: {int(change["node_id"]): np.asarray(change["actual_delta_xy"], dtype=float)
                        for change in design["node_changes"]}
                 for sign, design in ((1, plus), (-1, minus))}

        latent = axes[row, 0]
        shifts = {sign: np.asarray(design["conditional_ae_latent_shift_by_frame"]["5"], dtype=float)
                  for sign, design in ((1, plus), (-1, minus))}
        d = np.asarray(selections[network_id]["directions"]["5"], dtype=float)
        reach = max(np.linalg.norm(v) for v in shifts.values())
        for sign, color in ((1, PLUS), (-1, MINUS)):
            v = shifts[sign]
            latent.annotate("", xy=v, xytext=(0, 0),
                            arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": color})
            latent.scatter(*v, s=28, color=color, zorder=4)
            latent.annotate("+" if sign == 1 else "−", v, xytext=(3, 2),
                            textcoords="offset points", color=color, fontsize=10)
        latent.annotate("", xy=d * reach * .9, xytext=(0, 0),
                        arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": INK})
        latent.text(*(d * reach * 1.02), "d₅", color=INK, fontsize=9)
        latent.scatter([0], [0], marker="x", color=INK, s=45, zorder=5)
        extent = max(abs(np.r_[list(shifts.values()), [d * reach * 1.1]]).max(), 1e-4) * 1.55
        latent.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal",
                   xlabel="Conditional Δz₀ at frame 5", ylabel="Conditional Δz₁ at frame 5",
                   title=f"ID {network_id} · model edit (original motion held fixed)")
        latent.axhline(0, color=NEUTRAL, lw=.6)
        latent.axvline(0, color=NEUTRAL, lw=.6)
        latent.xaxis.set_major_locator(MaxNLocator(4))
        latent.yaxis.set_major_locator(MaxNLocator(4))

        full = axes[row, 1]
        draw_graph(graph, periodic_edges=False, node_color=NEUTRAL, node_size=4,
                   show_labels=False,
                   ax=full, show=False)
        for text in list(full.texts):
            text.remove()
        for collection in full.collections:
            collection.set_alpha(.25)
        for sign, color in ((1, PLUS), (-1, MINUS)):
            for node, delta in moves[sign].items():
                start = xy[node]
                full.annotate("", xy=start + 20 * delta, xytext=start,
                              arrowprops={"arrowstyle": "-|>", "lw": 1.5,
                                          "color": color, "alpha": .88})
        original_nodes = sorted(set(moves[1]) | set(moves[-1]))
        full.scatter([xy[n][0] for n in original_nodes],
                     [xy[n][1] for n in original_nodes],
                     s=12, color=INK, zorder=7)
        pair = effects.loc[effects.trajectory_id.eq(network_id) & effects.kind.eq("top")]
        base = float(pair.baseline_p_boundary_fit_10_50.iloc[0])
        pplus = float(pair.loc[pair.polarity.eq(1), "p_boundary_fit_10_50"].iloc[0])
        pminus = float(pair.loc[pair.polarity.eq(-1), "p_boundary_fit_10_50"].iloc[0])
        full.set(title=(f"Original network · arrows ×20\n"
                        f"p₀={base:+.4f}  p₊={pplus:+.4f}  p₋={pminus:+.4f}\n"
                        f"Δp₊={pplus-base:+.4f}  Δp₋={pminus-base:+.4f}"),
                 xlabel="Original x", ylabel="Original y", aspect="equal")
        full.grid(False)
        full.tick_params(labelsize=7)

        local = axes[row, 2]
        draw_graph(graph, periodic_edges=False, node_color=NEUTRAL, node_size=4,
                   show_labels=False,
                   ax=local, show=False)
        for text in list(local.texts):
            text.remove()
        for collection in local.collections:
            collection.set_alpha(.17)
        focus = max((node for node in moves[1] if plain.degree(node) > 0),
                    key=lambda node: np.linalg.norm(moves[1][node]))
        near = list(plain.neighbors(focus))
        for sign, color in ((1, PLUS), (-1, MINUS)):
            pos = {n: xy[n] + moves[sign].get(n, 0) for n in graph.nodes}
            for nbr in near:
                local.plot([pos[focus][0], pos[nbr][0]], [pos[focus][1], pos[nbr][1]],
                           color=color, lw=1.3, alpha=.8, zorder=4)
            local.scatter(*pos[focus], s=27, color=color, zorder=6)
        local.scatter(*xy[focus], s=31, marker="x", color=INK, zorder=7)
        radius = max([np.linalg.norm(xy[n] - xy[focus]) for n in near] + [.45]) * 1.28
        local.set(xlim=(xy[focus][0] - radius, xy[focus][0] + radius),
                  ylim=(xy[focus][1] - radius, xy[focus][1] + radius),
                  aspect="equal", xlabel="Original x", ylabel="Original y",
                  title=f"Node {focus} neighborhood · actual 1× edit")
        local.grid(False)
        local.tick_params(labelsize=7)
    handles = [Line2D([], [], color=PLUS, lw=2, label="Higher-p edit (+)"),
               Line2D([], [], color=MINUS, lw=2, label="Lower-p edit (−)"),
               Line2D([], [], marker="x", color=INK, linestyle="", label="Original")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    return fig
