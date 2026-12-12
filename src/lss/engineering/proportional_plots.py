"""Paired physical responses for gradient allocation and matched sign controls."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from lss.plotting import PAPER_COLORS, apply_editorial_style


def allocation_comparison(pairs, original_p, metric: str):
    """Render every declared pair; failed pairs remain visible as crosses."""
    columns = {"p": ("forward_delta_p", "reverse_delta_p"),
               "q": ("q_forward", "q_reverse")}
    forward, reverse = columns[metric]
    ids = list(original_p)
    if len(ids) != 8 or len(pairs) != 64:
        raise ValueError("Expected eight originals and 64 paired settings")
    values = pairs[[forward, reverse]].to_numpy(float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("No finite physical response to plot")
    extent = max(float(np.max(np.abs(finite))) * 1.15, 1e-12)
    apply_editorial_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True, sharey=True)
    arms = (("P_proportional", "Gradient", PAPER_COLORS["red"], -.13),
            ("S_matched_sign", "Sign control", PAPER_COLORS["blue"], .13))
    for row, count in enumerate((4, 8)):
        for col, amplitude in enumerate(("small", "large")):
            ax = axes[row, col]
            ax.axvline(0, color=PAPER_COLORS["slate"], lw=1)
            subtitles = []
            for arm, label, color, offset in arms:
                group = pairs.loc[(pairs.arm == arm) & (pairs.top_count == count)
                                  & (pairs.amplitude == amplitude)]
                if len(group) != 8 or set(group.trajectory_id) != set(ids):
                    raise ValueError("Incomplete comparison panel")
                valid_count = correct = 0
                for y, index in enumerate(ids):
                    item = group.loc[group.trajectory_id == index].iloc[0]
                    if not bool(item.pair_valid):
                        ax.scatter(0, y + offset, marker="x", color=color)
                        continue
                    f, r = float(item[forward]), float(item[reverse])
                    if not np.isfinite([f, r]).all():
                        raise ValueError("Valid pair contains nonfinite response")
                    valid_count += 1
                    correct += (f * r < 0) if metric == "p" else (f > 0 > r)
                    ax.plot([f, r], [y + offset] * 2, color=color, alpha=.4, lw=1.5)
                    ax.scatter(f, y + offset, color=color, marker="o", s=35, zorder=3)
                    ax.scatter(r, y + offset, color=color, marker="D", s=30, zorder=3)
                subtitles.append(f"{label} {correct}/{valid_count}")
            interpretation = "opposite p signs" if metric == "p" else "intended q signs"
            ax.set_title(f"Top {count} · {amplitude} budget\n{interpretation}: "
                         + "; ".join(subtitles), loc="left", fontsize=10)
            ax.set_yticks(range(8), [f"ID {i}  p₀={original_p[i]:+.3f}" for i in ids])
            ax.set_ylim(7.6, -.6)
            ax.set_xlim(-extent, extent)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
            ax.grid(axis="x", alpha=.2)
    xlabel = "Physical Δp relative to original" if metric == "p" else "Extra-motion projection q onto original motion"
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, labelpad=12)
    fig.suptitle("Within-trajectory AE20 · proportional gradients versus matched sign edits",
                 x=.04, y=.985, ha="left", fontsize=16)
    fig.text(.04, .945, "Orange = proportional gradient; blue = sign control. Circles = forward; diamonds = reverse. × = failed pair.", fontsize=10)
    fig.subplots_adjust(left=.17, right=.98, top=.865, bottom=.11, wspace=.18, hspace=.37)
    fig.text(.04, .025, "Same selected edges and achieved total |ΔK| in each comparison. A common step limit preserves gradient ratios.\n"
             "p: boundary-strain fits over frames 80–100; q: nonaffine motion over frames 1–100. Forward has no assumed p sign.", fontsize=9)
    return fig
