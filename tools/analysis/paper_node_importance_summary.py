"""Audit and illustrate frozen within-motion node edits for the manuscript."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "notebooks/results/mini_temperature200_ae40_node_fixedk40"
OUT = ROOT / "notebooks/results/paper_node_importance_summary_v1"
FIGURES = ROOT / "notebooks/latent_space/paper/figures"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "hpc/experiments/mini_temperature200_frames500")]
from lss.plotting import apply_editorial_style  # noqa: E402


def bootstrap_ci(values: np.ndarray, seed: int = 20261028) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), (20000, len(values)))
    return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def load_pairs() -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison = pd.read_csv(RUN / "magnitude_motion_comparison_pooled40.csv")
    effects = pd.read_csv(RUN / "physical_effects_pooled40.csv")
    arms = comparison.query("objective == 'intra' and arm == 'nodes_only'").copy()
    physical = effects.query("objective == 'intra' and arm == 'nodes_only'").copy()
    assert len(arms) == 80 and arms.trajectory_id.nunique() == 40
    assert len(physical) == 880 and physical.valid.all()
    assert arms.groupby("trajectory_id").size().eq(2).all()
    assert (arms.top_valid.eq(1) & arms.top_total.eq(1) &
            arms.control_valid.eq(10) & arms.control_total.eq(10)).all()
    counts = physical.groupby(["trajectory_id", "polarity", "kind"]).size().unstack()
    assert counts["top"].eq(1).all() and counts["random"].eq(10).all()
    arms["paired_gain"] = arms.top_abs_delta_p - arms.control_median_abs_delta_p
    pairs = arms.groupby("trajectory_id", as_index=False).agg(
        guided=("top_abs_delta_p", "mean"),
        random_median=("control_median_abs_delta_p", "mean"),
        paired_gain=("paired_gain", "mean"),
        arms_won=("top_beats_control_median_abs_delta_p", "sum"),
    )
    pairs["cohort"] = np.where(pairs.trajectory_id.between(81, 90), "original10", "extension30")
    return arms, pairs


def audit_vectors() -> dict[str, int]:
    frozen = json.loads((RUN / "frozen_designs.json").read_text())
    fresh = frozen["fresh_conditions"]
    reused = json.loads((ROOT / "notebooks/results/mini_temperature200_ae40_node_joint10/frozen_designs.json").read_text())["conditions"]
    checked = 0
    for network_id in range(80, 120):
        rows = reused if 81 <= network_id <= 90 else fresh
        for sign in (-1, 1):
            selected = [r for r in rows if r["trajectory_id"] == network_id and
                        r["objective"] == "intra" and r["arm"] == "nodes_only" and
                        r["polarity"] == sign]
            guided = [r for r in selected if r["kind"] == "top"]
            controls = [r for r in selected if r["kind"] == "random"]
            assert len(guided) == 1 and len(controls) == 10
            top = np.asarray(guided[0]["delta_xy"])
            assert all(np.array_equal(top, np.asarray(r["delta_xy"])) for r in controls)
            assert all(len(r["node_ids"]) == len(guided[0]["node_ids"]) for r in controls)
            assert all(not set(r["node_ids"]) & set(guided[0]["node_ids"]) for r in controls)
            checked += len(controls)
    return {"fresh_networks": 30, "reused_networks": 10,
            "same_vector_control_arms_checked": checked}


def summarize(arms: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    result = {}
    for label, subset in (("original10", pairs.query("cohort == 'original10'")),
                          ("extension30", pairs.query("cohort == 'extension30'")),
                          ("pooled40", pairs)):
        a = arms[arms.trajectory_id.isin(subset.trajectory_id)]
        result[label] = {
            "networks": len(subset), "guided_valid_total": [len(a), len(a)],
            "random_valid_total": [10 * len(a), 10 * len(a)],
            "arms_guided_exceed_random_median": [int(a.top_beats_control_median_abs_delta_p.sum()), len(a)],
            "networks_both_arms_win": [int(subset.arms_won.eq(2).sum()), len(subset)],
            "mean_guided_abs_delta_p": float(subset.guided.mean()),
            "mean_random_median_abs_delta_p": float(subset.random_median.mean()),
            "mean_paired_gain": float(subset.paired_gain.mean()),
            "paired_gain_bootstrap_95": bootstrap_ci(subset.paired_gain.to_numpy()),
            "mean_ratio_guided_to_random_median": float(subset.guided.mean() / subset.random_median.mean()),
        }
    result["audit"] = audit_vectors()
    result["provenance"] = {
        "source_run": "mini_temperature200_ae40_node_fixedk40",
        "comparison_csv_sha256": hashlib.sha256((RUN / "magnitude_motion_comparison_pooled40.csv").read_bytes()).hexdigest(),
        "physical_effects_csv_sha256": hashlib.sha256((RUN / "physical_effects_pooled40.csv").read_bytes()).hexdigest(),
        "physical_estimator": "original fixed-side boundary strain OLS fit over frames 10–50 at 200 MD/frame",
        "statistical_unit": "network; both polarities averaged before bootstrap",
        "bootstrap": "20,000 percentile draws with replacement, RNG 20261028, per cohort",
        "control_intervention": "identical ordered displacement vectors transplanted to uniformly selected non-top eligible nodes; node degree and local environment not matched",
    }
    return result


def plot_network(ax, panel: str, network_id: int, pairs: pd.DataFrame, color: str) -> None:
    from matplotlib.collections import LineCollection

    # Draw directly from the frozen pristine LAMMPS export. Long straight
    # segments cross a periodic boundary and are omitted from the flat view.
    original_lmp = RUN / "frozen_inputs" / f"node_low_{network_id:05d}_000" / "network.lmp"
    lines = original_lmp.read_text().splitlines()
    xy = {}
    bonds = []
    section = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Atoms #"):
            section = "atoms"
            continue
        if stripped.startswith("Bonds #"):
            section = "bonds"
            continue
        if stripped and stripped[0].isalpha():
            section = ""
        parts = stripped.split()
        if section == "atoms" and len(parts) >= 7 and parts[0].isdigit():
            xy[int(parts[0]) - 1] = np.array([float(parts[4]), float(parts[5])])
        if section == "bonds" and len(parts) >= 4 and parts[0].isdigit():
            bonds.append((int(parts[2]) - 1, int(parts[3]) - 1))
    assert xy and bonds
    segments = [[xy[a], xy[b]] for a, b in bonds if np.linalg.norm(xy[a] - xy[b]) < 3.0]
    ax.add_collection(LineCollection(segments, colors="#aeb5b9", linewidths=.55, alpha=.65))
    all_xy = np.array(list(xy.values()))
    ax.scatter(all_xy[:, 0], all_xy[:, 1], s=2.8, color="#68747a", alpha=.7)
    designs = json.loads((RUN / "frozen_designs.json").read_text())["fresh_conditions"]
    edit = next(r for r in designs if r["trajectory_id"] == network_id and
                r["objective"] == "intra" and r["arm"] == "nodes_only" and
                r["kind"] == "top" and r["polarity"] == 1)
    for node, vector in zip(edit["node_ids"], edit["delta_xy"]):
        start = xy[node]
        delta = np.asarray(vector)
        ax.scatter(*start, s=19, color=color, zorder=5)
        ax.annotate("", xy=start + 12 * delta, xytext=start,
                    arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": color})
    row = pairs.set_index("trajectory_id").loc[network_id]
    ax.set(title=f"{panel}  ID {network_id} · mean |Δp| = {row.guided:.4f}",
           xlabel="Original x", ylabel="Original y", aspect="equal")
    ax.text(.02, .02, "Arrows show + edit ×12", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8, color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88})
    ax.grid(False)


def figure(pairs: pd.DataFrame) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(14.2, 5.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    colors = {"original10": "#9a7774", "extension30": "#276c86"}
    for cohort, group in pairs.groupby("cohort"):
        ax.scatter(1e3 * group.random_median, 1e3 * group.guided, s=34, color=colors[cohort],
                   alpha=.85, edgecolor="white", linewidth=.35,
                   label=f"{cohort.replace('10', ' 10').replace('30', ' 30')}")
    xmax = 1e3 * pairs.random_median.max() * 1.2
    ymax = 1e3 * pairs.guided.max() * 1.09
    ax.plot([0, xmax], [0, xmax], color="#898f92", lw=1, ls="--")
    ax.set(xlim=(0, xmax), ylim=(0, ymax),
           xlabel="Random placement |Δp| (×10⁻³)", ylabel="Guided placement |Δp| (×10⁻³)",
           title="a  Paired physical response by network")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.text(.97, .03, "equal response", transform=ax.transAxes,
            fontsize=8, va="bottom", ha="right", color="#747b7e")
    ax.grid(alpha=.2)
    extension = pairs.query("cohort == 'extension30'").sort_values("paired_gain")
    # Quartile examples show typical, nonextreme gains in the new cohort.
    ids = [int(extension.iloc[7].trajectory_id), int(extension.iloc[22].trajectory_id)]
    for i, network_id in enumerate(ids, start=1):
        plot_network(fig.add_subplot(gs[0, i]), "bc"[i - 1], network_id,
                     pairs, colors["extension30"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "node_importance_within_motion.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "node_importance_within_motion.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    (OUT / "figure_examples.json").write_text(json.dumps({"extension30_quartile_ids": ids,
        "selection": "8th and 23rd of 30 ranked by paired mean magnitude gain; display only"}, indent=2) + "\n")


def main() -> None:
    arms, pairs = load_pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OUT / "network_paired_effects.csv", index=False)
    summary = summarize(arms, pairs)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(pairs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
