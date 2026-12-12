"""Preview a process-first Figure 5 from frozen node-importance artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import apply_editorial_style, style_axes  # noqa: E402
from paper_node_importance_summary import load_pairs  # noqa: E402

RUN = ROOT / "notebooks/results/mini_temperature200_ae40_node_fixedk40"
SUMMARY = ROOT / "notebooks/results/paper_node_importance_summary_v1/summary.json"
OUT = ROOT / "notebooks/results/paper_node_importance_preview_v1"
AUDIT = OUT / "meaning_audit.json"
NETWORK_ID = 97
GUIDED = "#bd7411"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network97() -> tuple[dict[int, np.ndarray], list[list[np.ndarray]]]:
    path = RUN / "frozen_inputs/node_low_00097_000/network.lmp"
    xy: dict[int, np.ndarray] = {}
    bonds: list[tuple[int, int]] = []
    section = ""
    for line in path.read_text().splitlines():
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
    assert len(xy) == 152 and len(bonds) == 433
    # Match the existing paper graph view: omit flat-view periodic crossings.
    segments = [[xy[a], xy[b]] for a, b in bonds if np.linalg.norm(xy[a] - xy[b]) < 3.0]
    return xy, segments


def base_graph(ax, xy: dict[int, np.ndarray], segments: list[list[np.ndarray]]) -> None:
    ax.add_collection(LineCollection(segments, colors="#aeb5b9", linewidths=.55, alpha=.65))
    coords = np.array([xy[i] for i in sorted(xy)])
    ax.scatter(coords[:, 0], coords[:, 1], s=5, color="#68747a", alpha=.7, zorder=2)
    ax.set(xlim=(-7.1, 7.1), ylim=(-7.1, 7.1), aspect="equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    style_axes(ax)


def main() -> None:
    arms, pairs = load_pairs()
    summary = json.loads(SUMMARY.read_text())
    audit = json.loads(AUDIT.read_text())
    selection_path = RUN / "stage1/network_00097/selection.json"
    gradients_path = RUN / "stage1/network_00097/node_gradients.csv"
    frozen_path = RUN / "frozen_designs.json"
    effects_path = RUN / "physical_effects_pooled40.csv"
    selection = json.loads(selection_path.read_text())
    gradients = pd.read_csv(gradients_path).query("objective == 'intra' and component == 'node'")
    effects = pd.read_csv(effects_path).query("trajectory_id == 97 and objective == 'intra' and arm == 'nodes_only'")
    designs = json.loads(frozen_path.read_text())["fresh_conditions"]
    def design(kind: str, polarity: int, trial: int) -> dict:
        matches = [r for r in designs if r["trajectory_id"] == NETWORK_ID and
                   r["objective"] == "intra" and r["arm"] == "nodes_only" and
                   r["kind"] == kind and r["polarity"] == polarity and r["trial"] == trial]
        assert len(matches) == 1
        return matches[0]
    guided = design("top", 1, -1)
    control = design("random", 1, 0)
    assert guided["delta_xy"] == control["delta_xy"]
    assert guided["node_ids"] == selection["selected_item_ids"]["intra"]["node"]
    assert selection["frames"] == [1, 5, 10, 20, 50]
    assert len(gradients) == selection["nodes_total"]
    assert len(effects) == 22 and effects.valid.all()
    assert len(arms) == 80 and len(pairs) == 40
    assert audit["source_sha256"]["effects"] == sha(effects_path)
    assert audit["source_sha256"]["comparison"] == sha(RUN / "magnitude_motion_comparison_pooled40.csv")
    xy, segments = network97()

    apply_editorial_style("light")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")

    base_graph(ax_a, xy, segments)
    movable = gradients.loc[~gradients.fixed]
    pts = np.array([xy[int(i)] for i in movable.item_id])
    heat = ax_a.scatter(pts[:, 0], pts[:, 1], c=movable.score, cmap="YlOrBr", s=18,
                        vmin=0, vmax=float(movable.score.max()), edgecolor="none", zorder=3)
    chosen = np.array([xy[i] for i in guided["node_ids"]])
    ax_a.scatter(chosen[:, 0], chosen[:, 1], s=95, facecolor="none", edgecolor=GUIDED,
                 linewidth=1.65, zorder=6)
    for node, vector in zip(guided["node_ids"], guided["delta_xy"]):
        start = xy[node]
        ax_a.annotate("", xy=start + 12 * np.asarray(vector), xytext=start,
                      arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": GUIDED})
    ax_a.set_title("a  Sensitivity and guided edit · ID 97", fontsize=11)
    ax_a.text(.02, .02, "Rings: selected · arrows: + edit ×12", transform=ax_a.transAxes,
              fontsize=7.8, color=GUIDED, ha="left", va="bottom",
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    cb = fig.colorbar(heat, ax=ax_a, orientation="horizontal", fraction=.06, pad=.03, shrink=.76)
    cb.set_ticks([0, .01, .02])
    cb.set_label("Sensitivity to along-path motion", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    pairs = pairs.assign(ratio=pairs.guided / pairs.random_median)
    cohorts = (("original10", 0, "#819097", "Original 10"),
               ("extension30", 1, "#276c86", "Extension 30"))
    for cohort, center, color, _ in cohorts:
        subset = pairs.query("cohort == @cohort").sort_values("trajectory_id")
        x = center + np.linspace(-.17, .17, len(subset))
        ax_b.scatter(x, subset.ratio, s=34, color=color, edgecolor="white",
                     linewidth=.45, alpha=.9, zorder=3)
        median = float(subset.ratio.median())
        np.testing.assert_allclose(median, audit["cohorts"][cohort]["per_network_ratio"]["median"], rtol=0, atol=1e-12)
        ax_b.plot([center - .20, center + .20], [median, median], color=color, lw=2.1, zorder=4)
    pooled_median = float(pairs.ratio.median())
    positive = int(pairs.ratio.gt(1).sum())
    np.testing.assert_allclose(pooled_median, audit["cohorts"]["pooled40"]["per_network_ratio"]["median"], rtol=0, atol=1e-12)
    assert [positive, len(pairs)] == audit["cohorts"]["pooled40"]["positive_paired_gain_networks"]
    ax_b.axhline(1, color="#677178", lw=1, ls="--", zorder=1)
    ax_b.set_yscale("log")
    ax_b.set(xlim=(-.43, 1.43), ylim=(.035, 16), xticks=[0, 1],
             xticklabels=["Original 10\nmedian 3.86×", "Extension 30\nmedian 2.66×"],
             ylabel="Guided / random effect (log scale)", title="b  Physical response ratio · all 40")
    ax_b.set_yticks([.1, .3, 1, 3, 10], labels=["0.1×", "0.3×", "1×", "3×", "10×"])
    ax_b.minorticks_off()
    ax_b.text(.5, .98, f"Pooled median {pooled_median:.2f}× · {positive}/40 above 1×\nAbove 1×: larger guided effect",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=8,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    style_axes(ax_b)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "preview.pdf", bbox_inches="tight")
    fig.savefig(OUT / "preview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    sources = {name: sha(path) for name, path in {
        "original_network_lmp": RUN / "frozen_inputs/node_low_00097_000/network.lmp",
        "stage1_selection": selection_path, "stage1_node_gradients": gradients_path,
        "frozen_designs": frozen_path, "physical_effects": effects_path,
        "comparison": RUN / "magnitude_motion_comparison_pooled40.csv", "summary": SUMMARY,
        "meaning_audit": AUDIT,
    }.items()}
    provenance = {
        "status": "preview_only", "network_id": NETWORK_ID,
        "example_selection": "Existing lower-quartile extension example from the original paper figure; no new performance selection",
        "sensitivity": "Saved frozen-AE local-tangent projected gradient; per-node mean norm over frames 1, 5, 10, 20, 50; top five of 96 movable nodes",
        "latent_path": "Unavailable in cached artifacts; no latent trajectory drawn",
        "display_polarity": 1,
        "guided_node_ids": guided["node_ids"], "random_trial0_node_ids": control["node_ids"],
        "same_ordered_delta_xy": True, "arrow_scale_for_display": 12,
        "visible_panels": ["network 97 sensitivity map with guided positive edit", "all-40 guided-to-random physical response ratio"],
        "panel_b_ratio": "Per network, mean guided absolute physical response over two polarities divided by mean of the two polarity-specific medians of ten random absolute responses each; same ordered edit vectors and budget",
        "panel_b_median_bar": "Cohort median of per-network ratios",
        "panel_b_above_one_count": [positive, len(pairs)],
        "physical_estimator": summary["provenance"]["physical_estimator"],
        "paired_gain_definition": "Mean over polarities of [guided |delta p| minus median of 10 random |delta p|] per network",
        "pooled40": summary["pooled40"], "extension30": summary["extension30"],
        "source_sha256": sources,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
