"""Render frozen within-motion and between-trajectory physical edit outcomes."""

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


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes


OUT = Path(__file__).resolve().parent
WITHIN = ROOT / "notebooks/results/within_motion_mechanism_audit_v1/physical/decomposition_per_edit.csv"
BETWEEN_ORIGINAL = ROOT / "notebooks/results/ae40_matched_inter_direction_v1/physical_effects.csv"
BETWEEN_EXPANSION = ROOT / "notebooks/results/ae40_matched_inter_direction_expand30_v1/physical_effects.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    within = pd.read_csv(WITHIN).loc[lambda d: d.kind.eq("top")].copy()
    original = pd.read_csv(BETWEEN_ORIGINAL).loc[lambda d: d.kind.eq("top")].copy()
    expansion = pd.read_csv(BETWEEN_EXPANSION).loc[lambda d: d.kind.eq("top")].copy()
    between = pd.concat((original, expansion), ignore_index=True)
    for name, data in (("within", within), ("between", between)):
        assert len(data) == 80 and data.valid.all()
        assert set(data.polarity) == {-1, 1}
        assert data.groupby("polarity").trajectory_id.nunique().eq(40).all()
        assert data.groupby(["trajectory_id", "polarity"]).size().eq(1).all()
        assert set(data.trajectory_id) == set(range(80, 120))
        if name == "within":
            assert data.frames_fit.eq(41).all()
            assert data.p_error.abs().max() < 1e-12
        else:
            assert data.physical_valid.all() and data.geometry_valid.all()
            assert data.boundary_fit_valid_frames.eq(41).all()
            assert data.boundary_fit_total_frames.eq(41).all()
    assert set(within.loc[within.cohort.eq("reused_inspected10"), "trajectory_id"]) == set(range(81, 91))
    assert set(within.loc[within.cohort.eq("additional_development30"), "trajectory_id"]) == {80, *range(91, 120)}
    assert set(original.trajectory_id) == set(range(80, 90))
    assert set(expansion.trajectory_id) == set(range(90, 120))
    assert np.allclose(within.transverse_term + within.axial_term,
                       within.delta_p_recomputed, rtol=0, atol=1e-12)
    assert int(within.transverse_dominates.sum()) == 77
    assert int((within.loc[within.polarity.eq(1), "delta_p_recomputed"] > 0).sum()) == 36
    assert int((within.loc[within.polarity.eq(-1), "delta_p_recomputed"] < 0).sum()) == 35
    assert int((between.loc[between.polarity.eq(1), "delta_p"] > 0).sum()
               + (between.loc[between.polarity.eq(-1), "delta_p"] < 0).sum()) == 73
    return within, between


def jitter(ids: np.ndarray, *, group: int, width: float = .085) -> np.ndarray:
    # Stable across redraws and independent of each edit's physical response.
    rng = np.random.default_rng(20261102 + group)
    order = np.argsort(ids)
    offsets = np.empty(len(ids), dtype=float)
    offsets[order] = rng.uniform(-width, width, len(ids))
    return offsets


def main() -> None:
    within, between = verified_inputs()
    apply_editorial_style("light")
    blue, orange, purple = PAPER_COLORS["blue"], PAPER_COLORS["orange"], PAPER_COLORS["purple"]
    ink, slate = PAPER_COLORS["ink"], PAPER_COLORS["slate"]
    figure, (signed, parts) = plt.subplots(1, 2, figsize=(10.6, 4.5), layout="constrained")

    categories = (
        (within, -1, "Within\n−", blue, "delta_p_recomputed", {80, *range(91, 120)}),
        (within, 1, "Within\n+", blue, "delta_p_recomputed", {80, *range(91, 120)}),
        (between, -1, "Between\nlower-$p$", orange, "delta_p", set(range(90, 120))),
        (between, 1, "Between\nhigher-$p$", orange, "delta_p", set(range(90, 120))),
    )
    means = {}
    for index, (data, polarity, _, color, field, expanded_ids) in enumerate(categories):
        group = data.loc[data.polarity.eq(polarity)].sort_values("trajectory_id")
        values = group[field].to_numpy(float) * 1000
        xs = index + jitter(group.trajectory_id.to_numpy(int), group=index)
        expanded = group.trajectory_id.isin(expanded_ids).to_numpy()
        for mask, hollow in ((expanded, False), (~expanded, True)):
            signed.scatter(xs[mask], values[mask], s=22, marker="o",
                           facecolors="none" if hollow else color, edgecolors=color,
                           linewidths=.8, alpha=.55 if not hollow else .9, zorder=2)
        mean = float(values.mean())
        means["within_minus" if index == 0 else "within_plus" if index == 1
              else "between_lower" if index == 2 else "between_higher"] = mean / 1000
        signed.plot([index - .21, index + .21], [mean, mean], color=ink, linewidth=2.2, zorder=4)
    signed.axhline(0, color=slate, linewidth=.9, zorder=0)
    signed.set(xlim=(-.45, 3.45), ylim=(-8.3, 8.3), xticks=range(4),
               xticklabels=[item[2] for item in categories],
               ylabel=r"Physical $\Delta p$ ($\times 10^{-3}$)",
               title="a  Signed physical response")
    signed.text(.02, .03, "Within: no response calibration\nBetween: calibrated direction",
                transform=signed.transAxes, ha="left", va="bottom", fontsize=7.7, color=slate)
    signed.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor="none",
               markeredgecolor=slate, label="First 10 networks"),
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=slate,
               markeredgecolor=slate, label="Expansion 30"),
        Line2D([], [], color=ink, linewidth=2.2, label="Group mean"),
    ], loc="upper left", frameon=False, fontsize=7.6)
    style_axes(signed)

    contribution_means = {}
    for index, (polarity, label) in enumerate(((-1, "Within −"), (1, "Within +"))):
        group = within.loc[within.polarity.eq(polarity)].sort_values("trajectory_id")
        for offset, field, color, key in ((-.14, "transverse_term", purple, "transverse"),
                                          (.14, "axial_term", orange, "axial")):
            values = group[field].to_numpy(float) * 1000
            xs = index + offset + jitter(group.trajectory_id.to_numpy(int), group=10 + 2*index + (offset > 0), width=.045)
            parts.scatter(xs, values, s=18, marker="o", color=color, alpha=.32, zorder=2)
            mean = float(values.mean())
            contribution_means[f"{'minus' if polarity == -1 else 'plus'}_{key}"] = mean / 1000
            parts.plot([index + offset - .105, index + offset + .105], [mean, mean],
                       color=color, linewidth=3, zorder=4)
    parts.axhline(0, color=slate, linewidth=.9, zorder=0)
    parts.set(xlim=(-.45, 1.45), ylim=(-8.3, 8.3), xticks=[0, 1],
              xticklabels=["Within −", "Within +"],
              ylabel=r"Contribution to $\Delta p$ ($\times 10^{-3}$)",
              title="b  Change comes from y-response")
    parts.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markersize=6, color=purple,
               label="y-response contribution"),
        Line2D([], [], marker="o", linestyle="none", markersize=6, color=orange,
               label="x-compression contribution"),
    ], loc="upper left", frameon=False, fontsize=8)
    parts.text(.98, .03, "y-response dominates in 77/80 edits",
               transform=parts.transAxes, ha="right", va="bottom", fontsize=7.7, color=slate)
    style_axes(parts)

    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        figure.savefig(OUT / f"within_between_response.{extension}",
                       bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(figure)
    provenance = {
        "figure": "within_between_response.pdf",
        "sources_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                           (WITHIN, BETWEEN_ORIGINAL, BETWEEN_EXPANSION)},
        "output_sha256": {ext: sha256(OUT / f"within_between_response.{ext}") for ext in ("pdf", "png")},
        "protocol": "Frozen AE40 seed 123; node_low IDs 80–119; one paired physical thermal realization per network; fixed-K node edits; boundary strain-time OLS on frames 10–50",
        "within_first_ten_ids": [81, 90],
        "within_expansion_ids": [80, *range(91, 120)],
        "between_first_ten_ids": [80, 89],
        "between_expansion_ids": [90, 119],
        "panel_a": "Every guided physical delta-p; dots are networks with deterministic x-jitter, hollow=first 10, filled=expansion 30; horizontal ticks are arithmetic group means; no normalization or exclusions",
        "panel_b": "Within edits only; each faint dot is a network term, separate transverse and axial terms; horizontal ticks are arithmetic means; exact delta-p=transverse+axial",
        "within_direction": "Uncalibrated within-trajectory gradient sign; minus and plus are not p-labelled model objectives",
        "between_direction": "Response-calibrated lower-p/higher-p objective sign",
        "guided_valid_total": {"within_minus": [40, 40], "within_plus": [40, 40],
                               "between_lower": [40, 40], "between_higher": [40, 40]},
        "within_correct_by_direction": {"minus": 35, "plus": 36},
        "between_expected_sign_count": [73, 80],
        "transverse_dominates_count": [77, 80],
        "means_delta_p": means,
        "within_contribution_means": contribution_means,
    }
    (OUT / "within_between_response_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
