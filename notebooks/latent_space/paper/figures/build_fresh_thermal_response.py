"""Plot frozen fresh-structure physical response scores at frame 200."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes


DATA = ROOT / "notebooks/results/paper_fresh_structure30_v1/evaluation"
OUT = Path(__file__).resolve().parent
SOURCES = ("node_mixed", "stiffness_mixed")
MODES = ("ae_reconstruction", "latent_h8_s123", "latent_h8_s456")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    receipt = json.loads((DATA / "completed.json").read_text())
    assert receipt["fresh_structure_held_out_evaluation"] is True
    assert receipt["final_test_used"] is True
    assert receipt["failed_triplets"] == []
    for name in ("per_network", "source_horizon_summary", "model_seed_summary"):
        assert sha256(DATA / f"{name}.csv") == receipt["output_sha256"][name]

    rows = pd.read_csv(DATA / "per_network.csv")
    scores = pd.read_csv(DATA / "source_horizon_summary.csv")
    seed_scores = pd.read_csv(DATA / "model_seed_summary.csv")
    chosen = rows.loc[rows.horizon.eq(200) & rows["mode"].isin(MODES)].copy()
    assert len(chosen) == 2 * 30 * 3
    assert set(chosen.source) == set(SOURCES)
    assert chosen.replica_count.eq(3).all() and chosen.all_three_complete.all()
    assert chosen.true_valid.all() and chosen.pred_valid.all()
    assert chosen.groupby(["source", "mode"]).size().eq(30).all()
    for source in SOURCES:
        ids = chosen.loc[chosen.source.eq(source), "trajectory_id"]
        assert set(ids) == set(range(200, 230))
        for mode in MODES:
            part = chosen.loc[chosen.source.eq(source) & chosen["mode"].eq(mode)]
            summary = scores.loc[scores.source.eq(source) & scores.horizon.eq(200)
                                 & scores["mode"].eq(mode)].iloc[0]
            observed = part.true_p_ratio.to_numpy(float)
            predicted = part.pred_p_ratio.to_numpy(float)
            r2 = 1 - np.square(observed - predicted).sum() / np.square(observed - observed.mean()).sum()
            assert np.isclose(r2, float(summary.r2), rtol=0, atol=1e-12)
            assert (int(summary.valid), int(summary.total)) == (30, 30)

    apply_editorial_style("light")
    colors = {"ae_reconstruction": PAPER_COLORS["blue"],
              "latent_h8_s123": PAPER_COLORS["orange"],
              "latent_h8_s456": PAPER_COLORS["purple"]}
    markers = {"ae_reconstruction": "o", "latent_h8_s123": "^", "latent_h8_s456": "s"}
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    for column, source in enumerate(SOURCES):
        axis = axes[column]
        part = chosen.loc[chosen.source.eq(source)]
        values = np.r_[part.true_p_ratio.to_numpy(float), part.pred_p_ratio.to_numpy(float)]
        low, high = values.min(), values.max()
        margin = max(.06, .07 * (high - low))
        low, high = low - margin, high + margin
        axis.plot((low, high), (low, high), color=PAPER_COLORS["slate"],
                  linewidth=1, alpha=.7, zorder=0)
        for mode in MODES:
            subset = part.loc[part["mode"].eq(mode)]
            axis.scatter(subset.true_p_ratio, subset.pred_p_ratio,
                         s=31 if mode == "ae_reconstruction" else 27,
                         marker=markers[mode],
                         facecolors="none" if mode == "ae_reconstruction" else colors[mode],
                         edgecolors=colors[mode], linewidths=1.0 if mode == "ae_reconstruction" else .5,
                         alpha=.75, zorder=3 if mode == "ae_reconstruction" else 2)
        ae = scores.loc[scores.source.eq(source) & scores.horizon.eq(200)
                        & scores["mode"].eq("ae_reconstruction")].iloc[0]
        h8 = seed_scores.loc[seed_scores.source.eq(source) & seed_scores.horizon.eq(200)
                             & seed_scores.family.eq("h8_latent_primary")].iloc[0]
        assert h8.valid_by_seed == "30,30" and h8.total_by_seed == "30,30"
        axis.set(xlim=(low, high), ylim=(low, high),
                 xlabel="Measured physical $p$-ratio",
                 ylabel="Reconstructed or predicted $p$-ratio",
                 title=(f"{'a' if column == 0 else 'b'}  "
                        f"{'Node-optimized' if column == 0 else 'Stiffness-optimized'}"
                        f"\nAE $R^2$={ae.r2:.3f}; H8 $R^2$={h8.seed_mean_r2:.3f}±{h8.seed_sample_sd_r2:.3f}"))
        axis.set_aspect("equal", adjustable="box")
        style_axes(axis)

    legend = [
        Line2D([], [], marker="o", linestyle="none", markersize=6,
               markerfacecolor="none", markeredgecolor=colors["ae_reconstruction"],
               label="AE reconstruction · shared checkpoint"),
        Line2D([], [], marker="^", linestyle="none", markersize=6,
               markerfacecolor=colors["latent_h8_s123"], markeredgecolor=colors["latent_h8_s123"],
               label="H8 autonomous · seed 123"),
        Line2D([], [], marker="s", linestyle="none", markersize=6,
               markerfacecolor=colors["latent_h8_s456"], markeredgecolor=colors["latent_h8_s456"],
               label="H8 autonomous · seed 456"),
    ]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, 1.06),
                  ncol=3, frameon=False, fontsize=8.4)
    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        figure.savefig(OUT / f"fresh_thermal_response.{extension}", bbox_inches="tight",
                       facecolor="white", **kwargs)
    plt.close(figure)

    provenance = {
        "figure": "fresh_thermal_response.pdf",
        "fresh_final_test": True,
        "sources": list(SOURCES),
        "trajectory_ids_inclusive": [200, 229],
        "horizon_frames": 200,
        "cadence_md_steps": 200,
        "thermal_realizations_per_network": 3,
        "model_seeds": [123, 456],
        "modes": list(MODES),
        "valid_per_source_per_mode": "30/30",
        "estimator": "p=-OLS_slope_y/OLS_slope_x on the mean of three physical strain curves over frames 0–200; not endpoint p",
        "h8_selection": "Primary H8 frozen before fresh test physics and evaluation",
        "receipt_sha256": sha256(DATA / "completed.json"),
        "input_sha256": {name: sha256(DATA / f"{name}.csv") for name in
                         ("per_network", "source_horizon_summary", "model_seed_summary")},
        "output_sha256": {ext: sha256(OUT / f"fresh_thermal_response.{ext}") for ext in ("pdf", "png")},
    }
    (OUT / "fresh_thermal_response_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
