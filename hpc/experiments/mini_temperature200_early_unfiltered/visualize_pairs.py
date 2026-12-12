"""Show all symmetric within-original p shifts without relabeling latent directions."""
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

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_early_unfiltered"
FIGURES = OUT / "visualizations"
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def one(table: pd.DataFrame, **filters) -> dict:
    selection = table
    for key, value in filters.items():
        selection = selection.loc[selection[key].eq(value)]
    require(len(selection) == 1, f"Expected one row for {filters}, got {len(selection)}")
    return selection.iloc[0].to_dict()


def main() -> None:
    protocol_path = OUT / "protocol.json"
    frozen_path = OUT / "frozen_designs.json"
    summary_path = OUT / "summary.json"
    logical_path = OUT / "logical_results.csv"
    physical_path = OUT / "physical_results.csv"
    protocol = read(protocol_path)
    frozen = read(frozen_path)
    summary = read(summary_path)
    require(frozen["status"] == "frozen_before_lammps" and
            frozen["protocol_sha256"] == sha(protocol_path) and
            summary["protocol_sha256"] == sha(protocol_path) and
            summary["frozen_designs_sha256"] == sha(frozen_path) and
            summary["logical_results_sha256"] == sha(logical_path) and
            summary["physical_results_sha256"] == sha(physical_path),
            "Frozen or collected input hash changed")
    ids = [int(key) for key in protocol["networks"]]
    require(ids == [80, 81, 82, 84, 90, 94, 95, 96], "Declared original order changed")
    logical = pd.read_csv(logical_path)
    physical = pd.read_csv(physical_path)
    require(len(logical) == 96 and len(physical) == 97 and
            bool(logical.physical_valid.all()), "Collected condition coverage changed")
    frozen_rows = {row["logical_condition_id"]: row for row in frozen["logical_conditions"]}
    require(len(frozen_rows) == 96 and set(frozen_rows) == set(logical.logical_condition_id),
            "Frozen logical condition identities changed")
    p0 = {}
    for index in ids:
        baseline = one(physical, trajectory_id=index, arm="baseline_reused")
        require(bool(baseline["physical_valid"]) and np.isfinite(baseline["p_boundary_fit_80_100"]),
                f"Invalid reused baseline: {index}")
        p0[index] = float(baseline["p_boundary_fit_80_100"])
    pairs = []
    for count in (4, 8):
        for amplitude in ("small", "large"):
            for index in ids:
                conditions = {}
                for orientation in ("forward", "reverse"):
                    row = one(logical, trajectory_id=index, arm="B_symmetric",
                              top_count=count, amplitude=amplitude,
                              orientation=orientation)
                    identity = frozen_rows[row["logical_condition_id"]]
                    require(identity["design_id"] == row["design_id"] and
                            identity["arm"] == "B_symmetric" and
                            identity["orientation"] == orientation and
                            bool(row["physical_valid"]) and
                            np.isfinite(row["p_boundary_fit_80_100"]) and
                            np.isfinite(row["p_delta_from_baseline"]),
                            f"Invalid frozen B-symmetric condition: {index}/{count}/{amplitude}/{orientation}")
                    require(abs(float(row["p_boundary_fit_80_100"]) - p0[index] -
                                float(row["p_delta_from_baseline"])) < 1e-10,
                            f"Baseline-relative p mismatch: {row['logical_condition_id']}")
                    conditions[orientation] = row
                forward = float(conditions["forward"]["p_delta_from_baseline"])
                reverse = float(conditions["reverse"]["p_delta_from_baseline"])
                pairs.append({"trajectory_id": index, "top_count": count,
                              "amplitude": amplitude, "baseline_p": p0[index],
                              "forward_delta_p": forward, "reverse_delta_p": reverse,
                              "opposite_p_signs": bool(forward * reverse < 0),
                              "forward_logical_id": conditions["forward"]["logical_condition_id"],
                              "reverse_logical_id": conditions["reverse"]["logical_condition_id"],
                              "forward_design_id": conditions["forward"]["design_id"],
                              "reverse_design_id": conditions["reverse"]["design_id"]})
    require(len(pairs) == 32 and len({row["forward_logical_id"] for row in pairs}) == 32 and
            len({row["reverse_logical_id"] for row in pairs}) == 32,
            "Expected 32 distinct frozen B-symmetric pairs (64 logical conditions)")
    expected = {(4, "small"): 8, (4, "large"): 6,
                (8, "small"): 8, (8, "large"): 6}
    for (count, amplitude), target in expected.items():
        group = [row for row in pairs if row["top_count"] == count and
                 row["amplitude"] == amplitude]
        observed = sum(row["opposite_p_signs"] for row in group)
        published = summary["direction_counts"][str(count)][amplitude]
        require(len(group) == 8 and observed == target and
                observed == published["B_p_straddles_baseline"] and
                published["originals_valid_all_arms"] == 8,
                f"Published symmetric p sign count changed: {count}/{amplitude}")
    all_delta = np.asarray([value for row in pairs for value in
                            (row["forward_delta_p"], row["reverse_delta_p"])])
    require(np.isfinite(all_delta).all(), "Nonfinite plotted p shift")
    extent = max(float(np.max(np.abs(all_delta))) * 1.12, 1e-6)
    apply_editorial_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), sharex=True, sharey=True)
    panel_counts = {}
    for row, count in enumerate((4, 8)):
        for column, amplitude in enumerate(("small", "large")):
            ax = axes[row, column]
            group = [item for item in pairs if item["top_count"] == count and
                     item["amplitude"] == amplitude]
            ax.axvline(0, color=PAPER_COLORS["slate"], lw=.95, zorder=0)
            for y, index in enumerate(ids):
                item = next(item for item in group if item["trajectory_id"] == index)
                forward, reverse = item["forward_delta_p"], item["reverse_delta_p"]
                ax.plot([forward, reverse], [y, y], lw=1.8,
                        color=PAPER_COLORS["light"], zorder=1)
                ax.scatter(forward, y, s=45, marker="o", color=PAPER_COLORS["red"], zorder=3)
                ax.scatter(reverse, y, s=39, marker="D", color=PAPER_COLORS["purple"], zorder=3)
            opposite = sum(item["opposite_p_signs"] for item in group)
            panel_counts[f"top{count}_{amplitude}"] = {"opposite": opposite, "total": 8}
            budget = "0.02" if amplitude == "small" else "0.10"
            ax.set_title(f"Top {count} · budget {budget} × median K · opposite p signs {opposite}/8",
                         loc="left", fontsize=10)
            ax.set_yticks(range(8), [f"ID {index} · p₀={p0[index]:+.3f}" for index in ids])
            ax.set_ylim(7.5, -.5)
            ax.set_xlim(-extent, extent)
            ax.grid(axis="x", alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Physical Δp from unchanged baseline · fitted frames 80–100")
    fig.suptitle("Within each original: symmetric edits along and against its early latent path",
                 x=.045, y=.985, ha="left", fontsize=17)
    fig.text(.045, .945,
             "Orange circles = forward along unit(z₁₀₀−z₀); purple diamonds = reverse. "
             "Each line joins the two measured p shifts; zero is the unchanged baseline.", fontsize=10)
    fig.subplots_adjust(left=.175, right=.975, top=.885, bottom=.09,
                        wspace=.13, hspace=.31)
    fig.text(.045, .025,
             "B-symmetric arm only: per-edge |ΔK| = min(a × median original K, 0.5 × original K), "
             "with matched ± edits. Latent forward/reverse has no assumed physical p polarity; "
             "all 32 declared pairs are shown.", fontsize=9)
    FIGURES.mkdir(exist_ok=True)
    image = FIGURES / "paired_within_delta_p_all32.png"
    fig.savefig(image, dpi=200)
    plt.close(fig)
    manifest = {"script_sha256": sha(Path(__file__)),
                "protocol_sha256": sha(protocol_path),
                "frozen_designs_sha256": sha(frozen_path),
                "summary_sha256": sha(summary_path),
                "logical_results_sha256": sha(logical_path),
                "physical_results_sha256": sha(physical_path),
                "figure": str(image.relative_to(ROOT)), "figure_sha256": sha(image),
                "arm": "B_symmetric", "network_ids": ids,
                "physical_p_fit_frames": [80, 100],
                "shared_delta_p_axis_half_range": extent,
                "panel_counts": panel_counts, "pairs": pairs,
                "direction_interpretation": "Forward is along frozen unit(z100-z0), reverse is against it; neither names an expected physical p sign."}
    manifest_path = FIGURES / "paired_within_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                        allow_nan=False) + "\n")
    print(json.dumps({"figure": str(image), "figure_sha256": sha(image),
                      "manifest_sha256": sha(manifest_path),
                      "opposite_p_signs": panel_counts}, indent=2))


if __name__ == "__main__":
    main()
