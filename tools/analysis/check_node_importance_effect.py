"""Check the meaning and sensitivity of frozen node-importance effect ratios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_node_importance_summary import load_pairs


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "notebooks/results/mini_temperature200_ae40_node_fixedk40"
SUMMARY = ROOT / "notebooks/results/paper_node_importance_summary_v1/summary.json"
OUT = ROOT / "notebooks/results/paper_node_importance_preview_v1/meaning_audit.json"
SEED = 20261031
DRAWS = 20_000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ci(values: np.ndarray, statistic: str, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), (DRAWS, len(values)))]
    draws = sampled.mean(axis=1) if statistic == "mean" else np.median(sampled, axis=1)
    return [float(x) for x in np.quantile(draws, [.025, .975])]


def main() -> None:
    arms, pairs = load_pairs()
    effects_path = RUN / "physical_effects_pooled40.csv"
    comparison_path = RUN / "magnitude_motion_comparison_pooled40.csv"
    saved = json.loads(SUMMARY.read_text())
    assert sha(effects_path) == saved["provenance"]["physical_effects_csv_sha256"]
    assert sha(comparison_path) == saved["provenance"]["comparison_csv_sha256"]
    effects = pd.read_csv(effects_path).query("objective == 'intra' and arm == 'nodes_only'")
    assert len(effects) == 880 and effects.valid.all() and effects.trajectory_id.nunique() == 40
    assert pairs.random_median.gt(0).all()
    assert set(pairs.trajectory_id) == set(range(80, 120))

    # Each arm has one guided design and ten random placements. Percentile is
    # the fraction of controls strictly below the guided absolute response.
    percentile_rows = []
    indexed = arms.set_index(["trajectory_id", "polarity"])
    for (network_id, polarity), group in effects.groupby(["trajectory_id", "polarity"]):
        guided = group.loc[group.kind.eq("top"), "abs_delta_p_boundary_fit_10_50"]
        random = group.loc[group.kind.eq("random"), "abs_delta_p_boundary_fit_10_50"]
        assert len(guided) == 1 and len(random) == 10
        arm = indexed.loc[(network_id, polarity)]
        np.testing.assert_allclose(float(guided.iloc[0]), float(arm.top_abs_delta_p), rtol=0, atol=1e-15)
        np.testing.assert_allclose(float(random.median()), float(arm.control_median_abs_delta_p), rtol=0, atol=1e-15)
        percentile_rows.append((network_id, polarity, float((random < guided.iloc[0]).mean())))
    percentile = pd.DataFrame(percentile_rows, columns=["trajectory_id", "polarity", "fraction_random_below_guided"])
    network_percentile = percentile.groupby("trajectory_id").fraction_random_below_guided.mean()
    pairs = pairs.assign(ratio=pairs.guided / pairs.random_median,
                         random_below_guided=pairs.trajectory_id.map(network_percentile))

    cohorts = {}
    for label, subset in (("original10", pairs.query("cohort == 'original10'")),
                          ("extension30", pairs.query("cohort == 'extension30'")),
                          ("pooled40", pairs)):
        subset = subset.sort_values("trajectory_id")
        ratio = subset.ratio.to_numpy()
        gain = subset.paired_gain.to_numpy()
        percentile_values = subset.random_below_guided.to_numpy()
        sorted_gain = subset.sort_values("paired_gain", ascending=False)
        drop = {}
        for n in (1, 3):
            kept = sorted_gain.iloc[n:]
            drop[f"largest_{n}"] = {
                "removed_network_ids": sorted_gain.head(n).trajectory_id.astype(int).tolist(),
                "remaining_networks": len(kept),
                "mean_paired_gain": float(kept.paired_gain.mean()),
                "positive_networks": int(kept.paired_gain.gt(0).sum()),
            }
        physical = effects[effects.trajectory_id.isin(subset.trajectory_id)]
        guided_n = int(physical.kind.eq("top").sum())
        random_n = int(physical.kind.eq("random").sum())
        assert guided_n == 2 * len(subset) and random_n == 20 * len(subset)
        ratio_of_means = float(subset.guided.mean() / subset.random_median.mean())
        np.testing.assert_allclose(ratio_of_means, saved[label]["mean_ratio_guided_to_random_median"], rtol=0, atol=1e-12)
        cohorts[label] = {
            "networks": len(subset), "guided_valid_total": [guided_n, guided_n],
            "random_valid_total": [random_n, random_n],
            "minimum_network_random_median": float(subset.random_median.min()),
            "per_network_ratio": {"min": float(ratio.min()), "q25": float(np.quantile(ratio, .25)),
                                  "median": float(np.median(ratio)), "q75": float(np.quantile(ratio, .75)),
                                  "max": float(ratio.max()), "mean": float(ratio.mean())},
            "ratio_of_cohort_means": ratio_of_means,
            "median_paired_gain": float(np.median(gain)),
            "mean_paired_gain": float(np.mean(gain)),
            "positive_paired_gain_networks": [int(np.sum(gain > 0)), len(gain)],
            "fraction_random_below_guided": {"median_across_networks": float(np.median(percentile_values)),
                                             "mean_across_networks": float(np.mean(percentile_values))},
            "drop_largest_gain_diagnostic": drop,
            "network_bootstrap_95": {
                "mean_paired_gain": ci(gain, "mean", SEED),
                "median_per_network_ratio": ci(ratio, "median", SEED),
                "mean_fraction_random_below_guided": ci(percentile_values, "mean", SEED),
            },
        }
    result = {
        "definitions": {
            "network_ratio": "mean over two signs of guided absolute delta p divided by mean over two signs of median absolute delta p across ten random controls",
            "ratio_of_cohort_means": "cohort mean guided absolute delta p divided by cohort mean sign-averaged random median; not the mean of network ratios",
            "paired_gain": "mean over two signs of guided absolute delta p minus sign-specific random-control median absolute delta p",
            "fraction_random_below_guided": "per sign, strict fraction of ten random absolute delta p values below guided; average signs within network",
            "bootstrap": f"{DRAWS} network resamples with replacement, RNG seed {SEED}; percentile 95% intervals",
        },
        "limitations": ["node-low networks only", "one frozen AE", "one paired thermal seed per network", "random controls match ordered displacement vectors but not node degree or local environment"],
        "source_sha256": {"effects": sha(effects_path), "comparison": sha(comparison_path),
                          "saved_summary": sha(SUMMARY), "physical_protocol": sha(RUN / "physical_protocol.json")},
        "cohorts": cohorts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: {key: value for key, value in cohort.items() if key in (
        "per_network_ratio", "ratio_of_cohort_means", "median_paired_gain", "positive_paired_gain_networks",
        "fraction_random_below_guided", "drop_largest_gain_diagnostic")}
        for name, cohort in cohorts.items()}, indent=2))


if __name__ == "__main__":
    main()
