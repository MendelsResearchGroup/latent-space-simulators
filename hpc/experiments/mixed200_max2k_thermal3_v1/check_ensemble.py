"""Focused arithmetic and frozen-single-run parity checks; no physics jobs."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import evaluate_ensemble as V

fit_strain_curve = V.fit_strain_curve
score_strain_ensemble = V.score_strain_ensemble


def synthetic_curve(axial_slope: float, transverse_slope: float) -> np.ndarray:
    frame = np.arange(201, dtype=float)
    return np.column_stack((axial_slope * frame, transverse_slope * frame))


def main():
    V.verify_code_manifest()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.set_num_threads(2)
    horizons = (100, 150, 200)
    curves = np.stack([synthetic_curve(x, -p * x)
                       for x, p in ((.00002, .1), (.00004, .4), (.00008, .7))])
    mean, score = score_strain_ensemble(curves, horizons)
    separately = [fit_strain_curve(curve, 200)["p_ratio"] for curve in curves]
    expected = sum(x * p for x, p in ((2, .1), (4, .4), (8, .7))) / 14
    assert abs(score[200]["p_ratio"] - expected) < 1e-12
    assert abs(score[200]["p_ratio"] - np.mean(separately)) > .1
    assert np.array_equal(mean, curves.mean(axis=0))

    repeated = np.stack([curves[0]] * 3)
    repeated_mean, repeated_score = score_strain_ensemble(repeated, horizons)
    assert np.allclose(repeated_mean, curves[0], rtol=0, atol=1e-17)
    assert abs(repeated_score[200]["p_ratio"] - separately[0]) < 1e-12

    weak = np.stack([synthetic_curve(x, -.3 * x) for x in (.000001, .00001, .00001)])
    assert not fit_strain_curve(weak[0], 200)["valid"]
    _, weak_score = score_strain_ensemble(weak, horizons)
    assert weak_score[200]["valid"] and abs(weak_score[200]["p_ratio"] - .3) < 1e-12
    broken = repeated.copy()
    broken[2, 100, 0] = np.nan
    _, broken_score = score_strain_ensemble(broken, horizons)
    assert all(not broken_score[h]["valid"] for h in horizons)
    try:
        score_strain_ensemble(repeated[:2], horizons)
    except ValueError:
        pass
    else:
        raise AssertionError("A missing thermal seed was accepted")
    missing_rows, _ = V.score_network("node_mixed", 60, "ae_reconstruction",
                                      {904297: {"truth": repeated[0], "prediction": repeated[0],
                                                "complete_truth": True, "complete_prediction": True}},
                                      {"104729": "physics_failed", "224737": "missing_physics_receipt"})
    assert len(missing_rows) == 3 and all(not row["true_valid"] and not row["pred_valid"]
                                          for row in missing_rows)
    assert all(row["true_thermal_p_finite_count"] == 1 and
               row["pred_thermal_p_finite_count"] == 1 for row in missing_rows)
    asymmetric = {base: {"truth": repeated[0], "prediction": repeated[0],
                         "complete_truth": True, "complete_prediction": True}
                  for base in V.BASES}
    asymmetric[224737] = {**asymmetric[224737], "prediction": broken[2],
                          "complete_prediction": False}
    asymmetric_rows, _ = V.score_network("node_mixed", 60, "attention_s123", asymmetric, {})
    assert all(row["all_three_truth_complete"] and not row["all_three_prediction_complete"]
               and row["true_valid"] and not row["pred_valid"] for row in asymmetric_rows)

    manifests = V.validate_original_manifests()
    ae, norm, stats, props, _ = V.T.models()
    parity = {}
    for source in V.SOURCES:
        network = 60
        original = manifests[source]["records"][network]
        sim, digest = V.load_simulation(Path(original["trajectory"]), original["sha256"], source, network)
        assert digest == original["sha256"]
        for mode, pairs in V.model_curves(sim, ae, norm, stats, props).items():
            old = V.pd.read_csv(V.ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1" /
                                mode / "per_network.csv")
            parity[f"{source}/{mode}"] = V.parity_against_frozen(old, source, network, mode, pairs)
        del sim
    old_rows = {mode: V.pd.read_csv(V.ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1" /
                                   mode / "per_network.csv") for mode in V.MODES}
    mock_rows = []
    for mode, table in old_rows.items():
        for row in table.itertuples(index=False):
            removed = row.source == "node_mixed" and row.trajectory_id == 60
            mock_rows.append({"source": row.source, "trajectory_id": row.trajectory_id,
                              "mode": mode, "horizon": row.horizon,
                              "true_p_ratio": float("nan") if removed else row.true_p_ratio,
                              "pred_p_ratio": float("nan") if removed else row.pred_p_ratio,
                              "r0_pred_vs_mean_truth_p_ratio": float("nan") if removed else row.pred_p_ratio,
                              "all_three_complete": not removed})
    summary = V.summarize(V.pd.DataFrame(mock_rows), old_rows)
    subset = summary[(summary.source == "node_mixed") & summary.horizon.eq(200)]
    assert all(subset.common_valid == subset.ensemble_valid)
    assert all(np.isclose(subset.single_r0_common_valid_r2,
                          subset.ensemble_common_valid_r2, rtol=0, atol=1e-12))
    print(json.dumps({"status": "passed", "synthetic_ratio_of_mean": score[200]["p_ratio"],
                      "synthetic_mean_of_ratios": float(np.mean(separately)),
                      "weak_individual_invalid_mean_valid": True,
                      "missing_frame_rejects_full_ensemble": True,
                      "missing_seed_rejected_and_accounted": True,
                      "common_valid_cohort_pairing_checked": True,
                      "model_failure_preserves_complete_truth": True,
                      "r0_p_ratio_max_abs_by_source_mode": parity}, sort_keys=True))


if __name__ == "__main__":
    main()
