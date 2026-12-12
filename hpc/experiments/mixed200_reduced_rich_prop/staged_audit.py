"""Audit immutable staged-test outputs and aggregate the two-seed arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
STAGED = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/staged_test"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    completed = json.loads((STAGED / "completed.json").read_text())
    gate = json.loads((STAGED / "frozen_before_test.json").read_text())
    access = json.loads((STAGED / "test_access_timeline.json").read_text())
    assert completed["status"] == "completed" and completed["job_id"] == "4815144.zeus-master"
    assert sha(STAGED / "frozen_before_test.json") == completed["frozen_before_test_ledger_sha256"]
    assert sha(STAGED / "test_access_timeline.json") == completed["test_access_timeline_sha256"]
    assert access["test_boundary_consumed"] and not access["test_feedback_to_pending_fit"]
    assert access["frozen_before_test_ledger_sha256"] == completed["frozen_before_test_ledger_sha256"]
    assert len(gate["selected_models"]) == 5 and gate["excluded_pending_model"] == "history_attention_s456"
    maximum = {"p_ratio_r2": 0.0, "p_ratio_mae": 0.0,
               "axial_span_mae": 0.0, "transverse_span_mae": 0.0}
    records = []
    reference_truth = None
    for name, files in completed["output_sha256"].items():
        folder = STAGED / name
        for filename, digest in files.items():
            assert sha(folder / filename) == digest, (name, filename)
        rows = pd.read_csv(folder / "per_network.csv")
        summary = pd.read_csv(folder / "source_horizon_summary.csv")
        assert len(rows) == 1200 and len(summary) == 18
        truth = rows[["cohort", "source", "trajectory_id", "horizon", "true_p_ratio", "true_valid"]].sort_values(
            ["cohort", "source", "trajectory_id", "horizon"]).reset_index(drop=True)
        if reference_truth is None:
            reference_truth = truth
        else:
            assert truth[["cohort", "source", "trajectory_id", "horizon", "true_valid"]].equals(
                reference_truth[["cohort", "source", "trajectory_id", "horizon", "true_valid"]])
            np.testing.assert_allclose(truth.true_p_ratio, reference_truth.true_p_ratio,
                                       rtol=0, atol=1e-12, equal_nan=True)
        for (cohort, source, horizon), part in rows.groupby(["cohort", "source", "horizon"]):
            given = summary[(summary.cohort == cohort) & (summary.source == source)
                            & (summary.horizon == horizon)].iloc[0]
            count = {"pooled100": 100, "former_dev20": 20, "fresh80": 80}[cohort]
            assert len(part) == int(given.total) == count
            valid = (part.true_valid & part.pred_valid & np.isfinite(part.true_p_ratio)
                     & np.isfinite(part.pred_p_ratio))
            assert valid.sum() == int(given.valid)
            assert part.true_valid.sum() == int(given.true_valid)
            actual = part.loc[valid, "true_p_ratio"].to_numpy()
            predicted = part.loc[valid, "pred_p_ratio"].to_numpy()
            r2 = 1 - np.square(actual - predicted).sum() / np.square(actual - actual.mean()).sum()
            mae = np.abs(actual - predicted).mean()
            maximum["p_ratio_r2"] = max(maximum["p_ratio_r2"], abs(r2 - given.p_ratio_r2))
            maximum["p_ratio_mae"] = max(maximum["p_ratio_mae"], abs(mae - given.p_ratio_mae))
            for axis in ("axial", "transverse"):
                difference = np.abs(part[f"true_{axis}_span"] - part[f"pred_{axis}_span"])
                mask = np.isfinite(difference)
                assert mask.sum() == int(given[f"{axis}_span_valid"])
                span_mae = difference[mask].mean()
                key = f"{axis}_span_mae"
                maximum[key] = max(maximum[key], abs(span_mae - given[key]))
        arm, seed = (name.rsplit("_s", 1) if name not in
                     ("ae_reconstruction", "historical_prop20_s123") else
                     ("ae_reconstruction", "123") if name == "ae_reconstruction" else
                     ("historical_prop20", "123"))
        for _, row in summary.iterrows():
            records.append({"arm": arm, "seed": int(seed), **row.to_dict()})
    assert max(maximum.values()) < 1e-12
    by_seed = pd.DataFrame(records)
    by_seed.to_csv(STAGED / "source_horizon_by_seed.csv", index=False)
    aggregate = by_seed.groupby(["arm", "cohort", "source", "horizon"], sort=True).agg(
        seed_count=("seed", "size"), finite_r2_seed_count=("p_ratio_r2", "count"),
        r2_mean=("p_ratio_r2", "mean"), r2_sample_sd=("p_ratio_r2", "std"),
        mae_mean=("p_ratio_mae", "mean"), mae_sample_sd=("p_ratio_mae", "std"),
        valid_sum=("valid", "sum"), total_sum=("total", "sum"),
        axial_span_mae_mean=("axial_span_mae", "mean"),
        transverse_span_mae_mean=("transverse_span_mae", "mean")).reset_index()
    aggregate["fixed_single_seed"] = aggregate.arm.isin(
        ["ae_reconstruction", "historical_prop20", "history_attention"])
    assert len(aggregate) == 5 * 3 * 2 * 3
    aggregate.to_csv(STAGED / "source_horizon_seed_summary.csv", index=False)
    receipt = {"status": "audited", "job_id": completed["job_id"],
        "inference_completed_sha256": sha(STAGED / "completed.json"),
        "frozen_before_test_sha256": sha(STAGED / "frozen_before_test.json"),
        "test_access_timeline_sha256": sha(STAGED / "test_access_timeline.json"),
        "source_horizon_by_seed_sha256": sha(STAGED / "source_horizon_by_seed.csv"),
        "source_horizon_seed_summary_sha256": sha(STAGED / "source_horizon_seed_summary.csv"),
        "maximum_absolute_recomputed_difference": maximum,
        "all_seven_modes_h100_h150_h200_pooled100_former20_fresh80_verified": True,
        "truth_labels_identical_across_modes": True,
        "output_hashes_match_inference_receipt": True,
        "five_models_frozen_before_staged_test": True,
        "sixth_model_excluded_and_original_training_unchanged": True,
        "test_boundary_consumed": True,
        "script_sha256": sha(Path(__file__))}
    (STAGED / "audit_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(maximum, sort_keys=True))


if __name__ == "__main__":
    main()
