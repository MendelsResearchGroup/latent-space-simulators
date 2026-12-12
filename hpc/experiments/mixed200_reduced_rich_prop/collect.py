"""Post-test aggregation only; never selects a checkpoint or design."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import common as M

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
P = json.loads((CODE / "protocol.json").read_text())


def main():
    final = json.loads((OUT / "final_test_completed.json").read_text())
    assert final["status"] == "completed"
    names = ["ae_reconstruction", "historical_prop20_s123"] + [
        f"{arm}_s{seed}" for arm in P["arms"] for seed in P["seeds"]]
    rows = []
    for name in names:
        file = OUT / "final_test" / name / "source_horizon_summary.csv"
        assert M.sha(file) == final["output_sha256"][name]["source_horizon_summary.csv"]
        table = pd.read_csv(file)
        assert len(table) == 3 * len(P["sources"]) * 3
        arm, seed = (name.rsplit("_s", 1) if name not in ("ae_reconstruction", "historical_prop20_s123")
                     else (name.replace("_s123", ""), "123" if name.endswith("_s123") else "123"))
        for _, row in table.iterrows():
            rows.append({"arm": arm, "seed": int(seed), **row.to_dict()})
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(OUT / "final_test_source_horizon_by_seed.csv", index=False)
    summary = by_seed.groupby(["arm", "cohort", "source", "horizon"], sort=True).agg(
        seed_count=("seed", "size"), finite_r2_seed_count=("p_ratio_r2", "count"),
        r2_mean=("p_ratio_r2", "mean"), r2_sample_sd=("p_ratio_r2", "std"),
        mae_mean=("p_ratio_mae", "mean"), mae_sample_sd=("p_ratio_mae", "std"),
        valid_sum=("valid", "sum"), total_sum=("total", "sum"),
        axial_span_mae_mean=("axial_span_mae", "mean"),
        transverse_span_mae_mean=("transverse_span_mae", "mean")).reset_index()
    assert len(summary) == (len(P["arms"]) + 2) * 3 * len(P["sources"]) * 3
    summary["fixed_single_seed"] = summary.arm.isin(("ae_reconstruction", "historical_prop20"))
    summary.to_csv(OUT / "final_test_source_horizon_seed_summary.csv", index=False)
    M.dump(OUT / "aggregate_completed.json", {
        "status": "completed", "final_test_receipt_sha256": M.sha(OUT / "final_test_completed.json"),
        "by_seed_sha256": M.sha(OUT / "final_test_source_horizon_by_seed.csv"),
        "summary_sha256": M.sha(OUT / "final_test_source_horizon_seed_summary.csv"),
        "ae_fixed_one_seed": True, "historical_reference_fixed_one_seed": True,
        "test_boundary": "100/source includes 20 formerly inspected development IDs and 80 genuinely fresh IDs"})


if __name__ == "__main__":
    main()
