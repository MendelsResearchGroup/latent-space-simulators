"""Aggregate selected validation response across the two prespecified seeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OUT = ROOT / "notebooks/results/mixed200_max2k_history_only_v1/retry_v2"
PROTOCOL = json.loads((OUT / "code_v2/protocol.json").read_text())


def main() -> None:
    from run import sha, dump

    ledger = json.loads((OUT / "job_ledger.json").read_text())
    reports = {}
    for arm in PROTOCOL["arms"]:
        for seed in PROTOCOL["seeds"]:
            label = f"{arm}_s{seed}"
            folder = OUT / arm / f"s{seed}"
            receipt = json.loads((folder / "fit_completed.json").read_text())
            if receipt["status"] != "completed" or receipt["arm"] != arm or \
                    receipt["seed"] != seed or receipt["job_id"] != ledger["jobs"][label]["job_id"]:
                raise ValueError(f"Selected fit provenance changed: {label}")
            selected = folder / "validation" / f"epoch_{receipt['selected_epoch']:03d}"
            rows_path = selected / "per_network.csv"
            summary_path = selected / "source_horizon.csv"
            if sha(rows_path) != receipt["selected_per_network_sha256"] or \
                    sha(summary_path) != receipt["selected_source_horizon_sha256"]:
                raise ValueError(f"Selected response CSV changed: {label}")
            rows = pd.read_csv(rows_path)
            summary = pd.read_csv(summary_path)
            if len(rows) != 240 or len(summary) != 6:
                raise ValueError(f"Selected source/horizon cohort changed: {label}")
            reports[label] = summary
    aggregate = []
    for arm in PROTOCOL["arms"]:
        for source in PROTOCOL["sources"]:
            for horizon in PROTOCOL["validation"]["physical_horizons"]:
                selected = [reports[f"{arm}_s{seed}"].query(
                    "source == @source and horizon == @horizon").iloc[0]
                    for seed in PROTOCOL["seeds"]]
                values = [float(row.p_ratio_r2) for row in selected]
                aggregate.append({"arm": arm, "source": source, "horizon": horizon,
                                  "seeds": "123,456", "finite_seed_count": sum(np.isfinite(values)),
                                  "p_ratio_r2_mean": float(np.mean(values)) if np.isfinite(values).all() else np.nan,
                                  "p_ratio_r2_sample_sd": float(np.std(values, ddof=1))
                                  if np.isfinite(values).all() else np.nan,
                                  "valid_by_seed": ",".join(str(int(row.valid)) for row in selected),
                                  "total_by_seed": ",".join(str(int(row.total)) for row in selected)})
    target = OUT / "selected_validation_seed_summary.csv"
    if target.exists():
        raise FileExistsError("Selected validation aggregate already exists")
    pd.DataFrame(aggregate).to_csv(target, index=False)
    dump(OUT / "collection_receipt.json", {"status": "completed",
        "scope": "validation_frozen_AE2D60_selected_propagators_only",
        "selected_seed_summary_sha256": sha(target),
        "frozen_ae_source_horizon_sha256": PROTOCOL["frozen_transfer"]["ae_source_horizon_sha256"],
        "selected_fit_receipt_sha256": {label: sha(OUT / label.rsplit("_s", 1)[0] /
                                               f"s{label.rsplit('_s', 1)[1]}" /
                                               "fit_completed.json") for label in reports},
        "final_test_used": False})


if __name__ == "__main__":
    main()
