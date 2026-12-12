"""Collect every predeclared array element, including failures."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fit_ablation import OUT, CODE, P, dump, sha, verify_code


def main() -> None:
    verify_code()
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    results = {}
    source_rows = []
    for index, (seed, arm) in enumerate((
        (seed, arm) for seed in P["seeds"] for arm in P["arms"]
    )):
        label = f"{arm}_s{seed}"
        folder = OUT / arm / f"s{seed}"
        receipt_path = folder / "fit_completed.json"
        failure_path = folder / "fit_failure.json"
        expected_job = ledger["jobs"]["fit"]["job_id"].replace("[]", f"[{index}]")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["status"] != "completed" or receipt["arm"] != arm or \
                    receipt["seed"] != seed or receipt["job_id"] != expected_job or \
                    receipt["protocol_sha256"] != sha(CODE / "protocol.json") or \
                    receipt["code_manifest_sha256"] != sha(CODE / "manifest.json") or \
                    sha(folder / receipt["selected_checkpoint"]) != receipt["selected_checkpoint_sha256"]:
                raise ValueError(f"Fit provenance changed: {label}")
            selected = folder / "validation" / f"epoch_{receipt['selected_epoch']:03d}"
            if sha(selected / "check.json") != receipt["selected_check_sha256"]:
                raise ValueError(f"Selected check changed: {label}")
            if receipt["selected_output_sha256"] != receipt["selected_check"]["output_sha256"]:
                raise ValueError(f"Selected output hashes disagree: {label}")
            for name, digest in receipt["selected_check"]["output_sha256"].items():
                if sha(selected / (name + (".npz" if name.endswith("strain_curves") else ".csv"))) != digest:
                    raise ValueError(f"Selected validation CSV changed: {label}/{name}")
            summary = pd.read_csv(selected / "source_horizon_summary.csv")
            if len(summary) != 6:
                raise ValueError(f"Source/horizon count changed: {label}")
            for _, row in summary.iterrows():
                source_rows.append({"arm": arm, "seed": seed, **row.to_dict()})
            results[label] = {"status": "completed", "job_id": receipt["job_id"],
                              "selected_epoch": receipt["selected_epoch"],
                              "selected_score": receipt["selected_score"],
                              "receipt_sha256": sha(receipt_path)}
        else:
            results[label] = {"status": "failed", "expected_job_id": expected_job,
                              "reason": json.loads(failure_path.read_text()) if failure_path.exists()
                              else "No fit completion or explicit selection-failure receipt"}
    target = OUT / "selected_validation_source_horizon.csv"
    if target.exists():
        raise FileExistsError(target)
    pd.DataFrame(source_rows).to_csv(target, index=False)
    aggregate = []
    for arm in P["arms"]:
        for source in P["sources"]:
            for horizon in P["validation"]["horizons"]:
                subset = [r for r in source_rows if r["arm"] == arm and
                          r["source"] == source and r["horizon"] == horizon]
                values = [float(r["ensemble_r2"]) for r in subset]
                aggregate.append({"arm": arm, "source": source, "horizon": horizon,
                    "finite_seed_count": sum(math.isfinite(v) for v in values),
                    "expected_seed_count": 2,
                    "p_ratio_r2_mean": float(np.mean(values)) if len(values) == 2 and
                        all(math.isfinite(v) for v in values) else np.nan,
                    "p_ratio_r2_sample_sd": float(np.std(values, ddof=1)) if len(values) == 2 and
                        all(math.isfinite(v) for v in values) else np.nan,
                    "valid_by_seed": ",".join(str(int(r["ensemble_valid"])) for r in subset),
                    "total_by_seed": ",".join(str(int(r["ensemble_total"])) for r in subset)})
    aggregate_path = OUT / "selected_validation_seed_summary.csv"
    pd.DataFrame(aggregate).to_csv(aggregate_path, index=False)
    ae_path = Path("/rg/mendels_prj/alexander.z/latent-space-simulators/notebooks/results/") / \
        "mixed200_max2k_thermal3_v1/analysis/source_horizon_summary.csv"
    ae = pd.read_csv(ae_path)
    ae = ae[ae["mode"].eq("ae_reconstruction")].copy()
    if len(ae) != 6 or set(ae["source"]) != set(P["sources"]) or \
            set(ae["horizon"]) != set(P["validation"]["horizons"]):
        raise ValueError("Frozen AE ceiling cohort changed")
    ae_target = OUT / "read_only_ae_ceiling_source_horizon.csv"
    ae.to_csv(ae_target, index=False)
    dump(OUT / "collection_receipt.json", {"status": "completed_with_failures" if
        any(r["status"] != "completed" for r in results.values()) else "completed",
        "job_id": os.environ.get("PBS_JOBID"), "arms": results,
        "selected_source_horizon_sha256": sha(target),
        "selected_seed_summary_sha256": sha(aggregate_path),
        "read_only_ae_ceiling_csv_sha256": sha(ae_path),
        "reported_ae_ceiling_sha256": sha(ae_target),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"), "final_test_used": False})


if __name__ == "__main__":
    main()
