"""Audit saved validation CSVs and recover only the interrupted aggregation.

This never reruns an AE, propagator, trajectory loader, or physical estimator.
The original PBS failure and immutable code_v1 remain the evaluation record.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OUT = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
FROZEN = OUT / "code_v1"
RECOVERY = OUT / "aggregation_recovery"
MODES = ("ae_reconstruction", "attention_s123", "attention_s456")
SOURCES = ("node_mixed", "stiffness_mixed")
HORIZONS = (100, 150, 200)
IDS = tuple(range(60, 100))
ATOL = 1e-10


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def assert_close(name: str, actual: float, expected: float) -> None:
    if not np.isclose(actual, expected, rtol=0, atol=ATOL, equal_nan=True):
        raise ValueError(f"{name}: saved {actual}, recomputed {expected}")


def numeric_equal(a: pd.Series, b: pd.Series, label: str) -> None:
    if not np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0,
                       atol=1e-8, equal_nan=True):
        raise ValueError(f"Cross-mode truth differs: {label}")


def expected_keys() -> set[tuple[str, int, int]]:
    return {(source, network, horizon) for source in SOURCES
            for network in IDS for horizon in HORIZONS}


def check_group(group: pd.DataFrame, saved: pd.Series, mode: str, source: str,
                horizon: int) -> dict:
    true = group.true_p_ratio.to_numpy(float)
    pred = group.pred_p_ratio.to_numpy(float)
    finite_true = np.isfinite(true)
    finite_pred = np.isfinite(pred)
    valid = finite_true & finite_pred
    if not np.array_equal(group.true_valid.to_numpy(bool), finite_true) or not np.array_equal(
            group.pred_valid.to_numpy(bool), finite_pred):
        raise ValueError(f"Validity flags disagree with finite p-ratios: {mode}/{source}/{horizon}")
    target = true[valid]
    estimate = pred[valid]
    denominator = float(np.square(target - target.mean()).sum()) if len(target) else 0.0
    r2 = float(1 - np.square(target - estimate).sum() / denominator) if denominator > 0 else np.nan
    mae = float(np.abs(target - estimate).mean()) if len(target) else np.nan
    counts = {"valid": int(valid.sum()), "total": len(group),
              "true_valid": int(finite_true.sum()),
              "pred_nonfinite": int((~finite_pred).sum())}
    for field, value in (("p_ratio_r2", r2), ("p_ratio_mae", mae)):
        assert_close(f"{mode}/{source}/{horizon}/{field}", float(saved[field]), value)
    for field, value in counts.items():
        if int(saved[field]) != value:
            raise ValueError(f"Saved {field} disagrees: {mode}/{source}/{horizon}")
    for axis in ("axial", "transverse"):
        a = group[f"true_{axis}_span"].to_numpy(float)
        b = group[f"pred_{axis}_span"].to_numpy(float)
        mask = np.isfinite(a) & np.isfinite(b)
        span_mae = float(np.abs(a[mask] - b[mask]).mean()) if mask.any() else np.nan
        assert_close(f"{mode}/{source}/{horizon}/{axis}_span_mae",
                     float(saved[f"{axis}_span_mae"]), span_mae)
        if int(saved[f"{axis}_span_valid"]) != int(mask.sum()):
            raise ValueError(f"Saved {axis} span count disagrees: {mode}/{source}/{horizon}")
    finite_trajectory_count = int(group.complete_201_finite_prediction.sum())
    if int(saved.complete_201_finite_prediction) != finite_trajectory_count:
        raise ValueError(f"Saved finite-201 count disagrees: {mode}/{source}/{horizon}")
    return {"source": source, "horizon": horizon, "p_ratio_r2": r2,
            "p_ratio_mae": mae, **counts,
            "complete_201_finite_prediction": finite_trajectory_count}


def main() -> None:
    protocol = json.loads((FROZEN / "protocol.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    if ledger["jobs"][0]["job_id"] != "4820704.zeus-master" or \
            ledger["code_manifest_sha256"] != sha(FROZEN / "manifest.json"):
        raise ValueError("Wrong failed evaluation job or frozen code manifest")
    for filename, expected in manifest.items():
        if sha(FROZEN / filename) != expected:
            raise ValueError(f"Frozen code changed: {filename}")
    input_hashes = {}
    for name, item in protocol["frozen_inputs"].items():
        path = Path(item["path"])
        if not path.is_absolute():
            path = ROOT / path
        actual = sha(path)
        if actual != item["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
        input_hashes[name] = actual
    manifest_hashes = {}
    for name, item in protocol["new_manifests"].items():
        actual = sha(Path(item["path"]))
        if actual != item["sha256"]:
            raise ValueError(f"New-data manifest changed: {name}")
        manifest_hashes[name] = actual

    tables, summaries, output_hashes, checked = {}, {}, {}, []
    required = expected_keys()
    for mode in MODES:
        folder = OUT / mode
        row_path = folder / "per_network.csv"
        summary_path = folder / "source_horizon_summary.csv"
        rows = pd.read_csv(row_path)
        summary = pd.read_csv(summary_path)
        if len(rows) != 240 or len(summary) != 6:
            raise ValueError(f"Saved cohort cardinality differs: {mode}")
        keys = list(zip(rows.source, rows.trajectory_id, rows.horizon))
        if len(set(keys)) != len(keys) or set(keys) != required:
            raise ValueError(f"Saved cohort identity differs: {mode}")
        summary_keys = list(zip(summary.source, summary.horizon))
        if len(set(summary_keys)) != 6 or set(summary_keys) != set((s, h) for s in SOURCES for h in HORIZONS):
            raise ValueError(f"Summary identity differs: {mode}")
        if set(rows["mode"]) != {mode} or set(summary["mode"]) != {mode}:
            raise ValueError(f"Mode label differs: {mode}")
        if mode == "ae_reconstruction":
            if not rows.seed.isna().all() or not summary.seed.isna().all():
                raise ValueError("AE seed label differs")
        elif set(rows.seed) != {int(mode[-3:])} or set(summary.seed) != {int(mode[-3:])}:
            raise ValueError(f"Propagator seed label differs: {mode}")
        for source in SOURCES:
            for network in IDS:
                triplet = rows.loc[(rows.source == source) & (rows.trajectory_id == network)]
                if len(triplet) != 3:
                    raise ValueError(f"Missing horizon: {mode}/{source}/{network}")
                for field in ("temperature_K", "thermal_seed", "source_chunk",
                              "trajectory_sha256", "complete_201_finite_prediction"):
                    if triplet[field].nunique(dropna=False) != 1:
                        raise ValueError(f"Per-trajectory metadata differs across horizons: {mode}/{source}/{network}/{field}")
        for source in SOURCES:
            for horizon in HORIZONS:
                group = rows.loc[(rows.source == source) & (rows.horizon == horizon)]
                saved = summary.loc[(summary.source == source) & (summary.horizon == horizon)]
                if len(group) != 40 or set(group.trajectory_id) != set(IDS) or len(saved) != 1:
                    raise ValueError(f"Source/horizon cardinality differs: {mode}/{source}/{horizon}")
                checked.append({"mode": mode, **check_group(group, saved.iloc[0], mode, source, horizon)})
        tables[mode] = rows.set_index(["source", "trajectory_id", "horizon"]).sort_index()
        summaries[mode] = summary.set_index(["source", "horizon"]).sort_index()
        output_hashes[mode] = {"per_network_sha256": sha(row_path),
                               "source_horizon_sha256": sha(summary_path)}

    ae = tables["ae_reconstruction"]
    for mode in MODES[1:]:
        other = tables[mode]
        for field in ("true_p_ratio", "true_axial_span", "true_transverse_span", "temperature_K"):
            numeric_equal(ae[field], other[field], field)
        for field in ("true_valid", "thermal_seed", "source_chunk", "trajectory_sha256"):
            if not ae[field].equals(other[field]):
                raise ValueError(f"Cross-mode identity differs: {mode}/{field}")
    aggregate = []
    for source in SOURCES:
        for horizon in HORIZONS:
            pair = [summaries[f"attention_s{seed}"].loc[(source, horizon)] for seed in (123, 456)]
            scores = np.asarray([float(row.p_ratio_r2) for row in pair])
            both_finite = bool(np.isfinite(scores).all())
            aggregate.append({"source": source, "horizon": horizon, "seeds": "123,456",
                              "finite_r2_seed_count": int(np.isfinite(scores).sum()),
                              "p_ratio_r2_seed_mean": float(scores.mean()) if both_finite else np.nan,
                              "p_ratio_r2_seed_sample_sd": float(scores.std(ddof=1)) if both_finite else np.nan,
                              "valid_counts_by_seed": ",".join(str(int(row.valid)) for row in pair),
                              "total_counts_by_seed": ",".join(str(int(row.total)) for row in pair),
                              "complete_201_finite_prediction_by_seed": ",".join(
                                  str(int(row.complete_201_finite_prediction)) for row in pair)})

    if RECOVERY.exists():
        raise FileExistsError(f"Recovery artifacts already exist: {RECOVERY}")
    RECOVERY.mkdir(parents=False, exist_ok=False)
    aggregate_path = RECOVERY / "attention_seed_summary.csv"
    pd.DataFrame(aggregate).to_csv(aggregate_path, index=False)
    receipt = {"status": "postprocess_recovery_only", "original_job_id": "4820704.zeus-master",
               "original_job_exit_status": 1, "original_job_remains_failed": True,
               "original_failure_log_sha256": sha(OUT / "4820704.zeus-master.log"),
               "no_model_or_physical_rescoring": True,
               "finite_201_flags_audited_for_csv_consistency_not_rerun_from_paths": True,
               "validation_ids_per_source": [60, 99], "horizons": list(HORIZONS),
               "per_mode_row_count": {mode: len(tables[mode]) for mode in MODES},
               "source_horizon_metrics": checked, "attention_seed_aggregate": aggregate,
               "saved_csv_sha256": output_hashes,
               "recovered_aggregate_sha256": sha(aggregate_path),
               "frozen_code_manifest_sha256": sha(FROZEN / "manifest.json"),
               "frozen_input_sha256": input_hashes,
               "new_manifest_sha256": manifest_hashes,
               "recovery_script_sha256": sha(Path(__file__))}
    receipt_path = RECOVERY / "recovery_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt_sha256": sha(receipt_path),
                      "aggregate": aggregate}, allow_nan=False))


if __name__ == "__main__":
    main()
