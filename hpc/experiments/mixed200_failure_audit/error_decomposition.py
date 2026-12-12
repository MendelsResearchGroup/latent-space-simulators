"""Read-only validation error attribution; no fitting or checkpoint selection."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from lss.dynamics.response_metrics import scalar_prediction_metrics

OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_failure_audit/error_decomposition"
DATA = Path("/home/alexander.z/data/mini_temperature_200_1500frames_reduced_temperature/mixed")
SOURCES = {"node_mixed": "mini_node_optimized_200_500",
           "stiffness_mixed": "mini_stiff_optimized_200_1500"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(group):
    result = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
    valid = group.loc[np.isfinite(group.true_p_ratio) & np.isfinite(group.pred_p_ratio)]
    for axis in ("axial", "transverse"):
        true = valid[f"true_{axis}_span"].to_numpy()
        pred = valid[f"pred_{axis}_span"].to_numpy()
        result[f"{axis}_span_mae"] = float(np.abs(pred - true).mean())
        result[f"{axis}_span_bias"] = float((pred - true).mean())
        result[f"{axis}_span_rmse"] = float(np.sqrt(np.mean((pred - true)**2)))
    result["p_sse"] = float(np.square(valid.pred_p_ratio - valid.true_p_ratio).sum())
    result["p_bias"] = float((valid.pred_p_ratio - valid.true_p_ratio).mean())
    result["p_rmse"] = float(np.sqrt(np.square(valid.pred_p_ratio - valid.true_p_ratio).mean()))
    if len(valid) > 1 and valid.true_p_ratio.std() > 0:
        result["prediction_target_std_ratio"] = float(valid.pred_p_ratio.std() / valid.true_p_ratio.std())
        result["prediction_on_target_slope"] = float(np.polyfit(valid.true_p_ratio, valid.pred_p_ratio, 1)[0])
    else:
        result["prediction_target_std_ratio"] = float("nan")
        result["prediction_on_target_slope"] = float("nan")
    return result


def main():
    inputs, metadata = {}, []
    for source, folder in SOURCES.items():
        path = DATA / folder / "manifest.json"
        inputs[str(path)] = sha(path)
        for record in json.loads(path.read_text())["records"]:
            if 60 <= record["source_index"] <= 99:
                metadata.append({"source": source, "trajectory_id": record["source_index"],
                                 "temperature_K": record["temperature_K"],
                                 "source_chunk": record["source_chunk"],
                                 "thermal_seed": record["thermal_seed"]})
    metadata = pd.DataFrame(metadata)
    assert len(metadata) == 80 and not metadata.duplicated(["source", "trajectory_id"]).any()
    tables, checkpoints = [], {}
    paths = {"ae_reconstruction": OLD / "validation_ae_per_network.csv"}
    receipt_path = OLD / "cache/receipt.json"
    inputs[str(receipt_path)] = sha(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    assert sha(paths["ae_reconstruction"]) == receipt["validation_ae_rows_sha256"]
    for arm in ("canonical", "history_mean", "history_attention"):
        for seed in (123, 456):
            name = f"{arm}_s{seed}"
            folder = OLD / name
            frozen_path = folder / "selected_frozen.json"
            frozen = json.loads(frozen_path.read_text())
            assert frozen["test_response_used"] is False
            history_path = folder / "validation_history.json"
            assert sha(history_path) == frozen["validation_history_sha256"]
            history = json.loads(history_path.read_text())
            check = next(x for x in history if x["epoch"] == frozen["selected_epoch"])
            path = folder / "validation" / f"epoch_{frozen['selected_epoch']:03d}" / "per_network.csv"
            assert sha(path) == check["per_network_sha256"]
            assert sha(folder / "best_response.pt") == frozen["selected_checkpoint_sha256"]
            paths[name] = path
            checkpoints[name] = {"selected_epoch": frozen["selected_epoch"],
                                 "checkpoint_sha256": frozen["selected_checkpoint_sha256"]}
            inputs[str(frozen_path)] = sha(frozen_path)
            inputs[str(history_path)] = sha(history_path)
    for name, path in paths.items():
        inputs[str(path)] = sha(path)
        table = pd.read_csv(path)
        assert len(table) == 80 * 3
        assert not table.duplicated(["source", "trajectory_id", "horizon"]).any()
        assert set(table.horizon) == {100, 150, 200}
        for source in SOURCES:
            assert set(table.loc[table.source.eq(source), "trajectory_id"]) == set(range(60, 100))
        table = table.merge(metadata, on=["source", "trajectory_id"], validate="many_to_one")
        table.insert(0, "model", name)
        table.loc[~table.true_valid, "true_p_ratio"] = np.nan
        table.loc[~table.pred_valid, "pred_p_ratio"] = np.nan
        table["p_error"] = table.pred_p_ratio - table.true_p_ratio
        table["p_squared_error"] = table.p_error**2
        # Oracle hybrid ratios isolate denominator and numerator errors. They
        # are post-fit attribution diagnostics, NOT autonomous predictions.
        table["hybrid_true_x_pred_y"] = -table.pred_transverse_span / table.true_axial_span
        table["hybrid_pred_x_true_y"] = -table.true_transverse_span / table.pred_axial_span
        table.loc[~table.true_valid, ["hybrid_true_x_pred_y", "hybrid_pred_x_true_y"]] = np.nan
        table.loc[table.pred_axial_span.abs().lt(.001), "hybrid_pred_x_true_y"] = np.nan
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    truth = combined.query("model == 'ae_reconstruction'").set_index(["source", "trajectory_id", "horizon"])
    for name, table in combined.groupby("model"):
        check = table.set_index(["source", "trajectory_id", "horizon"]).reindex(truth.index)
        assert np.allclose(check.true_axial_span, truth.true_axial_span, rtol=0, atol=1e-12)
        assert np.allclose(check.true_transverse_span, truth.true_transverse_span, rtol=0, atol=1e-12)
    source_rows, temperature_rows, hybrid_rows, concentration = [], [], [], []
    for (model, source, horizon), group in combined.groupby(["model", "source", "horizon"]):
        key = {"model": model, "source": source, "horizon": int(horizon)}
        summary = summarize(group)
        source_rows.append({**key, **summary})
        for temperature, piece in group.groupby("temperature_K"):
            row = {**key, "temperature_K": float(temperature), **summarize(piece)}
            row["fraction_of_source_sse"] = row["p_sse"] / summary["p_sse"] if summary["p_sse"] else 0.
            temperature_rows.append(row)
        for hybrid in ("hybrid_true_x_pred_y", "hybrid_pred_x_true_y"):
            hybrid_rows.append({**key, "hybrid": hybrid,
                                **scalar_prediction_metrics(group.true_p_ratio, group[hybrid])})
        ordered = group.dropna(subset=["p_squared_error"]).sort_values("p_squared_error", ascending=False)
        for count in (1, 3, 5, 10):
            concentration.append({**key, "top_networks": count,
                                  "sse_fraction": float(ordered.head(count).p_squared_error.sum() / summary["p_sse"]),
                                  "ids": ordered.head(count).trajectory_id.tolist(),
                                  "temperatures": ordered.head(count).temperature_K.tolist(),
                                  "valid": summary["valid"], "total": summary["total"]})
    ae = combined.query("model == 'ae_reconstruction'")[["source", "trajectory_id", "horizon", "p_squared_error"]]
    ae = ae.rename(columns={"p_squared_error": "ae_p_squared_error"})
    combined = combined.merge(ae, on=["source", "trajectory_id", "horizon"], validate="many_to_one")
    combined["extra_squared_error_over_ae"] = combined.p_squared_error - combined.ae_p_squared_error
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {"per_network.csv": combined,
               "source_horizon.csv": pd.DataFrame(source_rows),
               "temperature_horizon.csv": pd.DataFrame(temperature_rows),
               "oracle_error_attribution.csv": pd.DataFrame(hybrid_rows),
               "error_concentration.csv": pd.DataFrame(concentration)}
    for name, table in outputs.items():
        table.to_csv(OUT / name, index=False)
    provenance = {"question": "Where do frozen AE and propagator validation p-ratio errors occur?",
                  "split": "IDs60..99/source only", "horizons": [100, 150, 200],
                  "primary_horizon": 200, "sources": list(SOURCES),
                  "frozen_checkpoints": checkpoints,
                  "training_performed": False, "test_data_read": False,
                  "script_sha256": sha(Path(__file__)), "input_sha256": inputs,
                  "output_sha256": {name: sha(OUT / name) for name in outputs},
                  "caveat": "Temperature groups contain different networks; temperature associations are confounded with structure. Hybrid ratios use true physical spans solely for error attribution."}
    (OUT / "completed.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(outputs["source_horizon.csv"].query("horizon == 200").to_string(index=False))


if __name__ == "__main__":
    main()
