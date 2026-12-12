"""One gated, frozen inference pass over the declared 100/source test cohort."""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
import latent as L
import run as E
from history_graph_propagator import RollingHistoryGraphPropagator
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.experiment import resolve_train_val_test
from scoring import score_physical_paths

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
P = json.loads((CODE / "protocol.json").read_text())
H = E.imported("rich_historical_prop_focus", ROOT / P["frozen_helpers"]["prop_run"])


def freeze_gate():
    assert not (OUT / "final_test_completed.json").exists()
    prep = json.loads((OUT / "cache/receipt.json").read_text())
    assert prep["status"] == "completed" and prep["final_test_response_used"] is False
    assert prep["code_manifest_sha256"] == M.sha(CODE / "manifest.json")
    assert M.sha(ROOT / P["frozen_ae"]) == P["frozen_ae_sha256"]
    assert M.sha(ROOT / P["historical_reference_propagator"]) == P["historical_reference_propagator_sha256"]
    selections = {}
    for arm in P["arms"]:
        for seed in P["seeds"]:
            name = f"{arm}_s{seed}"
            folder = OUT / name
            fit = json.loads((folder / "fit_completed.json").read_text())
            frozen = json.loads((folder / "selected_frozen.json").read_text())
            assert fit["status"] == "completed" and frozen["status"] == "frozen_before_final_test"
            assert fit["selected_epoch"] == frozen["selected_epoch"]
            assert M.sha(folder / "best_response.pt") == fit["best_response_sha256"] == frozen["selected_checkpoint_sha256"]
            assert M.sha(folder / "fit_completed.json") == frozen["fit_completed_sha256"]
            assert M.sha(folder / "validation_history.json") == frozen["validation_history_sha256"]
            assert frozen["test_response_used"] is False
            selections[name] = {"job_id": fit["job_id"],
                "selected_epoch": fit["selected_epoch"],
                "selected_validation_score": fit["selected_validation_score"],
                "selected_checkpoint_sha256": frozen["selected_checkpoint_sha256"],
                "fit_completed_sha256": frozen["fit_completed_sha256"],
                "selected_frozen_sha256": M.sha(folder / "selected_frozen.json")}
    ledger = {"status": "all_six_selections_frozen_before_test_response_access",
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "historical_reference_propagator_sha256": P["historical_reference_propagator_sha256"],
        "prepared_receipt_sha256": M.sha(OUT / "cache/receipt.json"),
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "selections": selections}
    M.dump(OUT / "frozen_selection_ledger.json", ledger)
    return selections


def test_simulations():
    manifest_path = OUT / "raw_data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "complete"
    ids = list(range(100, 200))
    mixture = []
    for source in P["sources"]:
        item = manifest["datasets"][source]
        assert M.sha(Path(item["cache_path"])) == item["cache_sha256"]
        mixture.append({"name": source, "label": source, "path": item["cache_path"],
            "train_count": 0, "val_count": 100,
            "split_indices": {"train": [], "val": ids, "test": []}})
    spec = {"name": P["study"], "label": P["study"], "path": mixture[0]["path"],
        "dataset_name": P["study"], "source_name": P["study"],
        "coordinate_normalization": "position_normalization", "dataset_mixture": mixture}
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization",
              "edge_mode": "compact_stored"}
    train, val, test, _ = resolve_train_val_test(spec, params, split_seed=123)
    assert not train and not test and len(val) == 200
    for source in P["sources"]:
        assert [int(sim[0].source_sim_id) for sim in val if sim[0].source_name == source] == ids
    return val, manifest, M.sha(manifest_path)


def models():
    selected = {}
    for arm in P["arms"]:
        for seed in P["seeds"]:
            name = f"{arm}_s{seed}"
            path = OUT / name / "best_response.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = (make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
                if arm == "canonical" else RollingHistoryGraphPropagator(attention=arm == "history_attention"))
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            selected[name] = (model.eval().requires_grad_(False), checkpoint["stats"], "three_frame")
    historical = torch.load(ROOT / P["historical_reference_propagator"], map_location="cpu", weights_only=False)
    assert historical["selected_epoch"] == 59 and historical["selection_rule"] == "predeclared_terminal"
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    model.load_state_dict(historical["model_state_dict"], strict=True)
    selected["historical_prop20_s123"] = (model.eval().requires_grad_(False), historical["stats"], "two_frame")
    return selected


@torch.no_grad()
def predict(model, stats, kind, item, ae, norm):
    record = item["record"]
    if kind == "three_frame":
        window = item["z"][:3][None]
        context = item["context"][None]
        attention = isinstance(model, RollingHistoryGraphPropagator) and model.attention
        tokens, mask = E.tokens_for([item], [0], train=False) if attention else (None, None)
        standardized, encoded = E.context_features(model, context, tokens, mask, stats)
        future = []
        for _ in range(3, 201):
            following = E.step(model, window, standardized, stats, encoded, mask)
            future.append(following[0])
            window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        observed = 3
    else:
        previous, current = item["z"][0][None], item["z"][1][None]
        context = item["context"][None]
        future = []
        for _ in range(2, 201):
            following = H.step(model, 1, stats, previous, current, context)
            future.append(following[0])
            previous, current = current, following
        observed = 2
    decoded = L.decode_many(ae, norm, record, torch.stack(future))
    position = torch.cat((record["positions"][:observed], decoded), dim=0)
    truth = M.physical_truth(record)
    physical = M.physical_xy(record, position)
    physical[:observed] = truth[:observed]
    return record, truth, physical


def write_scores(name, paths, manifest):
    folder = OUT / "final_test" / name
    folder.mkdir(parents=True, exist_ok=False)
    all_rows = []
    all_summary = []
    groups = {"pooled100": lambda i: 100 <= i <= 199,
              "former_dev20": lambda i: 100 <= i <= 119,
              "fresh80": lambda i: 120 <= i <= 199}
    for group, include in groups.items():
        selected = [path for path in paths if include(path[0]["trajectory_id"])]
        assert len(selected) == 2 * {"pooled100": 100, "former_dev20": 20, "fresh80": 80}[group]
        rows, summary = score_physical_paths(selected, (100, 150, 200))
        rows.insert(0, "cohort", group)
        summary.insert(0, "cohort", group)
        all_rows.append(rows)
        all_summary.append(summary)
    rows = pd.concat(all_rows, ignore_index=True)
    summary = pd.concat(all_summary, ignore_index=True)
    rows["temperature_K"] = [float(manifest["datasets"][source]["records"][int(i)]["temperature_K"])
        for source, i in zip(rows.source, rows.trajectory_id)]
    rows.to_csv(folder / "per_network.csv", index=False)
    summary.to_csv(folder / "source_horizon_summary.csv", index=False)
    temperature = []
    for (cohort, source, temp, horizon), part in rows.groupby(["cohort", "source", "temperature_K", "horizon"]):
        from lss.dynamics.response_metrics import scalar_prediction_metrics
        metric = scalar_prediction_metrics(part.true_p_ratio, part.pred_p_ratio)
        temperature.append({"cohort": cohort, "source": source, "temperature_K": temp,
            "horizon": horizon, "p_ratio_r2": metric["p_ratio_r2"],
            "p_ratio_mae": metric["mae"], "valid": metric["valid"], "total": metric["total"]})
    pd.DataFrame(temperature).to_csv(folder / "temperature_horizon_summary.csv", index=False)
    return {n: M.sha(folder / n) for n in
        ("per_network.csv", "source_horizon_summary.csv", "temperature_horizon_summary.csv")}


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    selections = freeze_gate()  # No test response access above this line.
    sims, manifest, manifest_sha = test_simulations()
    ae, norm = E.D.load_ae(ROOT / P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    chosen = models()
    paths = {name: [] for name in ("ae_reconstruction", *chosen)}
    for sim in sims:
        record = M.prepare_record(sim)
        record["h0"] = L.static_reference(ae, norm, sim)
        z = L.encode_times(ae, norm, sim, list(range(201)))
        item = {"record": record, "z": z, "context": record["h0"].mean(0),
                "source": record["source"], "trajectory_id": record["trajectory_id"]}
        truth = M.physical_truth(record)
        recon = L.decode_many(ae, norm, record, z)
        paths["ae_reconstruction"].append((record, truth, M.physical_xy(record, recon)))
        for name, (model, stats, kind) in chosen.items():
            paths[name].append(predict(model, stats, kind, item, ae, norm))
    (OUT / "final_test").mkdir(exist_ok=False)
    hashes = {name: write_scores(name, values, manifest) for name, values in paths.items()}
    M.dump(OUT / "final_test_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "frozen_selection_ledger_sha256": M.sha(OUT / "frozen_selection_ledger.json"),
        "selected_checkpoint_sha256": {name: row["selected_checkpoint_sha256"] for name, row in selections.items()},
        "raw_data_manifest_sha256": manifest_sha, "output_sha256": hashes,
        "test_ids": [100, 199], "former_development_ids": [100, 119], "fresh_ids": [120, 199],
        "observed_frames": {name: ([0, 1] if name == "historical_prop20_s123" else [0, 1, 2])
            for name in chosen},
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
    import collect
    collect.main()
