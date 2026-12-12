"""Inference-only 100/source test for five frozen fits plus fixed reference."""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import pandas as pd
import torch

import final_eval as F  # The original immutable rich-study code_v1 module.
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.response_metrics import scalar_prediction_metrics

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
STAGED = OUT / "staged_test"
P = json.loads((CODE / "staged_protocol.json").read_text())


def freeze_ledger():
    assert not (STAGED / "completed.json").exists()
    assert F.M.sha(F.CODE / "manifest.json") == P["frozen_rich_code_manifest_sha256"]
    assert F.M.sha(ROOT / F.P["frozen_ae"]) == P["frozen_ae_sha256"]
    assert F.M.sha(ROOT / F.P["historical_reference_propagator"]) == P["historical_prop20_sha256"]
    prep = json.loads((OUT / "cache/receipt.json").read_text())
    assert prep["status"] == "completed" and prep["final_test_response_used"] is False
    assert prep["code_manifest_sha256"] == P["frozen_rich_code_manifest_sha256"]
    models, frozen = {}, {}
    for name in P["frozen_models"]:
        arm, seed = name.rsplit("_s", 1)
        folder = OUT / name
        fit = json.loads((folder / "fit_completed.json").read_text())
        selection = json.loads((folder / "selected_frozen.json").read_text())
        assert fit["status"] == "completed" and selection["status"] == "frozen_before_final_test"
        assert fit["arm"] == selection["arm"] == arm and int(seed) == fit["seed"] == selection["seed"]
        assert fit["selected_epoch"] == selection["selected_epoch"]
        assert fit["selected_validation_score"] == selection["selection_validation_h200_mean_r2"]
        assert selection["test_response_used"] is False
        assert F.M.sha(folder / "fit_completed.json") == selection["fit_completed_sha256"]
        assert F.M.sha(folder / "validation_history.json") == selection["validation_history_sha256"]
        checkpoint = folder / "best_response.pt"
        assert F.M.sha(checkpoint) == fit["best_response_sha256"] == selection["selected_checkpoint_sha256"]
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert bundle["epoch"] == selection["selected_epoch"]
        model = (make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
                 if arm == "canonical" else F.RollingHistoryGraphPropagator(attention=arm == "history_attention"))
        model.load_state_dict(bundle["model_state_dict"], strict=True)
        models[name] = (model.eval().requires_grad_(False), bundle["stats"], "three_frame")
        frozen[name] = {"job_id": fit["job_id"], "selected_epoch": fit["selected_epoch"],
                        "checkpoint_sha256": selection["selected_checkpoint_sha256"],
                        "selection_receipt_sha256": F.M.sha(folder / "selected_frozen.json")}
    reference = torch.load(ROOT / F.P["historical_reference_propagator"], map_location="cpu", weights_only=False)
    assert reference["selected_epoch"] == 59 and reference["selection_rule"] == "predeclared_terminal"
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    model.load_state_dict(reference["model_state_dict"], strict=True)
    models[P["reference_model"]] = (model.eval().requires_grad_(False), reference["stats"], "two_frame")
    F.M.dump(STAGED / "frozen_before_test.json", {
        "status": "all_staged_models_frozen_before_test_response_access",
        "staged_protocol_sha256": F.M.sha(CODE / "staged_protocol.json"),
        "staged_code_manifest_sha256": F.M.sha(CODE / "manifest.json"),
        "frozen_rich_code_manifest_sha256": P["frozen_rich_code_manifest_sha256"],
        "frozen_ae_sha256": P["frozen_ae_sha256"],
        "historical_prop20_sha256": P["historical_prop20_sha256"],
        "prepared_receipt_sha256": F.M.sha(OUT / "cache/receipt.json"),
        "selected_models": frozen,
        "excluded_pending_model": P["excluded_pending_model"],
        "global_selection_timing": "Five selected checkpoints frozen before first staged test access; pending sixth fit remains on unchanged validation-only selection algorithm.",
        "original_final_gate_scope": "The original all-six freeze gate applies to its own later job, not this study-wide first test access.",
        "no_test_based_selection": True})
    return models


def score(name, paths, manifest):
    folder = STAGED / name
    folder.mkdir(exist_ok=False)
    cohort_ids = {"pooled100": range(100, 200), "former_dev20": range(100, 120),
                  "fresh80": range(120, 200)}
    rows_list, summary_list = [], []
    for cohort, ids in cohort_ids.items():
        chosen = [path for path in paths if path[0]["trajectory_id"] in ids]
        assert len(chosen) == 2 * len(ids)
        rows, summary = F.score_physical_paths(chosen, tuple(P["horizons"]))
        rows.insert(0, "cohort", cohort)
        summary.insert(0, "cohort", cohort)
        rows_list.append(rows)
        summary_list.append(summary)
    rows = pd.concat(rows_list, ignore_index=True)
    summary = pd.concat(summary_list, ignore_index=True)
    rows["temperature_K"] = [float(manifest["datasets"][source]["records"][int(i)]["temperature_K"])
        for source, i in zip(rows.source, rows.trajectory_id)]
    rows.to_csv(folder / "per_network.csv", index=False)
    summary.to_csv(folder / "source_horizon_summary.csv", index=False)
    temperature = []
    for (cohort, source, temp, horizon), part in rows.groupby(["cohort", "source", "temperature_K", "horizon"]):
        result = scalar_prediction_metrics(part.true_p_ratio, part.pred_p_ratio)
        temperature.append({"cohort": cohort, "source": source, "temperature_K": temp,
            "horizon": horizon, "p_ratio_r2": result["p_ratio_r2"],
            "p_ratio_mae": result["mae"], "valid": result["valid"], "total": result["total"]})
    pd.DataFrame(temperature).to_csv(folder / "temperature_horizon_summary.csv", index=False)
    return {name: F.M.sha(folder / name) for name in
        ("per_network.csv", "source_horizon_summary.csv", "temperature_horizon_summary.csv")}


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    assert STAGED.exists() and not (STAGED / "frozen_before_test.json").exists()
    models = freeze_ledger()  # All hashes committed before test data read.
    sims, manifest, manifest_sha = F.test_simulations()
    F.M.dump(STAGED / "test_access_timeline.json", {
        "status": "test_100_per_source_accessed_after_five_frozen_selections",
        "frozen_before_test_ledger_sha256": F.M.sha(STAGED / "frozen_before_test.json"),
        "raw_data_manifest_sha256": manifest_sha,
        "pending_sixth_fit": P["excluded_pending_model"],
        "pending_fit_training_and_selection_protocol_unchanged": True,
        "test_feedback_to_pending_fit": False,
        "test_boundary_consumed": True})
    ae, norm = F.E.D.load_ae(ROOT / F.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    paths = {name: [] for name in ("ae_reconstruction", *models)}
    for number, sim in enumerate(sims, start=1):
        record = F.M.prepare_record(sim)
        record["h0"] = F.L.static_reference(ae, norm, sim)
        z = F.L.encode_times(ae, norm, sim, list(range(201)))
        item = {"record": record, "z": z[:3], "context": record["h0"].mean(0),
                "source": record["source"], "trajectory_id": record["trajectory_id"]}
        truth = F.M.physical_truth(record)
        reconstructed = F.L.decode_many(ae, norm, record, z)
        paths["ae_reconstruction"].append((record, truth, F.M.physical_xy(record, reconstructed)))
        for name, (model, stats, kind) in models.items():
            paths[name].append(F.predict(model, stats, kind, item, ae, norm))
        if number % 10 == 0:
            print("STAGED_TEST_PROGRESS", number, "of", len(sims),
                  "elapsed_seconds", round(time.monotonic() - start, 1), flush=True)
    assert len(sims) == 200 and all(len(value) == 200 for value in paths.values())
    output_hashes = {name: score(name, value, manifest) for name, value in paths.items()}
    F.M.dump(STAGED / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "frozen_before_test_ledger_sha256": F.M.sha(STAGED / "frozen_before_test.json"),
        "raw_data_manifest_sha256": manifest_sha,
        "test_access_timeline_sha256": F.M.sha(STAGED / "test_access_timeline.json"),
        "output_sha256": output_hashes,
        "test_ids": [100, 199], "former_development_ids": [100, 119], "fresh_ids": [120, 199],
        "model_observed_frames": {name: ([0, 1] if name == P["reference_model"] else [0, 1, 2])
                                  for name in models},
        "no_test_based_selection": True,
        "wall_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    print("STAGED_TEST_COMPLETE", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
