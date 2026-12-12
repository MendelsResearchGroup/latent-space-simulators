"""Frozen latent-horizon transfer on the preselected 30-structure thermal3 cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_matched_gnn60_v1 import evaluate_transfer as F
from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E

SEEDS = (123, 456, 786, 1024, 2048)
SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
HORIZONS = (100, 150, 200)
COHORT_ROOT = ROOT / "notebooks/results/paper_fresh_structure30_v1"
OUT_ROOT = ROOT / "notebooks/results/paper_latent_horizon_sweep_v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_path(horizon: int, seed: int) -> Path:
    if horizon == 8:
        study = "paper_latent_h8_v1" if seed in (123, 456) else "paper_latent_five_seeds_v1"
        folder = f"latent_s{seed}"
    else:
        study = "paper_latent_horizon_sweep_v1"
        folder = f"h{horizon}_s{seed}"
    return ROOT / "notebooks/results" / study / folder


def load_models(frozen, stats, horizon: int):
    models, receipts = {}, {}
    for seed in SEEDS:
        folder = model_path(horizon, seed)
        selected_path = folder / "selected_frozen.json"
        selected = json.loads(selected_path.read_text())
        if selected["status"] != "frozen_before_transfer" or selected["transfer_used_for_selection"] or int(selected["seed"]) != seed:
            raise ValueError(f"Unfrozen model: {folder}")
        paths = {"selected_checkpoint_sha256": folder / "best_response.pt",
                 "fit_completed_sha256": folder / "fit_completed.json",
                 "validation_history_sha256": folder / "validation_history.json"}
        for field, path in paths.items():
            if sha(path) != selected[field]:
                raise ValueError(f"Frozen input changed: {path}")
        code = ROOT / "notebooks/results" / folder.parent.name / "code_v1"
        if horizon != 8:
            code = OUT_ROOT / "code_v1"
        if sha(code / "manifest.json") != selected["code_manifest_sha256"] or sha(code / "protocol.json") != selected["protocol_sha256"]:
            raise ValueError(f"Frozen code/protocol changed: {code}")
        state = torch.load(folder / "best_response.pt", map_location="cpu", weights_only=False)
        if int(state["epoch"]) != int(selected["selected_epoch"]):
            raise ValueError("Selected epoch changed")
        for key, value in stats.items():
            check = state["stats"][key]
            if not (torch.equal(value, check) if isinstance(value, torch.Tensor) else value == check):
                raise ValueError(f"Latent normalization changed: {key}")
        model = frozen.T.R.RollingHistoryGraphPropagator(attention=True)
        model.load_state_dict(state["model_state_dict"], strict=True)
        models[seed] = model.eval().requires_grad_(False)
        receipts[str(seed)] = {"selected_sha256": sha(selected_path),
                               "checkpoint_sha256": selected["selected_checkpoint_sha256"],
                               "validation_h200_mean_r2": selected["selection_validation_h200_mean_r2"]}
    return models, receipts


@torch.no_grad()
def main(horizon: int):
    start = time.monotonic()
    if horizon not in (1, 4, 8, 16):
        raise ValueError(horizon)
    torch.set_num_threads(6)
    frozen, _, _, _, _ = F.frozen_dependencies()
    ae, norm, stats, _, _ = frozen.T.models()
    models, selected = load_models(frozen, stats, horizon)
    cohort_path = COHORT_ROOT / "cohort_manifest.json"
    cohort = json.loads(cohort_path.read_text())
    cohort_hash = sha(cohort_path)
    freeze_hash = sha(COHORT_ROOT / "global_freeze.json")
    archived = pd.read_csv(COHORT_ROOT / "evaluation/per_network.csv")
    rows, statuses = [], []
    raw_hashes, receipt_hashes = {}, {}
    parity_max = 0.0
    for source in SOURCES:
        for item in cohort["records"][source]:
            ident = int(item["source_index"])
            if ident not in range(200, 230):
                raise ValueError("Structure outside held-out cohort")
            replicas = {seed: {} for seed in SEEDS}
            failures = {}
            for base in BASES:
                sim, status, digest = E.load_simulation(frozen, item, base, cohort_hash, freeze_hash)
                statuses.append({"source": source, "trajectory_id": ident, "seed_base": base,
                                 "status": status, "trajectory_sha256": digest if status == "complete" else ""})
                if status != "complete":
                    failures[str(base)] = status
                    continue
                key = f"{source}/{ident}/{base}"
                raw_hashes[key] = digest
                receipt_hashes[key] = sha(COHORT_ROOT / "physics" / source / f"seed_{base}" / f"network_{ident:05d}" / "receipt.json")
                record = E.prepare_record(frozen, sim)
                truth = E.physical(record, record["positions"])
                truth[0] = record["physical_reference"].x[:, :2].double().numpy()
                curve_truth = frozen.physical_strain_curve(record["physical_reference"], truth)
                latent = {"source": source, "trajectory_id": ident, "record": record}
                record["h0"] = frozen.T.E.L.static_reference(ae, norm, sim)
                latent["context"] = record["h0"].mean(0)
                latent["z"] = frozen.T.E.L.encode_times(ae, norm, sim, list(range(201)))
                for seed, model in models.items():
                    pred = frozen.T.R.rollout_paths(model, [latent], stats, ae, norm)[0][2]
                    if pred.shape != truth.shape:
                        raise ValueError(f"Prediction shape changed: {key}/{seed}")
                    curve_pred = frozen.physical_strain_curve(record["physical_reference"], pred)
                    replicas[seed][base] = {"truth": curve_truth, "prediction": curve_pred,
                                            "complete_truth": bool(np.isfinite(truth).all() and np.isfinite(curve_truth).all()),
                                            "complete_prediction": bool(np.isfinite(pred).all() and np.isfinite(curve_pred).all())}
            for seed in SEEDS:
                scored, _ = F.fit_replicas(frozen, replicas[seed], failures, source, ident, f"latent_h{horizon}_s{seed}")
                for row in scored:
                    row["model_seed"] = seed
                    row["training_horizon"] = horizon
                    row["temperature_K"] = float(item["temperature_K"])
                    old = archived[(archived.source == source) & (archived.trajectory_id == ident) &
                                   (archived.horizon == row["horizon"]) & (archived["mode"] == "ae_reconstruction")]
                    if len(old) != 1:
                        raise ValueError("Archived truth absent")
                    x, y = float(old.iloc[0].true_p_ratio), float(row["true_p_ratio"])
                    if np.isfinite(x) and np.isfinite(y):
                        parity_max = max(parity_max, abs(x-y))
                        if abs(x-y) > 1e-10:
                            raise ValueError(f"Archived truth parity failed: {source}/{ident}")
                    elif not (np.isnan(x) and np.isnan(y)):
                        raise ValueError("Archived truth validity changed")
                rows.extend(scored)
            print(source, ident, f"{sum(base in replicas[SEEDS[0]] for base in BASES)}/3", flush=True)
    network = pd.DataFrame(rows)
    score = frozen.T.base_response_metrics.scalar_prediction_metrics
    summaries = []
    for source in SOURCES:
        for h in HORIZONS:
            for seed in SEEDS:
                group = network[(network.source == source) & (network.horizon == h) & (network.model_seed == seed)]
                if tuple(sorted(group.trajectory_id)) != tuple(range(200, 230)):
                    raise ValueError("Incomplete scoring cohort")
                m = score(group.true_p_ratio, group.pred_p_ratio)
                summaries.append({"source": source, "horizon": h, "training_horizon": horizon,
                                  "model_seed": seed, "r2": m["p_ratio_r2"], "mae": m["mae"],
                                  "valid": m["valid"], "total": m["total"],
                                  "true_valid": m["true_valid"],
                                  "all_three_complete": int(group.all_three_complete.sum())})
    out = OUT_ROOT / f"transfer_h{horizon}_fresh30"
    out.mkdir(parents=True, exist_ok=False)
    files = {"per_network.csv": network, "source_horizon_summary.csv": pd.DataFrame(summaries),
             "replica_status.csv": pd.DataFrame(statuses)}
    for name, frame in files.items():
        frame.to_csv(out / name, index=False)
    (out / "completed.json").write_text(json.dumps({
        "status": "completed", "job_id": os.environ.get("PBS_JOBID"), "training_horizon": horizon,
        "selected": selected, "evaluator_sha256": sha(Path(__file__)),
        "fresh_cohort_manifest_sha256": cohort_hash, "fresh_global_freeze_sha256": freeze_hash,
        "trajectory_sha256": raw_hashes, "physics_receipt_sha256": receipt_hashes,
        "archived_ground_truth_max_abs_difference": parity_max,
        "thermal_seed_bases": BASES, "evaluation_horizons": HORIZONS,
        "estimator": "three physical strain curves averaged before separate-intercept time OLS",
        "response_informed_validation_selection": True, "transfer_used_for_selection": False,
        "reserved_ids_100_199_used": False,
        "output_sha256": {name: sha(out / name) for name in files},
        "wall_seconds": time.monotonic()-start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, required=True)
    main(parser.parse_args().horizon)
