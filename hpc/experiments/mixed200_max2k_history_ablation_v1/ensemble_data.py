"""Verified train cache and three-realization validation cache for the history ablation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_max2k_history_only_v1/retry_v2"
THERMAL = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1"
EVAL = THERMAL / "evaluation_code_v1"
SOURCES = ("node_mixed", "stiffness_mixed")
BASES = (904297, 104729, 224737)
AE_PATH = ROOT / "notebooks/results/mixed200_reduced_ae_expansion/expanded60_terminal/ae_terminal.pt"
AE_SHA = "20b4d8103fe4b843e4d6100280bb41e457483e7dc34d143bd50e4e64174280b1"
THERMAL_SUMMARY_SHA = "99ae8aa2173517c7b4c954d88df0ff1dc9473d3486d6faa925477045bc106ddb"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _import_evaluator():
    path = EVAL / "evaluate_ensemble.py"
    completed = json.loads((THERMAL / "analysis/completed.json").read_text())
    for name in ("evaluate_ensemble.py", "thermal_ensemble_frozen.py", "protocol.json"):
        if sha(EVAL / name) != completed["evaluation_code_sha256"][name]:
            raise ValueError(f"Frozen thermal helper changed: {name}")
    spec = importlib.util.spec_from_file_location("history_ablation_frozen_thermal", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_code_manifest()
    module.T.verify_inputs()
    if sha(AE_PATH) != AE_SHA or completed["frozen_input_sha256"]["ae_checkpoint"] != AE_SHA:
        raise ValueError("Frozen AE changed")
    if sha(THERMAL / "analysis/source_horizon_summary.csv") != THERMAL_SUMMARY_SHA:
        raise ValueError("Frozen thermal reference summary changed")
    return module, completed


def load_ae():
    q, _ = _import_evaluator()
    ae, norm = q.T.E.D.load_ae(AE_PATH, 2)
    ae.eval().requires_grad_(False)
    return ae, norm


def load_training_cache() -> tuple[list[dict], dict, dict]:
    """Reuse the verified original 120-record cache; add train-only acceleration stats."""
    q, _ = _import_evaluator()
    receipt_path = OLD / "cache/receipt.json"
    receipt = json.loads(receipt_path.read_text())
    old_protocol = OLD / "code_v2/protocol.json"
    old_manifest = OLD / "code_v2/manifest.json"
    if receipt["status"] != "completed" or receipt["train_ids"] != [0, 59] or \
            receipt["train_encoded_frames"] != [0, 499] or receipt["fit_networks"] != 120 or \
            receipt["frozen_ae_sha256"] != AE_SHA or \
            sha(old_protocol) != receipt["protocol_sha256"] or \
            sha(old_manifest) != receipt["code_manifest_sha256"]:
        raise ValueError("Original train-cache recipe changed")
    old_raw = q.T.verify_inputs()
    _, metadata = q.T.selected_manifests(old_raw, 0, 59)
    for source in SOURCES:
        if receipt["source_new_manifest_sha256"][source] != q.T.P["new_manifests"][source]["sha256"]:
            raise ValueError(f"Training raw manifest changed: {source}")
        if set(receipt["raw_trajectory_sha256"]["train"][source]) != set(map(str, range(60))):
            raise ValueError(f"Training raw cohort changed: {source}")
        for network in range(60):
            if receipt["raw_trajectory_sha256"]["train"][source][str(network)] != \
                    metadata[(source, network)]["trajectory_sha256"]:
                raise ValueError(f"Training raw trajectory link changed: {source}/{network}")
    for name in ("training", "statistics"):
        if sha(OLD / "cache" / f"{name}.pt") != receipt["cache_sha256"][name]:
            raise ValueError(f"Original cache bytes changed: {name}")
    training = torch.load(OLD / "cache/training.pt", map_location="cpu", weights_only=False)
    statistics = torch.load(OLD / "cache/statistics.pt", map_location="cpu", weights_only=False)
    if len(training) != 120 or statistics["fit_networks"] != 120:
        raise ValueError("Original train-cache cardinality changed")
    for source in SOURCES:
        rows = [r for r in training if r["source"] == source]
        if [r["trajectory_id"] for r in rows] != list(range(60)):
            raise ValueError(f"Training IDs changed: {source}")
    for row in training:
        z = row["z"]
        if z.shape != (500, 2) or row["context"].shape != (16,) or \
                row["h0"].shape[1] != 16 or not torch.isfinite(z).all():
            raise ValueError("Original training latent/reference malformed")
    acceleration = torch.cat([r["z"][2:] - 2 * r["z"][1:-1] + r["z"][:-2]
                              for r in training], dim=0)
    statistics = dict(statistics)
    statistics["acceleration_mean"] = acceleration.mean(0)
    statistics["acceleration_std"] = acceleration.std(0, unbiased=True).clamp_min(1e-6)
    if not torch.isfinite(statistics["acceleration_mean"]).all() or \
            not torch.isfinite(statistics["acceleration_std"]).all():
        raise ValueError("Train-only acceleration statistics nonfinite")
    return training, statistics, receipt


@torch.no_grad()
def prepare_validation_cache(output_dir: Path) -> tuple[list[dict], dict]:
    """Build once from pinned 240 existing physical trajectories; no physics generation."""
    cache_path = output_dir / "validation_ensemble.pt"
    receipt_path = output_dir / "validation_ensemble_receipt.json"
    if cache_path.exists() or receipt_path.exists():
        raise FileExistsError("Validation cache already exists")
    q, completed = _import_evaluator()
    original = q.validate_original_manifests()
    input_path = THERMAL / "inputs_manifest.json"
    input_sha = sha(input_path)
    if input_sha != completed["physics_inputs_manifest_sha256"]:
        raise ValueError("Frozen physics input manifest changed")
    inputs = json.loads(input_path.read_text())
    ae, norm = q.T.E.D.load_ae(AE_PATH, 2)
    ae.eval().requires_grad_(False)
    records, raw = [], {s: {str(i): {} for i in range(60, 100)} for s in SOURCES}
    for source in SOURCES:
        for network in range(60, 100):
            for base in BASES:
                raw_trajectory_path, status, digest = q.replica_input(source, network, base, original[source],
                    inputs["sources"][source][str(network)], input_sha)
                if status != "complete" or raw_trajectory_path is None:
                    raise ValueError(f"Missing validation realization: {source}/{network}/{base}: {status}")
                sim, actual_sha = q.load_simulation(raw_trajectory_path, digest, source, network)
                record = q.T.E.M.prepare_record(sim)
                record["positions"] = record["positions"][:201]
                h0 = q.T.E.L.static_reference(ae, norm, sim)
                record["h0"] = h0
                z = q.T.E.L.encode_times(ae, norm, sim, list(range(201))).detach()
                if z.shape != (201, 2) or h0.ndim != 2 or h0.shape[1] != 16 or \
                        not bool(torch.isfinite(z).all()):
                    raise ValueError(f"Validation encoding malformed: {source}/{network}/{base}")
                truth = q.T.E.M.physical_truth(record)
                if truth.shape != (201, len(record["physical_reference"].x), 2) or \
                        not np.isfinite(truth).all():
                    raise ValueError(f"Validation physical truth malformed: {source}/{network}/{base}")
                curve = q.physical_strain_curve(record["physical_reference"], truth)
                if not np.isfinite(curve).all():
                    raise ValueError(f"Validation truth strain malformed: {source}/{network}/{base}")
                records.append({"source": source, "trajectory_id": network,
                    "thermal_seed_base": base, "temperature_K": original[source]["records"][network]["temperature_K"],
                    "raw_sha256": actual_sha, "z": z, "context": h0.mean(0),
                    "record": record, "truth_strain": curve})
                raw[source][str(network)][str(base)] = actual_sha
    if len(records) != 240 or raw != completed["raw_validation_trajectory_sha256"]:
        raise ValueError("Thermal validation cohort or raw hashes changed")
    old_network_path = THERMAL / "analysis/per_network_ensemble.csv"
    old_replica_path = THERMAL / "analysis/per_replica.csv"
    if sha(old_network_path) != completed["output_sha256"]["per_network_ensemble"] or \
            sha(old_replica_path) != completed["output_sha256"]["per_replica"]:
        raise ValueError("Frozen thermal physical reference rows changed")
    old_network = pd.read_csv(old_network_path)
    old_replica = pd.read_csv(old_replica_path)
    parity_max = 0.0
    for source in SOURCES:
        for network in range(60, 100):
            subset = [r for r in records if r["source"] == source and r["trajectory_id"] == network]
            curves = np.stack([r["truth_strain"] for r in subset])
            mean_curve, scores = q.THERMAL.score_strain_ensemble(curves, (100, 150, 200))
            for h in (100, 150, 200):
                old = old_network[(old_network.source == source) &
                    old_network.trajectory_id.eq(network) & old_network.horizon.eq(h) &
                    old_network["mode"].eq("ae_reconstruction")]
                if len(old) != 1:
                    raise ValueError("Frozen thermal truth network row missing")
                old_p = float(old.iloc[0].true_p_ratio)
                new_p = scores[h]["p_ratio"]
                if np.isfinite(old_p) != np.isfinite(new_p):
                    raise ValueError("Frozen thermal truth validity changed")
                if np.isfinite(old_p):
                    parity_max = max(parity_max, abs(old_p - new_p))
                r0 = old_replica[(old_replica.source == source) &
                    old_replica.trajectory_id.eq(network) & old_replica.horizon.eq(h) &
                    old_replica.seed_base.eq(904297) & old_replica["mode"].eq("ae_reconstruction")]
                if len(r0) != 1:
                    raise ValueError("Frozen r0 truth row missing")
                r0_p = q.THERMAL.fit_strain_curve(curves[0], h)["p_ratio"]
                old_r0_p = float(r0.iloc[0].true_p_ratio)
                if np.isfinite(r0_p) != np.isfinite(old_r0_p):
                    raise ValueError("Frozen r0 truth validity changed")
                if np.isfinite(r0_p):
                    parity_max = max(parity_max, abs(r0_p - old_r0_p))
    if parity_max > 1e-6:
        raise ValueError(f"Frozen physical truth p-ratio parity failed: {parity_max}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if cache_path.resolve().parent != output_dir.resolve() or \
            cache_path.resolve() == raw_trajectory_path.resolve() or \
            cache_path.exists() or receipt_path.exists():
        raise ValueError("Validation cache destination is not a new file in output directory")
    pending_path = output_dir / "validation_ensemble.pt.pending"
    if pending_path.exists():
        raise FileExistsError("Pending validation cache exists")
    torch.save(records, pending_path)
    pending_path.replace(cache_path)
    receipt = {"status": "completed", "source_order": list(SOURCES), "ids": [60, 99],
        "thermal_seed_bases": list(BASES), "realizations": 240, "frames": 201,
        "ae_sha256": AE_SHA, "old_train_receipt_sha256": sha(OLD / "cache/receipt.json"),
        "physics_inputs_manifest_sha256": input_sha,
        "thermal_protocol_sha256": sha(EVAL / "protocol.json"),
        "thermal_evaluator_sha256": sha(EVAL / "evaluate_ensemble.py"),
        "thermal_scoring_sha256": sha(EVAL / "thermal_ensemble_frozen.py"),
        "thermal_completed_sha256": sha(THERMAL / "analysis/completed.json"),
        "raw_validation_trajectory_sha256": raw,
        "truth_p_ratio_max_abs_vs_thermal3": parity_max,
        "validation_ensemble_sha256": sha(cache_path)}
    pending_receipt_path = output_dir / "validation_ensemble_receipt.json.pending"
    if pending_receipt_path.exists():
        raise FileExistsError("Pending validation cache receipt exists")
    pending_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    pending_receipt_path.replace(receipt_path)
    return records, receipt


def load_validation_cache(output_dir: Path) -> tuple[list[dict], dict]:
    q, completed = _import_evaluator()
    receipt = json.loads((output_dir / "validation_ensemble_receipt.json").read_text())
    if receipt["status"] != "completed" or receipt["source_order"] != list(SOURCES) or \
            receipt["ids"] != [60, 99] or receipt["thermal_seed_bases"] != list(BASES) or \
            receipt["ae_sha256"] != AE_SHA or \
            receipt["raw_validation_trajectory_sha256"] != completed["raw_validation_trajectory_sha256"] or \
            receipt["thermal_protocol_sha256"] != sha(EVAL / "protocol.json") or \
            receipt["thermal_evaluator_sha256"] != sha(EVAL / "evaluate_ensemble.py") or \
            receipt["thermal_scoring_sha256"] != sha(EVAL / "thermal_ensemble_frozen.py") or \
            receipt["thermal_completed_sha256"] != sha(THERMAL / "analysis/completed.json") or \
            receipt["old_train_receipt_sha256"] != sha(OLD / "cache/receipt.json"):
        raise ValueError("Validation cache receipt changed")
    path = output_dir / "validation_ensemble.pt"
    if sha(path) != receipt["validation_ensemble_sha256"]:
        raise ValueError("Validation cache bytes changed")
    records = torch.load(path, map_location="cpu", weights_only=False)
    expected = [(s, i, b) for s in SOURCES for i in range(60, 100) for b in BASES]
    if len(records) != 240 or [(r["source"], r["trajectory_id"], r["thermal_seed_base"])
                                for r in records] != expected:
        raise ValueError("Validation cache cohort changed")
    return records, receipt
