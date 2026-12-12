"""Frozen AE/attention transfer on the max-2K validation cohort only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import graph_utils
import thermal_metric
import lss.dynamics.canonical as base_canonical
import lss.dynamics.simulation as base_simulation
import lss.dynamics.response_metrics as base_response_metrics

import evaluate as E
import run as S  # Frozen source-gradient per-network trajectory loader.

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
HORIZONS = tuple(P["horizons"])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rich():
    path = ROOT / P["frozen_inputs"]["rich_run"]["path"]
    spec = importlib.util.spec_from_file_location("max2k_frozen_rich_run", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Frozen rich rollout module unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load_rich()


def verify_inputs() -> dict:
    if tuple(S.SOURCES) != SOURCES or tuple(R.SOURCES) != SOURCES:
        raise ValueError("Frozen source names changed")
    if Path(E.__file__).resolve() != ROOT / P["frozen_inputs"]["evaluator"]["path"] or \
            Path(S.__file__).resolve() != ROOT / P["frozen_inputs"]["source_loader"]["path"] or \
            Path(R.__file__).resolve() != ROOT / P["frozen_inputs"]["rich_run"]["path"]:
        raise ValueError("Wrong frozen evaluation helper imported")
    for label, module in (("rich_history_architecture", R.RollingHistoryGraphPropagator),
                          ("rich_scoring", E.frozen_scoring),
                          ("rich_prepare", E.frozen_prepare),
                          ("matched_common", E.M), ("matched_latent", E.L),
                          ("base_data", E.repository_data),
                          ("dimension_load_ae", E.D),
                          ("dimension_count_dependency", E.D.C),
                          ("dimension_prop_dependency", E.D.P),
                          ("base_canonical", base_canonical),
                          ("base_simulation", base_simulation),
                          ("base_response_metrics", base_response_metrics),
                          ("base_thermal_metric", thermal_metric),
                          ("boundary_group_package", graph_utils)):
        actual = Path(module.__file__).resolve() if hasattr(module, "__file__") else \
            Path(__import__(module.__module__).__file__).resolve()
        if actual != ROOT / P["frozen_inputs"][label]["path"]:
            raise ValueError(f"Wrong frozen dependency imported: {label}")
    if Path(graph_utils.directional_side_indices_from_box.__code__.co_filename).resolve() != \
            Path(P["frozen_inputs"]["boundary_group_implementation"]["path"]):
        raise ValueError("Wrong fixed-boundary quantile implementation imported")
    for label, info in P["frozen_inputs"].items():
        if sha(ROOT / info["path"]) != info["sha256"]:
            raise ValueError(f"Frozen input hash changed: {label}")
    for label, info in P["new_manifests"].items():
        if sha(Path(info["path"])) != info["sha256"]:
            raise ValueError(f"New-data manifest hash changed: {label}")
    if tuple(E.HORIZONS) != HORIZONS or tuple(R.HORIZONS) != HORIZONS:
        raise ValueError("Physical horizons changed")
    return json.loads((ROOT / P["frozen_inputs"]["old_raw_manifest"]["path"]).read_text())


def selected_manifests(old: dict, first: int, last: int):
    """Copy only identity, raw path/hash, temperature and seed, never responses."""
    minimal = {"datasets": {}}
    metadata = {}
    for source in SOURCES:
        data = json.loads(Path(P["new_manifests"][source]["path"]).read_text())
        if data["status"] != "complete" or int(data["source_trajectory_count"]) != 200 or \
                int(data["frames_per_trajectory"]) != 1500 or \
                int(data["md_steps_between_frames"]) != 200:
            raise ValueError(f"New raw data status/count/cadence changed: {source}")
        records = data["records"]
        if len(records) != 200 or len(old["datasets"][source]["records"]) != 200:
            raise ValueError(f"New raw data cohort size changed: {source}")
        selected = [None] * (last + 1)
        for network in range(first, last + 1):
            row = records[network]
            ancestor = old["datasets"][source]["records"][network]
            temperature = float(row["temperature_K"])
            if int(row["source_index"]) != network or \
                    row["source_chunk"] != ancestor["source_chunk"] or \
                    int(row["thermal_seed"]) != int(ancestor["thermal_seed"]) or \
                    temperature not in P["new_temperature_K"] or \
                    (temperature == 0.01 and row["sha256"] != ancestor["trajectory_sha256"]):
                raise ValueError(f"New-data identity mismatch: {source}/{network}")
            path = Path(row["trajectory"])
            if path != Path(P["new_manifests"][source]["path"]).parent / "trajectories" / f"network_{network:05d}.pt":
                raise ValueError(f"Unexpected new trajectory path: {source}/{network}")
            selected[network] = {"source_index": network, "trajectory_path": str(path),
                                 "trajectory_sha256": row["sha256"]}
            metadata[(source, network)] = {"source": source, "trajectory_id": network,
                                           "temperature_K": temperature,
                                           "thermal_seed": int(row["thermal_seed"]),
                                           "source_chunk": row["source_chunk"],
                                           "trajectory_sha256": row["sha256"]}
        minimal["datasets"][source] = {"records": selected}
    if len(metadata) != len(SOURCES) * (last - first + 1):
        raise ValueError("Selected manifest cardinality changed")
    return minimal, metadata


def models():
    ae, norm = E.D.load_ae(ROOT / P["frozen_inputs"]["ae_checkpoint"]["path"], 2)
    ae.eval().requires_grad_(False)
    stats = torch.load(ROOT / P["frozen_inputs"]["latent_stats"]["path"],
                       map_location="cpu", weights_only=False)
    if int(stats["fit_networks"]) != 120:
        raise ValueError("Original latent statistics were not fitted on 120 networks")
    props, checkpoint_epochs = {}, {}
    for seed in (123, 456):
        state = torch.load(ROOT / P["frozen_inputs"][f"attention_{seed}"]["path"],
                           map_location="cpu", weights_only=False)
        if set(state["stats"]) != set(stats) or any(
                not torch.equal(state["stats"][key], stats[key])
                if isinstance(stats[key], torch.Tensor) else state["stats"][key] != stats[key]
                for key in stats):
            raise ValueError(f"Attention {seed} selected checkpoint statistics differ")
        model = R.RollingHistoryGraphPropagator(attention=True)
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval().requires_grad_(False)
        props[seed] = model
        checkpoint_epochs[seed] = int(state["epoch"])
    return ae, norm, stats, props, checkpoint_epochs


def validate_identity(rows: pd.DataFrame, metadata: dict):
    expected = {(source, network, horizon) for source, network in metadata for horizon in HORIZONS}
    actual = set(zip(rows.source, rows.trajectory_id, rows.horizon))
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Scored source/ID/horizon cohort changed")


def scored(paths, metadata, mode: str, seed: int | None):
    rows, summary = E.score_physical_paths(paths, HORIZONS)
    validate_identity(rows, metadata)
    finite = {}
    for record, truth, prediction in paths:
        key = (record["source"], int(record["trajectory_id"]))
        if truth.shape != prediction.shape or truth.shape[0] != 201:
            raise ValueError(f"Physical path shape changed: {key}")
        finite[key] = bool(np.isfinite(prediction).all())
    rows["temperature_K"] = [metadata[(s, int(i))]["temperature_K"]
                             for s, i in zip(rows.source, rows.trajectory_id)]
    for key in ("thermal_seed", "source_chunk", "trajectory_sha256"):
        rows[key] = [metadata[(s, int(i))][key] for s, i in zip(rows.source, rows.trajectory_id)]
    rows["complete_201_finite_prediction"] = [finite[(s, int(i))]
                                               for s, i in zip(rows.source, rows.trajectory_id)]
    rows.insert(0, "mode", mode)
    rows.insert(1, "seed", seed)
    summary["complete_201_finite_prediction"] = [sum(finite[(source, i)] for i in range(60, 100))
                                                 for source in summary.source]
    summary.insert(0, "mode", mode)
    summary.insert(1, "seed", seed)
    if not all(int(x) == 40 for x in summary.total):
        raise ValueError("Incomplete physical scoring cohort")
    return rows, summary


def save_mode(mode: str, rows: pd.DataFrame, summary: pd.DataFrame):
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=False)
    row_path = folder / "per_network.csv"
    summary_path = folder / "source_horizon_summary.csv"
    rows.to_csv(row_path, index=False)
    summary.to_csv(summary_path, index=False)
    return {"per_network_sha256": sha(row_path), "source_horizon_sha256": sha(summary_path)}


@torch.no_grad()
def prepare_validation(simulations, ae, norm):
    records, ae_paths = [], []
    for sim in simulations:
        record = E.M.prepare_record(sim)
        record["positions"] = record["positions"][:201]
        record["h0"] = E.L.static_reference(ae, norm, sim)
        z = E.L.encode_times(ae, norm, sim, list(range(201)))
        if z.shape != (201, 2) or record["h0"].shape[1] != 16:
            raise ValueError("Frozen AE latent/reference shape changed")
        reconstruction = E.L.decode_many(ae, norm, record, z)
        truth = E.M.physical_truth(record)
        ae_paths.append((record, truth, E.M.physical_xy(record, reconstruction)))
        records.append({"source": record["source"], "trajectory_id": record["trajectory_id"],
                        "z": z, "context": record["h0"].mean(0), "record": record})
    return records, ae_paths


@torch.no_grad()
def check_train_only():
    verify_inputs()
    old = json.loads((ROOT / P["frozen_inputs"]["old_raw_manifest"]["path"]).read_text())
    minimal, metadata = selected_manifests(old, 0, 0)
    if any(value["temperature_K"] != 0.01 for value in metadata.values()):
        raise ValueError("Train sentinel is not unchanged .01K")
    simulations, hashes = S.load_source_ids(minimal, 0, 0)
    ae, norm, stats, props, epochs = models()
    records, ae_paths = prepare_validation(simulations, ae, norm)
    if len(records) != 2 or any(not np.isfinite(path[2]).all() for path in ae_paths):
        raise ValueError("Train sentinel AE failed")
    for seed, model in props.items():
        paths = R.rollout_paths(model, records, stats, ae, norm)
        if len(paths) != 2 or any(path[2].shape[0] != 201 for path in paths):
            raise ValueError(f"Train sentinel attention {seed} failed")
        poisoned = []
        for item in records:
            altered = dict(item)
            altered["z"] = item["z"].clone()
            altered["z"][3:] = float("nan")
            poisoned.append(altered)
        changed_paths = R.rollout_paths(model, poisoned, stats, ae, norm)
        if any(original[2].tobytes() != changed[2].tobytes()
               for original, changed in zip(paths, changed_paths)):
            raise ValueError(f"Attention {seed} used future encoded truth in rollout")
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = {"status": "passed", "scope": "train_ID0_each_source_only_no_response_scoring",
               "source_ids": {source: [0] for source in SOURCES}, "raw_hashes": hashes,
               "future_z_poison_rollout_bit_exact_both_seeds": True,
               "selected_attention_epochs": epochs, "model_inputs_sha256": {
                   name: info["sha256"] for name, info in P["frozen_inputs"].items()},
               "new_manifest_sha256": {name: info["sha256"] for name, info in P["new_manifests"].items()},
               "runner_sha256": sha(CODE / "evaluate_transfer.py"),
               "protocol_sha256": sha(CODE / "protocol.json")}
    (OUT / "preflight_checks.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "scope": receipt["scope"]}), flush=True)


@torch.no_grad()
def evaluate():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if (OUT / "completed.json").exists():
        raise FileExistsError("Frozen transfer evaluation already completed")
    verify_inputs()
    old = json.loads((ROOT / P["frozen_inputs"]["old_raw_manifest"]["path"]).read_text())
    minimal, metadata = selected_manifests(old, 60, 99)
    simulations, raw_hashes = S.load_source_ids(minimal, 60, 99)
    expected = [(source, i) for source in SOURCES for i in range(60, 100)]
    identity = [(str(sim[0].source_name), int(sim[0].source_sim_id)) for sim in simulations]
    if identity != expected or any(raw_hashes[s][str(i)] != metadata[(s, i)]["trajectory_sha256"]
                                   for s, i in expected):
        raise ValueError("Validation trajectory IDs/hashes changed")
    ae, norm, stats, props, epochs = models()
    records, ae_paths = prepare_validation(simulations, ae, norm)
    all_rows, all_summary, output_hashes = {}, {}, {}
    rows, summary = scored(ae_paths, metadata, "ae_reconstruction", None)
    all_rows["ae_reconstruction"], all_summary["ae_reconstruction"] = rows, summary
    output_hashes["ae_reconstruction"] = save_mode("ae_reconstruction", rows, summary)
    for seed, model in props.items():
        mode = f"attention_s{seed}"
        rows, summary = scored(R.rollout_paths(model, records, stats, ae, norm), metadata, mode, seed)
        comparison = rows.merge(all_rows["ae_reconstruction"],
                                on=["source", "trajectory_id", "horizon"], suffixes=("", "_ae"),
                                validate="one_to_one")
        for field in ("true_p_ratio", "true_axial_span", "true_transverse_span"):
            if not np.allclose(comparison[field].to_numpy(float),
                               comparison[field + "_ae"].to_numpy(float),
                               rtol=0, atol=1e-8, equal_nan=True):
                raise ValueError(f"Cross-model new-data truth changed: {field}")
        all_rows[mode], all_summary[mode] = rows, summary
        output_hashes[mode] = save_mode(mode, rows, summary)
    aggregate = []
    for source in SOURCES:
        for horizon in HORIZONS:
            pair = [all_summary[f"attention_s{seed}"].query(
                "source == @source and horizon == @horizon").iloc[0] for seed in (123, 456)]
            scores = [float(row.p_ratio_r2) for row in pair]
            aggregate.append({"source": source, "horizon": horizon,
                              "seeds": "123,456", "finite_r2_seed_count": sum(np.isfinite(scores)),
                              "p_ratio_r2_seed_mean": float(np.mean(scores)) if np.isfinite(scores).all() else np.nan,
                              "p_ratio_r2_seed_sample_sd": float(np.std(scores, ddof=1)) if np.isfinite(scores).all() else np.nan,
                              "valid_counts_by_seed": ",".join(str(int(row.valid)) for row in pair),
                              "total_counts_by_seed": ",".join(str(int(row.total)) for row in pair),
                              "complete_201_finite_prediction_by_seed": ",".join(
                                  str(int(row.complete_201_finite_prediction)) for row in pair)})
    aggregate_path = OUT / "attention_seed_summary.csv"
    pd.DataFrame(aggregate).to_csv(aggregate_path, index=False)
    output_hashes["attention_seed_summary_sha256"] = sha(aggregate_path)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "evaluation_only": True, "new_data_validation_ids": [60, 99],
               "final_test_used": False, "training_or_checkpoint_selection": False,
               "raw_validation_sha256": raw_hashes,
               "new_manifest_sha256": {name: info["sha256"] for name, info in P["new_manifests"].items()},
               "frozen_input_sha256": {name: info["sha256"] for name, info in P["frozen_inputs"].items()},
               "selected_attention_epochs": epochs, "output_sha256": output_hashes,
               "code_manifest_sha256": sha(CODE / "manifest.json"),
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (OUT / "completed.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "h200": {name: data.query("horizon == 200")[
        ["source", "p_ratio_r2", "valid", "total"]].to_dict("records") for name, data in all_summary.items()}}),
        flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check-train", "evaluate"))
    action = parser.parse_args().action
    {"check-train": check_train_only, "evaluate": evaluate}[action]()
