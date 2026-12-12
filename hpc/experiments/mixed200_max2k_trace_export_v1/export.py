"""Export 12 manifest-chosen raw latent traces using frozen transfer helpers."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_transfer as F

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_max2k_trace_export_v1"
BASE = ROOT / "notebooks/results/mixed200_max2k_frozen_validation_v1"
P = json.loads((CODE / "protocol.json").read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_code_manifests() -> None:
    own = json.loads((CODE / "manifest.json").read_text())
    for name, digest in own.items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Trace export frozen code changed: {name}")
    source_code = BASE / "code_v1"
    if Path(F.__file__).resolve() != source_code / "evaluate_transfer.py":
        raise ValueError("Wrong frozen transfer runner imported")
    frozen = json.loads((source_code / "manifest.json").read_text())
    for name, digest in frozen.items():
        if sha(source_code / name) != digest:
            raise ValueError(f"Frozen transfer code changed: {name}")


def choose(metadata: dict) -> list[dict]:
    rows = []
    for source in P["sources"]:
        for temperature in P["temperatures_K"]:
            matches = sorted(i for s, i in metadata if s == source and
                             metadata[(s, i)]["temperature_K"] == temperature)
            if not matches:
                raise ValueError(f"Missing validation temperature: {source}/{temperature}")
            rows.append(dict(metadata[(source, matches[0])]))
    if len(rows) != 12 or len({(r["source"], r["trajectory_id"]) for r in rows}) != 12:
        raise ValueError("Trace selection is not twelve unique validation networks")
    return rows


def load_one(source: str, ident: int, minimal: dict):
    path = Path(minimal["datasets"][source]["records"][ident]["trajectory_path"])
    expected = minimal["datasets"][source]["records"][ident]["trajectory_sha256"]
    if sha(path) != expected:
        raise ValueError(f"Raw trajectory hash differs: {source}/{ident}")
    frames = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(frames, list) or len(frames) != 1500:
        raise ValueError(f"Raw trajectory length differs: {source}/{ident}")
    sim = frames[:500]
    if any(int(graph.time) != 200 * frame for frame, graph in enumerate(sim)):
        raise ValueError(f"Cadence differs: {source}/{ident}")
    for graph in sim:
        graph.source_sim_id = ident
    F.E.repository_data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    F.E.repository_data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    F.E.repository_data.tag_simulation_source(sim, source)
    return sim, expected


@torch.no_grad()
def raw_rollout(model, item: dict, stats: dict) -> torch.Tensor:
    result = raw_rollout_core(model, item, stats)
    if result.shape != (201, 2) or not bool(torch.isfinite(result).all()) or \
            not torch.equal(result[:3], item["z"][:3]):
        raise ValueError("Autonomous latent path shape, finiteness or prefix differs")
    poisoned = dict(item, z=item["z"].clone())
    poisoned["z"][3:] = float("nan")
    altered = raw_rollout_core(model, poisoned, stats)
    if result.numpy().tobytes() != altered.numpy().tobytes():
        raise ValueError("Future encoded truth affects autonomous latent path")
    return result


@torch.no_grad()
def raw_rollout_core(model, item: dict, stats: dict) -> torch.Tensor:
    tokens, mask = F.R.tokens_for([item], [0], train=False)
    standardized, encoded = F.R.context_features(model, item["context"][None], tokens, mask, stats)
    window = item["z"][:3][None].clone()
    predicted = [item["z"][frame] for frame in range(3)]
    for _ in range(3, 201):
        following = F.R.step(model, window, standardized, stats, encoded, mask)
        predicted.append(following[0].detach())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return torch.stack(predicted)


def check_parity(mode: str, paths: list[tuple], selected: list[dict]) -> float:
    scored, _ = F.E.score_physical_paths(paths, (200,))
    reference_path = BASE / mode / "per_network.csv"
    if sha(reference_path) != P["source_artifact_sha256"][f"{mode}_per_network"]:
        raise ValueError(f"Frozen parity CSV hash changed: {mode}")
    expected = pd.read_csv(reference_path).query("horizon == 200")
    keys = pd.DataFrame(selected)[["source", "trajectory_id"]]
    expected = expected.merge(keys, on=["source", "trajectory_id"], validate="one_to_one")
    paired = scored.merge(expected, on=["source", "trajectory_id", "horizon"],
                          suffixes=("", "_saved"), validate="one_to_one")
    if len(paired) != 12:
        raise ValueError(f"Physical score parity cohort differs: {mode}")
    differences = []
    for key in ("true_valid", "pred_valid"):
        if not np.array_equal(paired[key].to_numpy(bool), paired[key + "_saved"].to_numpy(bool)):
            raise ValueError(f"Physical validity parity differs: {mode}/{key}")
    for key in ("true_p_ratio", "pred_p_ratio", "true_axial_span", "pred_axial_span",
                "true_transverse_span", "pred_transverse_span"):
        differences.extend(np.abs(paired[key].to_numpy(float) -
                                  paired[key + "_saved"].to_numpy(float)).tolist())
    maximum = float(np.nanmax(differences))
    if not maximum <= P["parity_absolute_tolerance"]:
        raise ValueError(f"Physical score parity differs: {mode}, {maximum}")
    return maximum


@torch.no_grad()
def main() -> None:
    start = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if any((OUT / name).exists() for name in P["outputs"]):
        raise FileExistsError("Trace export already has numerical output")
    verify_code_manifests()
    recovery_path = BASE / "aggregation_recovery/recovery_receipt.json"
    transfer_manifest_path = BASE / "code_v1/manifest.json"
    if sha(recovery_path) != P["source_artifact_sha256"]["aggregation_recovery_receipt"] or \
            sha(transfer_manifest_path) != P["source_artifact_sha256"]["frozen_transfer_code_manifest"]:
        raise ValueError("Frozen transfer artifact hash changed")
    recovery = json.loads(recovery_path.read_text())
    if recovery["original_job_id"] != "4820704.zeus-master" or \
            recovery["original_job_exit_status"] != 1 or not recovery["no_model_or_physical_rescoring"]:
        raise ValueError("Frozen validation recovery provenance changed")
    old = F.verify_inputs()
    minimal, metadata = F.selected_manifests(old, 60, 99)
    selected = choose(metadata)
    ae, norm, stats, props, epochs = F.models()
    model = props[123]
    rows, ae_paths, rollout_paths, raw_hashes = [], [], [], {}
    for entry in selected:
        source, ident = entry["source"], int(entry["trajectory_id"])
        sim, raw_hashes[f"{source}/{ident}"] = load_one(source, ident, minimal)
        records, ae_one = F.prepare_validation([sim], ae, norm)
        item = records[0]
        path = raw_rollout(model, item, stats)
        physical = F.R.rollout_paths(model, records, stats, ae, norm)
        if len(physical) != 1:
            raise ValueError("Frozen rollout did not return one trajectory")
        decoded = F.E.L.decode_many(ae, norm, item["record"], path[3:])
        positions = torch.cat((item["record"]["positions"][:3], decoded), dim=0)
        manual_physical = F.E.M.physical_xy(item["record"], positions)
        manual_physical[:3] = physical[0][1][:3]
        if not np.array_equal(manual_physical, physical[0][2]):
            raise ValueError(f"Exported latent rollout differs from frozen physical rollout: {source}/{ident}")
        ae_paths.extend(ae_one)
        rollout_paths.extend(physical)
        for frame in range(201):
            rows.append({"source": source, "trajectory_id": ident,
                         "temperature_K": entry["temperature_K"], "frame": frame,
                         "gt_z0": float(item["z"][frame, 0]),
                         "gt_z1": float(item["z"][frame, 1]),
                         "auto_z0": float(path[frame, 0]),
                         "auto_z1": float(path[frame, 1])})
        print(f"EXPORTED {source}/{ident} T={entry['temperature_K']:g} K", flush=True)
    parity = {"ae_reconstruction": check_parity("ae_reconstruction", ae_paths, selected),
              "attention_s123": check_parity("attention_s123", rollout_paths, selected)}
    OUT.mkdir(parents=True, exist_ok=True)
    selection = pd.DataFrame(selected)
    selection.to_csv(OUT / "selection.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "latent_paths.csv", index=False)
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "selection_rule": P["selection"], "source_evaluation_job_id": recovery["original_job_id"],
               "source_evaluation_original_exit_status": 1,
               "source_recovery_receipt_sha256": sha(recovery_path),
               "frozen_transfer_code_manifest_sha256": sha(transfer_manifest_path),
               "parity_reference_csv_sha256": {mode: P["source_artifact_sha256"][f"{mode}_per_network"]
                                               for mode in parity},
               "frozen_input_sha256": {key: value["sha256"] for key, value in F.P["frozen_inputs"].items()},
               "new_manifest_sha256": {key: value["sha256"] for key, value in F.P["new_manifests"].items()},
               "selected_checkpoint_epoch_seed123": epochs[123], "raw_trajectory_sha256": raw_hashes,
               "selected_source_ids": {source: [int(x["trajectory_id"]) for x in selected
                                        if x["source"] == source] for source in P["sources"]},
               "physical_h200_parity_max_absolute_difference": parity,
               "future_z_poison_bit_identical": True,
               "latent_units": "Raw frozen AE z0/z1, no alignment, rotation, scaling or smoothing",
               "observed_frames": [0, 1, 2], "autonomous_frames": [3, 200],
               "rows": len(rows), "selection_sha256": sha(OUT / "selection.csv"),
               "latent_paths_sha256": sha(OUT / "latent_paths.csv"),
               "protocol_sha256": sha(CODE / "protocol.json"), "runner_sha256": sha(CODE / "export.py"),
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "wall_seconds": time.monotonic() - start,
               "training_or_checkpoint_selection": False, "final_test_used": False}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "rows": len(rows), "parity": parity}), flush=True)


if __name__ == "__main__":
    main()
