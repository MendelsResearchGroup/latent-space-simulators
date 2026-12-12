"""Cache physical frame-zero reference graphs without encoding future data."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_graph_context_v1"
sys.path.insert(0, str(OLD / "code_v1"))
import run as baseline
from lss.data import normalize_dataset_coordinates, normalize_dataset_edges
from lss.dynamics.simulation import compact_reference_edge_features, reference_positions_for_model

P = json.loads((CODE / "protocol.json").read_text())


@torch.no_grad()
def graph_features(ae, norm, ref, h0, source, trajectory_id):
    pos = reference_positions_for_model(ref, pos_dim=2, device="cpu")
    raw_attr = compact_reference_edge_features(ref, pos_dim=2, device="cpu")
    edge_index = ref.edge_index.long()
    if raw_attr.ndim != 2 or raw_attr.shape[1] != 4 or edge_index.shape != (2, len(raw_attr)):
        raise ValueError("Reference feature dimensions changed")
    direct = (raw_attr - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    reverse_raw = raw_attr.clone()
    reverse_raw[:, :2].neg_()
    reverse = (reverse_raw - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    directed = torch.cat((direct, reverse))
    receiver = torch.cat((edge_index[1], edge_index[0]))
    neighbor = torch.cat((edge_index[0], edge_index[1]))
    if not torch.allclose(reverse[:, :2], -direct[:, :2] + ae.ref_edge_reverse_offset[:2], atol=1e-6, rtol=0) or \
            not torch.equal(reverse[:, 2:], direct[:, 2:]):
        raise ValueError("AE directed reference-edge orientation/normalization mismatch")
    replay = ae.encode_reference_graph(pos, direct, edge_index)
    if replay.shape != h0.shape or not torch.allclose(replay, h0, atol=1e-5, rtol=0):
        raise ValueError(f"Frozen h0 or node order mismatch for {source}/{trajectory_id}")
    if any(not bool(torch.isfinite(value).all()) for value in (pos,h0,directed)):
        raise ValueError(f"Nonfinite reference graph feature: {source}/{trajectory_id}")
    return {"source": source, "trajectory_id": trajectory_id,
            "ref_pos": pos, "h0": h0, "receiver": receiver,
            "neighbor": neighbor, "edge_attr": directed}


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    train, val, _, cache = baseline.load_prepared()
    if baseline.M.sha(OLD / "cache/receipt.json") != P["prepared_cache_receipt_sha256"] or \
            baseline.M.sha(OLD / "code_v1/manifest.json") != P["old_code_manifest_sha256"] or \
            baseline.M.sha(ROOT / baseline.P["frozen_ae"]) != P["frozen_ae_sha256"]:
        raise ValueError("Frozen input hash mismatch")
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    raw_manifest = json.loads((OLD / "raw_data_manifest.json").read_text())
    if baseline.M.sha(OLD / "raw_data_manifest.json") != P["raw_data_manifest_sha256"]:
        raise ValueError("Raw data manifest changed")
    train_graphs, val_graphs, raw_hashes = [], [], {}
    for item in train:
        source, trajectory_id = item["source"], item["trajectory_id"]
        recorded = raw_manifest["datasets"][source]["records"][trajectory_id]
        if recorded["source_index"] != trajectory_id or \
                not 0 <= trajectory_id < 60:
            raise ValueError("Source manifest order mismatch")
        path = Path(recorded["trajectory_path"])
        digest = baseline.M.sha(path)
        if digest != recorded["trajectory_sha256"]:
            raise ValueError(f"Raw train trajectory changed: {source}/{trajectory_id}")
        raw_hashes[f"{source}/{trajectory_id}"] = digest
        frames = torch.load(path, map_location="cpu", weights_only=False)
        if len(frames) != 1500:
            raise ValueError("Raw training trajectory frame count changed")
        frame0 = frames[0]
        if int(frame0.time) != 0 or int(frame0.source_index) != trajectory_id or \
                int(frame0.thermal_seed) != recorded["thermal_seed"] or \
                float(frame0.temperature_K) != float(recorded["temperature_K"]):
            raise ValueError(f"Raw training frame-zero metadata mismatch: {source}/{trajectory_id}")
        sim = normalize_dataset_edges([frames[0]], edge_multiplicity=1, edge_vector_dim=2)
        sim = normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
        train_graphs.append(graph_features(ae, norm, sim[0], item["h0"], source, trajectory_id))
        del frames, sim
    for item in val:
        val_graphs.append(graph_features(ae, norm, item["record"]["reference"],
                                         item["record"]["h0"], item["source"], item["trajectory_id"]))
    for name, graphs, records, low, high in (("train",train_graphs,train,0,59),
                                             ("validation",val_graphs,val,60,99)):
        if len(graphs) != (120 if name == "train" else 80) or \
                [(x["source"], x["trajectory_id"]) for x in graphs] != \
                [(x["source"], x["trajectory_id"]) for x in records] or \
                any(not low <= x["trajectory_id"] <= high for x in graphs):
            raise ValueError(f"Graph cache split mismatch: {name}")
    folder = OUT / "graph_cache"
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(train_graphs, folder / "training.pt")
    torch.save(val_graphs, folder / "validation.pt")
    baseline.M.dump(folder / "receipt.json", {
        "status": "completed", "job_id": os.environ["PBS_JOBID"],
        "protocol_sha256": baseline.M.sha(CODE / "protocol.json"),
        "code_manifest_sha256": baseline.M.sha(CODE / "manifest.json"),
        "old_cache_files_sha256": cache["files_sha256"],
        "raw_training_trajectory_sha256": raw_hashes,
        "training_count": len(train_graphs), "validation_count": len(val_graphs),
        "training_sha256": baseline.M.sha(folder / "training.pt"),
        "validation_sha256": baseline.M.sha(folder / "validation.pt"),
        "wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
