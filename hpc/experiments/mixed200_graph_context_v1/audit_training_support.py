"""Read-only exact-identity audit of the frozen graph-context training cache."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "notebooks/results/mixed200_graph_context_v1"
INPUT = STUDY / "graph_cache/training.pt"
RECEIPT = STUDY / "graph_cache/receipt.json"
PROTOCOL = Path(__file__).with_name("protocol.json")
OUTPUT = STUDY / "training_support_audit.json"
SOURCES = ("node_mixed", "stiffness_mixed")


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def unique_count(rows: list[dict], key: str) -> int:
    return len({row[key] for row in rows})


def summarize(rows: list[dict]) -> dict:
    sizes = [row["nodes"] for row in rows]
    edges = [row["undirected_edges"] for row in rows]
    keys = ("reference_positions_sha256", "node_index_adjacency_sha256",
            "canonical_edge_features_sha256", "canonical_edge_stiffness_sha256",
            "original_h0_tokens_sha256", "mean_incident_stiffness_sha256")
    return {"records": len(rows), "node_range": [min(sizes), max(sizes)],
            "undirected_edge_range": [min(edges), max(edges)],
            "unique": {key: unique_count(rows, key) for key in keys}}


def main() -> None:
    torch.set_num_threads(1)
    for path in (INPUT, RECEIPT, PROTOCOL):
        if not path.is_file():
            raise FileNotFoundError(path)
    receipt = json.loads(RECEIPT.read_text())
    protocol_sha = sha_file(PROTOCOL)
    input_sha = sha_file(INPUT)
    if receipt["status"] != "completed" or receipt["training_count"] != 120:
        raise ValueError("Training-cache receipt incomplete")
    if receipt["training_sha256"] != input_sha or receipt["protocol_sha256"] != protocol_sha:
        raise ValueError("Frozen training input/protocol hash mismatch")
    records = torch.load(INPUT, map_location="cpu", weights_only=False)
    if not isinstance(records, list) or len(records) != 120:
        raise ValueError("Expected exactly 120 training graph records")

    rows = []
    seen = set()
    for item in records:
        if set(item) != {"source", "trajectory_id", "ref_pos", "h0", "receiver", "neighbor", "edge_attr"}:
            raise ValueError("Training record schema changed")
        source, network_id = item["source"], item["trajectory_id"]
        if source not in SOURCES or not isinstance(network_id, int) or not 0 <= network_id < 60:
            raise ValueError("Unexpected training source or ID")
        key = (source, network_id)
        if key in seen:
            raise ValueError("Duplicate training record")
        seen.add(key)
        position = item["ref_pos"].numpy()
        h0 = item["h0"].numpy()
        receiver = item["receiver"].numpy()
        neighbor = item["neighbor"].numpy()
        feature = item["edge_attr"].numpy()
        nodes = len(position)
        if position.shape != (nodes, 2) or h0.shape != (nodes, 16) or \
                receiver.shape != neighbor.shape or feature.shape != (len(receiver), 4) or \
                len(receiver) % 2 or not all(np.isfinite(x).all() for x in (position, h0, feature)):
            raise ValueError(f"Malformed graph {key}")
        if np.any(receiver < 0) or np.any(neighbor < 0) or \
                np.any(receiver >= nodes) or np.any(neighbor >= nodes) or \
                np.any(receiver == neighbor):
            raise ValueError(f"Invalid graph indices {key}")
        directed = {}
        for index, (from_node, to_node) in enumerate(zip(neighbor, receiver)):
            pair = (int(from_node), int(to_node))
            if pair in directed:
                raise ValueError(f"Repeated directed edge {key}/{pair}")
            directed[pair] = index
        undirected = sorted((u, v) for u, v in directed if u < v)
        if len(undirected) * 2 != len(directed) or any((v, u) not in directed for u, v in undirected):
            raise ValueError(f"Non-bidirectional edge cache {key}")
        for u, v in undirected:
            a, b = feature[directed[u, v]], feature[directed[v, u]]
            if not np.array_equal(a[2:], b[2:]):
                raise ValueError(f"Reverse-edge length/stiffness changed {key}/{u}/{v}")
        adjacency = np.asarray(undirected, dtype=np.int64).reshape(-1, 2)
        canonical_features = np.stack([feature[directed[u, v]] for u, v in undirected])
        stiffness = canonical_features[:, 3]
        incident = [[] for _ in range(nodes)]
        for (u, v), value in zip(undirected, stiffness):
            incident[u].append((v, float(value)))
            incident[v].append((u, float(value)))
        mean_k = np.asarray([sum(value for _, value in sorted(node_edges)) / len(node_edges)
                             if node_edges else 0.0 for node_edges in incident], dtype=np.float64)
        rows.append({"source": source, "trajectory_id": network_id,
                     "nodes": nodes, "undirected_edges": len(undirected),
                     "reference_positions_sha256": array_hash(position),
                     "node_index_adjacency_sha256": array_hash(adjacency),
                     "canonical_edge_features_sha256": array_hash(canonical_features),
                     "canonical_edge_stiffness_sha256": array_hash(stiffness),
                     "original_h0_tokens_sha256": array_hash(h0),
                     "mean_incident_stiffness_sha256": array_hash(mean_k)})
    if seen != {(source, network_id) for source in SOURCES for network_id in range(60)}:
        raise ValueError("Training split incomplete")

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["reference_positions_sha256"], row["node_index_adjacency_sha256"])].append(row)
    shared = [group for group in grouped.values() if len(group) > 1]
    collisions = []
    for group in shared:
        by_mean = defaultdict(list)
        for row in group:
            by_mean[row["mean_incident_stiffness_sha256"]].append(row)
        for subset in by_mean.values():
            if len({row["canonical_edge_stiffness_sha256"] for row in subset}) > 1:
                collisions.append({"networks": [f"{row['source']}/{row['trajectory_id']}" for row in subset],
                                   "distinct_edge_stiffness_patterns": unique_count(subset, "canonical_edge_stiffness_sha256")})
    output = {
        "status": "completed", "scope": "frozen graph_cache/training.pt only; IDs 0..59 per source",
        "input_sha256": input_sha, "input_receipt_sha256": sha_file(RECEIPT),
        "protocol_sha256": protocol_sha, "audit_script_sha256": sha_file(Path(__file__)),
        "method": "Exact dtype/shape/byte hashes; adjacency is sorted node-index undirected pairs; canonical edge features use directed smaller-index→larger-index records; mean incident stiffness is deterministic float64 mean of normalized cached K per node over sorted neighbors. Equality is exact, not tolerant or graph-isomorphism aware.",
        "by_source": {source: summarize([row for row in rows if row["source"] == source]) for source in SOURCES},
        "pooled": summarize(rows),
        "same_reference_positions_and_node_index_adjacency": {
            "groups_with_multiple_records": len(shared),
            "records_in_shared_groups": sum(len(group) for group in shared),
            "groups_with_multiple_edge_stiffness_patterns": sum(unique_count(group, "canonical_edge_stiffness_sha256") > 1 for group in shared),
            "exact_mean_incident_K_collision_with_distinct_edge_K": collisions,
        },
        "caveat": "No exact collision does not establish sufficiency of mean pooling; node-index adjacency equality does not establish graph isomorphism. No validation/test tensors, model rollout, gradients or physical-response scores were read.",
    }
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
