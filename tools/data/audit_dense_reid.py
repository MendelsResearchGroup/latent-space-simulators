#!/usr/bin/env python3
"""Read-only structural audit for the dense Reid trajectory chunks.

The script intentionally never writes datasets.  Its JSON output is suitable as
the factual input to a separately reviewed conversion step.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch


def _hash_topology(graph: Any) -> str:
    edges = graph.edge_index.detach().cpu().to(torch.int64).T
    # Direction is retained: canonical files use directed edges too.
    edges = edges[torch.argsort(edges[:, 1] * (int(graph.num_nodes) + 1) + edges[:, 0])]
    digest = hashlib.sha256()
    digest.update(str(int(graph.num_nodes)).encode())
    digest.update(edges.numpy().tobytes())
    return digest.hexdigest()


def _describe_value(value: Any) -> dict[str, Any]:
    if torch.is_tensor(value):
        return {"kind": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    return {"kind": type(value).__name__, "repr": repr(value)}


def _inspect_trajectory(graphs: list[Any], *, check_frames: bool) -> dict[str, Any]:
    first = graphs[0]
    result: dict[str, Any] = {
        "frames": len(graphs),
        "keys": {key: _describe_value(first[key]) for key in sorted(first.keys())},
        "nodes": int(first.num_nodes),
        "edges": int(first.edge_index.shape[1]),
        "topology_sha256": _hash_topology(first),
        "topology_constant": True,
        "shapes_constant": True,
        "finite": True,
        "edge_index_in_range": True,
        "self_loops": 0,
        "duplicate_directed_edges": 0,
        "box_reprs": set(),
        "time_values": [],
    }
    template = {key: _describe_value(first[key]) for key in first.keys()}
    frame_iter = graphs if check_frames else (graphs[0], graphs[-1])
    for graph in frame_iter:
        result["box_reprs"].add(repr(graph.box) if "box" in graph else None)
        if "time" in graph:
            result["time_values"].append(graph.time)
        if {key: _describe_value(graph[key]) for key in graph.keys()} != template:
            result["shapes_constant"] = False
        if _hash_topology(graph) != result["topology_sha256"]:
            result["topology_constant"] = False
        edge_index = graph.edge_index
        result["edge_index_in_range"] &= bool((edge_index >= 0).all() and (edge_index < graph.num_nodes).all())
        result["self_loops"] += int((edge_index[0] == edge_index[1]).sum())
        result["duplicate_directed_edges"] += int(edge_index.shape[1] - torch.unique(edge_index.T, dim=0).shape[0])
        for key in graph.keys():
            value = graph[key]
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                result["finite"] &= bool(torch.isfinite(value).all())
    result["box_reprs"] = sorted(result["box_reprs"])
    if result["time_values"]:
        result["time_values"] = {
            "first": result["time_values"][0], "last": result["time_values"][-1],
            "unique_diffs": sorted(set(b - a for a, b in zip(result["time_values"], result["time_values"][1:]))),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-frames", action="store_true", help="Check every dense frame, not just endpoints.")
    args = parser.parse_args()
    dense_root = args.root / "data_reid_with_angles"
    registry_path = dense_root / "data_registry.csv"
    with registry_path.open(newline="") as handle:
        registry = list(csv.DictReader(handle))
    chunk_paths = sorted((dense_root / "stiff_with_angles").glob("chunk_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    registered = [Path(row["file_path"]).name for row in registry]
    report: dict[str, Any] = {
        "dense": {
            "registry_rows": len(registry), "registry_sim_ids": [int(r["sim_id"]) for r in registry],
            "registry_chunk_names_unique": len(set(registered)), "chunk_files": len(chunk_paths),
            "chunk_indices": [int(p.stem.split("_")[-1]) for p in chunk_paths],
            "trajectories": [],
        },
        "canonical": {},
    }
    for index, path in enumerate(chunk_paths):
        graphs = torch.load(path, map_location="cpu", weights_only=False)
        audit = _inspect_trajectory(graphs, check_frames=args.all_frames)
        audit["chunk"] = path.name
        report["dense"]["trajectories"].append(audit)
        if index % 100 == 0:
            print(f"audited dense chunk {index}/{len(chunk_paths)}", flush=True)
    for name in ("reid_200_frames.pt", "real_reid_200_frames.pt"):
        trajectories = torch.load(args.root / name, map_location="cpu", weights_only=False)
        report["canonical"][name] = [_inspect_trajectory(graphs, check_frames=True) for graphs in trajectories]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
