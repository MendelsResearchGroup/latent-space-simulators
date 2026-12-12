#!/usr/bin/env python3
"""Create the canonical full-length 200-trajectory mini-data branches."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import torch

from convert_data_mini import canonical_frame, read_registry, sha256, topology_identity


FRAME_COUNTS = {"node_optimized": 500, "stiff_optimized": 1500}
SELECTION_SEED = 123
COUNT_PER_BRANCH = 200


def selected_paths(prefix_manifest: dict) -> tuple[list[str], list[str], dict]:
    records = prefix_manifest["records"]
    stiff = records["stiff_optimized"]
    node = records["node_optimized"]
    required = [stiff[index] for index in prefix_manifest["stiffness_cohort_record_indices"]]
    required_paths = [record["file_path"].removeprefix("./") for record in required]
    if len(required_paths) != 120 or len(set(required_paths)) != 120:
        raise ValueError("prefix stiffness cohort is not 120 unique records")
    required_topologies = {record["topology_sha256"] for record in required}
    by_topology: dict[str, list[dict]] = defaultdict(list)
    for record in stiff:
        by_topology[record["topology_sha256"]].append(record)
    candidates = sorted(set(by_topology) - required_topologies)
    random.Random(SELECTION_SEED).shuffle(candidates)
    additions = [min(by_topology[key], key=lambda record: record["file_path"]) for key in candidates[:80]]
    if len(additions) != 80:
        raise RuntimeError("fewer than 80 stiffness topology groups outside the preserved cohort")
    stiffness_paths = required_paths + [record["file_path"].removeprefix("./") for record in additions]
    node_by_topology: dict[str, list[dict]] = defaultdict(list)
    for record in node:
        node_by_topology[record["topology_sha256"]].append(record)
    node_keys = sorted(node_by_topology)
    random.Random(SELECTION_SEED).shuffle(node_keys)
    if len(node_keys) < COUNT_PER_BRANCH:
        raise RuntimeError(f"only {len(node_keys)} node topology groups; need {COUNT_PER_BRANCH}")
    node_paths = [min(node_by_topology[key], key=lambda record: record["file_path"])["file_path"].removeprefix("./")
                  for key in node_keys[:COUNT_PER_BRANCH]]
    return node_paths, stiffness_paths, {"node": node_by_topology, "stiffness": by_topology}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/data_mini.tar.gz"))
    parser.add_argument("--prefix-manifest", type=Path, default=Path("data/mini_data_converted.manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    prefix_manifest = json.loads(args.prefix_manifest.read_text())
    node_paths, stiffness_paths, groups = selected_paths(prefix_manifest)
    desired = {"node_optimized": node_paths, "stiff_optimized": stiffness_paths}
    requested = set(node_paths) | set(stiffness_paths)
    if len(requested) != 2 * COUNT_PER_BRANCH:
        raise ValueError("selected archive paths overlap or are not exactly 200 per branch")
    registry = {row["file_path"].removeprefix("./"): row for row in read_registry(args.archive)}
    if not requested <= set(registry):
        raise FileNotFoundError("selected paths absent from raw registry")
    converted: dict[str, dict[str, list]] = {category: {} for category in desired}
    selected_records: dict[str, list[dict]] = {category: [] for category in desired}
    with tarfile.open(args.archive, "r|gz") as stream:
        for member in stream:
            path = member.name.removeprefix("./")
            if path not in requested:
                continue
            row = registry[path]
            payload = stream.extractfile(member)
            if payload is None:
                raise ValueError(f"cannot read {path}")
            raw = torch.load(io.BytesIO(payload.read()), map_location="cpu", weights_only=False)
            expected_frames = FRAME_COUNTS[row["data_type"]]
            if not isinstance(raw, list) or len(raw) != expected_frames:
                raise ValueError(f"{path}: expected exactly {expected_frames} frames, received {len(raw) if isinstance(raw, list) else type(raw)}")
            trajectory = [canonical_frame(frame, row, frame_index) for frame_index, frame in enumerate(raw)]
            first = trajectory[0]
            for frame_index, frame in enumerate(trajectory[1:], start=1):
                if not torch.equal(first.edge_index, frame.edge_index):
                    raise ValueError(f"{path}: topology changes at frame {frame_index}")
                if not torch.equal(first.edge_attr[:, 3], frame.edge_attr[:, 3]):
                    raise ValueError(f"{path}: stiffness changes at frame {frame_index}")
            category = row["data_type"]
            converted[category][path] = trajectory
            selected_records[category].append({**row, "archive_member": member.name, "frames": len(trajectory),
                                               "nodes": int(first.num_nodes), "directed_edges": int(first.edge_index.shape[1]),
                                               "topology_sha256": topology_identity(first)})
            print(f"converted {sum(map(len, converted.values()))}/{2 * COUNT_PER_BRANCH} {path}", flush=True)
    if sum(map(len, converted.values())) != 2 * COUNT_PER_BRANCH:
        raise RuntimeError("archive ended before all selected trajectories were converted")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {"node_optimized": args.output_dir / "mini_node_optimized_200_500.pt",
                    "stiff_optimized": args.output_dir / "mini_stiff_optimized_200_1500.pt"}
    outputs = {}
    for category, output in output_paths.items():
        ordered = [converted[category][path] for path in desired[category]]
        temporary = output.with_suffix(output.suffix + ".partial")
        torch.save(ordered, temporary)
        temporary.replace(output)
        outputs[category] = {"path": str(output.resolve()), "sha256": sha256(output),
                             "trajectories": len(ordered), "frames_per_trajectory": FRAME_COUNTS[category]}
    manifest = {
        "dataset_name": "data_mini_full200_v1", "selection_seed": SELECTION_SEED,
        "selection": {"node_optimized": "seed123 shuffled topology groups; lexical representative", 
                      "stiff_optimized": "preserve prefix cohort ordered first120; seed123 shuffled remaining topology groups; lexical representative"},
        "archive": str(args.archive.resolve()), "archive_sha256": sha256(args.archive),
        "prefix_manifest": str(args.prefix_manifest.resolve()), "prefix_manifest_sha256": sha256(args.prefix_manifest),
        "outputs": outputs, "selected_paths": desired, "records": selected_records,
        "edge_feature_schema": "periodic_vector_xy_current_length_spring_stiffness_v1",
        "validation": "all available raw frames retained (node=500, stiffness=1500); every frame checked for canonical fields, finite values, fixed topology, and fixed column-3 stiffness",
        "resource_note": "streamed archive; 8 CPUs/64GB shared request sized for full graph-object retention and serialization overhead",
    }
    manifest_path = args.output_dir / "mini_data_full200.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path), "outputs": outputs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
