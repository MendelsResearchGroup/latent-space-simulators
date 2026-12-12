#!/usr/bin/env python3
"""Convert the archived node- and stiffness-optimized mini data once.

The archive contains legacy pickles with ``network.Box`` objects.  This
converter imports that module only to deserialize the archive and writes the
project's normal ``graph_utils.box.Box`` graph lists.  It intentionally keeps
the four stored edge columns unchanged: vector-x, vector-y, current length,
and spring stiffness.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from graph_utils.box import Box
from torch_geometric.data import Data


RAW_FIELDS = ("sim_id", "poisson_ratio", "data_type", "file_path")
EDGE_SCHEMA = "periodic_vector_xy_current_length_spring_stiffness_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def topology_identity(graph: Data) -> str:
    """Hash node labels and topology, grouping related re-optimizations."""
    digest = hashlib.sha256()
    digest.update(str(int(graph.num_nodes)).encode())
    edges = graph.edge_index.detach().cpu().to(torch.int64).T.contiguous()
    order = torch.argsort(edges[:, 0] * int(graph.num_nodes) + edges[:, 1])
    digest.update(edges[order].contiguous().numpy().tobytes())
    return digest.hexdigest()


def initial_identity(graph: Data) -> str:
    """Hash exact initial geometry, topology and stored edge attributes."""
    digest = hashlib.sha256()
    digest.update(str(int(graph.num_nodes)).encode())
    for value in (graph.x, graph.edge_index, graph.edge_attr):
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def canonical_frame(graph: Data, row: dict[str, str], frame: int) -> Data:
    if set(graph.keys()) != {"x", "edge_index", "edge_attr", "box"}:
        raise ValueError(f"{row['file_path']} frame {frame}: unexpected fields {sorted(graph.keys())}")
    if graph.x.dtype != torch.float32 or graph.x.ndim != 2 or graph.x.shape[1] != 2:
        raise ValueError(f"{row['file_path']} frame {frame}: x must be float32 [nodes, 2]")
    if graph.edge_index.dtype != torch.int64 or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise ValueError(f"{row['file_path']} frame {frame}: invalid edge_index")
    if graph.edge_attr.dtype != torch.float32 or graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 4:
        raise ValueError(f"{row['file_path']} frame {frame}: edge_attr must be float32 [edges, 4]")
    if graph.edge_attr.shape[0] != graph.edge_index.shape[1]:
        raise ValueError(f"{row['file_path']} frame {frame}: edge rows do not match edge_index")
    if not (torch.isfinite(graph.x).all() and torch.isfinite(graph.edge_attr).all()):
        raise ValueError(f"{row['file_path']} frame {frame}: non-finite values")
    if not bool(((graph.edge_index >= 0) & (graph.edge_index < graph.num_nodes)).all()):
        raise ValueError(f"{row['file_path']} frame {frame}: edge index outside node range")
    raw_box = graph.box
    box = Box(raw_box.x1, raw_box.x2, raw_box.y1, raw_box.y2, raw_box.z1, raw_box.z2)
    if not all(torch.isfinite(torch.tensor(v)).item() for v in (box.x1, box.x2, box.y1, box.y2, box.z1, box.z2)):
        raise ValueError(f"{row['file_path']} frame {frame}: non-finite box")
    output = Data(x=graph.x.clone(), edge_index=graph.edge_index.clone(), edge_attr=graph.edge_attr.clone())
    output.box = box
    output.source_name = f"mini_{row['data_type']}"
    output.source_sim_id = int(row["sim_id"])
    output.source_chunk = Path(row["file_path"]).name
    output.source_frame_index = int(frame)
    output.source_category = row["data_type"]
    output.edge_feature_schema = EDGE_SCHEMA
    return output


def read_registry(archive: Path) -> list[dict[str, str]]:
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name.endswith("data_registry_mini.csv"):
                payload = stream.extractfile(member)
                if payload is None:
                    raise ValueError("cannot read data_registry_mini.csv")
                # A streaming tar member is not seekable; csv only needs the
                # small registry payload, so materialize that one member.
                text = io.StringIO(payload.read().decode("utf-8"))
                rows = list(csv.DictReader(text))
                if not rows or tuple(rows[0]) != RAW_FIELDS:
                    raise ValueError("unexpected data_registry_mini.csv columns")
                return rows
    raise FileNotFoundError("data_registry_mini.csv absent from archive")


def write_dataset(path: Path, data: list) -> str:
    temp = path.with_suffix(path.suffix + ".partial")
    torch.save(data, temp)
    temp.replace(path)
    return sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/data_mini.tar.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--cohort-count", type=int, default=120)
    parser.add_argument("--split-seed", type=int, default=123)
    args = parser.parse_args()
    if args.cohort_count != 120:
        raise ValueError("this frozen mini-stiffness protocol requires cohort-count=120")
    registry = read_registry(args.archive)
    by_path = {row["file_path"].removeprefix("./"): row for row in registry}
    if len(by_path) != len(registry):
        raise ValueError("registry file paths are not unique")
    counts = Counter(row["data_type"] for row in registry)
    if set(counts) != {"node_optimized", "stiff_optimized"}:
        raise ValueError(f"unexpected categories {dict(counts)}")
    trajectories = {category: [] for category in counts}
    records = {category: [] for category in counts}
    seen: set[str] = set()
    with tarfile.open(args.archive, "r|gz") as stream:
        for member in stream:
            name = member.name.removeprefix("./")
            row = by_path.get(name)
            if row is None:
                continue
            payload = stream.extractfile(member)
            if payload is None:
                raise ValueError(f"cannot read {name}")
            # PyTorch's zip reader requires seeking, while tarfile's streaming
            # member object deliberately does not provide it.
            raw = torch.load(io.BytesIO(payload.read()), map_location="cpu", weights_only=False)
            if not isinstance(raw, list) or len(raw) < 50:
                raise ValueError(f"{name}: expected at least 50 graph frames")
            converted = [canonical_frame(frame, row, index) for index, frame in enumerate(raw[:50])]
            first = converted[0]
            for frame_index, frame in enumerate(converted[1:], start=1):
                if not torch.equal(first.edge_index, frame.edge_index):
                    raise ValueError(f"{name}: topology changes at frame {frame_index}")
                if not torch.equal(first.edge_attr[:, 3], frame.edge_attr[:, 3]):
                    raise ValueError(f"{name}: spring stiffness changes at frame {frame_index}")
            category = row["data_type"]
            trajectory_index = len(trajectories[category])
            trajectories[category].append(converted)
            records[category].append({
                "trajectory_index": trajectory_index, **row,
                "archive_member": member.name,
                "raw_frame_count": len(raw), "converted_frame_count": len(converted),
                "nodes": int(first.num_nodes), "directed_edges": int(first.edge_index.shape[1]),
                "topology_sha256": topology_identity(first), "initial_network_identity_sha256": initial_identity(first),
            })
            seen.add(name)
            print(f"converted {len(seen)}/{len(registry)} {name}", flush=True)
    if seen != set(by_path):
        raise RuntimeError(f"archive members missing from registry: {len(set(by_path) - seen)}")
    if {key: len(value) for key, value in trajectories.items()} != dict(counts):
        raise RuntimeError("category count mismatch after conversion")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict] = {}
    for category in sorted(trajectories):
        path = args.output_dir / f"mini_{category}_first50.pt"
        outputs[category] = {"path": str(path.resolve()), "sha256": write_dataset(path, trajectories[category]),
                             "trajectories": len(trajectories[category]), "frames": 50}
    stiffness_records = records["stiff_optimized"]
    # Retain one deterministic representative per topology group.  Thus the
    # fixed 20/20/80 index ranges cannot split related base networks.
    grouped_records: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(stiffness_records):
        grouped_records[record["topology_sha256"]].append(index)
    group_keys = sorted(grouped_records)
    random.Random(args.split_seed).shuffle(group_keys)
    if len(group_keys) < args.cohort_count:
        raise RuntimeError(f"only {len(group_keys)} distinct stiffness topology groups; need {args.cohort_count}")
    cohort_groups = group_keys[:args.cohort_count]
    cohort_indices = [min(grouped_records[key], key=lambda index: stiffness_records[index]["file_path"]) for key in cohort_groups]
    cohort = [trajectories["stiff_optimized"][index] for index in cohort_indices]
    cohort_first20 = [trajectory[:20] for trajectory in cohort]
    prefix20 = args.output_dir / "mini_stiffness_cohort120_first20.pt"
    prefix50 = args.output_dir / "mini_stiffness_cohort120_first50.pt"
    outputs["stiffness_cohort120"] = {
        "first20_path": str(prefix20.resolve()), "first20_sha256": write_dataset(prefix20, cohort_first20),
        "first50_path": str(prefix50.resolve()), "first50_sha256": write_dataset(prefix50, cohort),
        "trajectories": len(cohort), "train_indices": list(range(20)), "val_indices": list(range(20, 40)),
        "test_indices": list(range(40, 120)), "group_count": len(cohort_groups),
    }
    manifest = {
        "dataset_name": "data_mini_converted_v1", "archive": str(args.archive.resolve()),
        "archive_sha256": sha256(args.archive), "raw_registry_fields": list(RAW_FIELDS),
        "conversion_job_id": os.environ.get("PBS_JOBID"),
        "converter_sha256": os.environ.get("LSS_CONVERTER_SHA256"),
        "converter_pbs_sha256": os.environ.get("LSS_CONVERTER_PBS_SHA256"),
        "legacy_network_module_sha256": os.environ.get("LSS_LEGACY_NETWORK_SHA256"),
        "edge_feature_schema": EDGE_SCHEMA, "raw_unserialized_fields": ["time", "angles", "rest_lengths"],
        "conversion": "legacy network.Box replaced by graph_utils.box.Box; x, edge_index, and all four edge_attr columns copied exactly", 
        "source_counts": dict(counts), "outputs": outputs, "records": records,
        "stiffness_cohort_record_indices": cohort_indices, "split_seed": args.split_seed,
        "grouping": "topology_sha256 over node count plus directed edge_index; no group occurs in more than one split",
    }
    manifest_path = args.output_dir / "mini_data_converted.manifest.json"
    temp_manifest = manifest_path.with_suffix(".json.partial")
    temp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temp_manifest.replace(manifest_path)
    prepared = {
        "source": {"dataset_name": "mini_stiffness", "source_name": "mini_stiffness",
                   "label": "Stiffness-optimized mini networks",
                   "coordinate_normalization": "position_normalization",
                   "name": "mini_stiffness", "path": str(prefix20.resolve()),
                   "dataset_mixture": [{"name": "mini_stiffness", "path": str(prefix20.resolve()),
                       "label": "Stiffness-optimized mini networks",
                       "train_count": 20, "val_count": 20,
                       "split_indices": {"train": list(range(20)), "val": list(range(20, 40)), "test": []}}]},
        "prefix_sha256": outputs["stiffness_cohort120"]["first20_sha256"],
        "evaluation_path": str(prefix50.resolve()),
        "evaluation_sha256": outputs["stiffness_cohort120"]["first50_sha256"],
        "test_indices": list(range(40, 120)), "manifest_path": str(manifest_path.resolve()),
        "split": {"train": 20, "validation": 20, "test": 80, "grouping": manifest["grouping"]},
    }
    prepared_path = Path("notebooks/results/mini_stiffness/prepared.json")
    prepared_path.parent.mkdir(parents=True, exist_ok=True)
    prepared_path.write_text(json.dumps(prepared, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path), "outputs": outputs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
