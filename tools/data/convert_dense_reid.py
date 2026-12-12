#!/usr/bin/env python3
"""Build audited, canonical dense-Reid subsets from immutable raw chunks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import resource
from collections import Counter
from pathlib import Path

import torch
from graph_utils.box import Box


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(graph) -> str:
    """Initial geometry/topology/stiffness identity for split grouping."""
    digest = hashlib.sha256()
    digest.update(str(int(graph.num_nodes)).encode())
    digest.update(graph.x.detach().cpu().contiguous().numpy().tobytes())
    digest.update(graph.edge_index.detach().cpu().contiguous().numpy().tobytes())
    digest.update(graph.edge_attr.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate(graphs, sim_id: int, chunk: str) -> dict:
    if len(graphs) != 1000:
        raise ValueError(f"{chunk}: expected 1000 frames, got {len(graphs)}")
    first = graphs[0]
    keys = set(first.keys())
    expected = {"x", "edge_index", "edge_attr", "box"}
    if keys != expected:
        raise ValueError(f"{chunk}: fields {sorted(keys)} != {sorted(expected)}")
    network_id = identity(first)
    static_stiffness = first.edge_attr[:, 3]
    for frame_index, graph in enumerate(graphs):
        if set(graph.keys()) != expected or graph.x.ndim != 2 or graph.x.shape[1] != 2:
            raise ValueError(f"{chunk} frame {frame_index}: invalid field set or x shape")
        if (graph.edge_index.shape[0] != 2 or graph.edge_attr.ndim != 2
                or graph.edge_attr.shape[1] != 4 or graph.edge_attr.shape[0] != graph.edge_index.shape[1]):
            raise ValueError(f"{chunk} frame {frame_index}: invalid edge tensors")
        if graph.x.dtype != torch.float32 or graph.edge_index.dtype != torch.int64 or graph.edge_attr.dtype != torch.float32:
            raise ValueError(f"{chunk} frame {frame_index}: unexpected dtypes")
        if not (torch.isfinite(graph.x).all() and torch.isfinite(graph.edge_attr).all()):
            raise ValueError(f"{chunk} frame {frame_index}: non-finite tensor")
        if not bool(((graph.edge_index >= 0) & (graph.edge_index < graph.num_nodes)).all()):
            raise ValueError(f"{chunk} frame {frame_index}: edge index outside node range")
        if graph.x.shape != first.x.shape or graph.edge_index.shape != first.edge_index.shape or graph.edge_attr.shape != first.edge_attr.shape:
            raise ValueError(f"{chunk} frame {frame_index}: shape changes within trajectory")
        if not torch.equal(graph.edge_index, first.edge_index):
            raise ValueError(f"{chunk} frame {frame_index}: topology changes within trajectory")
        if not torch.equal(graph.edge_attr[:, 3], static_stiffness):
            raise ValueError(f"{chunk} frame {frame_index}: stiffness column changes")
        box_values = (graph.box.x1, graph.box.x2, graph.box.y1, graph.box.y2, graph.box.z1, graph.box.z2)
        if not all(torch.isfinite(torch.tensor(value)).item() for value in box_values):
            raise ValueError(f"{chunk} frame {frame_index}: non-finite box")
        box_width = torch.tensor(
            [graph.box.x2 - graph.box.x1, graph.box.y2 - graph.box.y1], dtype=graph.x.dtype
        )
        if not bool((box_width > 0).all()):
            raise ValueError(f"{chunk} frame {frame_index}: degenerate xy box")
        source, target = graph.edge_index
        displacement = graph.x[source] - graph.x[target]
        displacement = displacement - torch.round(displacement / box_width) * box_width
        if not torch.allclose(graph.edge_attr[:, :2], displacement, rtol=0.0, atol=2e-6):
            raise ValueError(f"{chunk} frame {frame_index}: edge displacement does not match positions")
        if not torch.allclose(graph.edge_attr[:, 2], displacement.norm(dim=1), rtol=0.0, atol=2e-6):
            raise ValueError(f"{chunk} frame {frame_index}: edge length does not match positions")
    return {"source_sim_id": sim_id, "chunk": chunk, "network_identity_sha256": network_id,
            "nodes": int(first.num_nodes), "directed_edges": int(first.edge_index.shape[1]),
            "box": [first.box.x1, first.box.x2, first.box.y1, first.box.y2, first.box.z1, first.box.z2]}


def canonicalize(graphs, sim_id: int, chunk_index: int) -> None:
    for frame_index, graph in enumerate(graphs):
        raw_box = graph.box
        graph.box = Box(raw_box.x1, raw_box.x2, raw_box.y1, raw_box.y2, raw_box.z1, raw_box.z2)
        graph.source_name = "reid_dense"
        graph.source_sim_id = sim_id
        graph.source_chunk = chunk_index
        graph.source_frame_index = frame_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    dense = args.data_root / "data_reid_with_angles"
    with (dense / "data_registry.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {int(row["sim_id"]): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(range(len(rows))):
        raise ValueError("registry sim_id values must be unique and contiguous")
    # The only selection operation: deterministic random permutation of IDs.
    candidate_ids = list(by_id)
    random.Random(args.seed).shuffle(candidate_ids)
    selected: list[dict] = []
    skipped_duplicates: list[dict] = []
    identities: set[str] = set()
    trajectories = []
    for sim_id in candidate_ids:
        row = by_id[sim_id]
        chunk = Path(row["file_path"]).name
        path = dense / "stiff_with_angles" / chunk
        graphs = torch.load(path, map_location="cpu", weights_only=False)
        audit = validate(graphs, sim_id, chunk)
        # Group exact geometry/topology/stiffness duplicates before splitting.
        if audit["network_identity_sha256"] in identities:
            skipped_duplicates.append({"source_sim_id": sim_id, "chunk": chunk,
                                       "network_identity_sha256": audit["network_identity_sha256"]})
            continue
        identities.add(audit["network_identity_sha256"])
        canonicalize(graphs, sim_id, int(chunk.removeprefix("chunk_").removesuffix(".pt")))
        audit["registry_poisson_ratio"] = float(row["poisson_ratio"])
        audit["raw_chunk_sha256"] = file_sha256(path)
        selected.append(audit)
        trajectories.append(graphs)
        print(f"selected {len(selected)}/{args.count}: sim_id={sim_id}, {chunk}", flush=True)
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise RuntimeError(f"only selected {len(selected)} distinct network identities")
    identity_counts = Counter(item["network_identity_sha256"] for item in selected)
    if max(identity_counts.values()) != 1:
        raise RuntimeError("duplicate selected network identity")
    full_path = args.data_root / "reid_with_angles_1000_frames.pt"
    prefix_path = args.data_root / "reid_with_angles_first101.pt"
    torch.save(trajectories, full_path)
    torch.save([trajectory[:101] for trajectory in trajectories], prefix_path)
    manifest = {
        "dataset_name": "dense_reid_with_angles_selected100",
        "selection": {"method": "random.Random(seed).shuffle(sim_id), retain first unique exact network identity",
                      "seed": args.seed, "selected_count": args.count, "selection_uses_response": False},
        "raw": {"registry": str((dense / "data_registry.csv").resolve()), "raw_frame_count": 1000,
                "raw_fields": ["x", "edge_index", "edge_attr", "box"], "physical_timestep": None},
        "split": {"train_indices": list(range(70)), "val_indices": list(range(70, 80)), "test_indices": list(range(80, 100)),
                  "grouping": "exact node-count + directed edge_index + edge_attr SHA-256"},
        "outputs": {"full_path": str(full_path.resolve()), "prefix_path": str(prefix_path.resolve()),
                    "full_sha256": file_sha256(full_path), "prefix_sha256": file_sha256(prefix_path)},
        "selected": selected,
        "skipped_duplicate_candidates": skipped_duplicates,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    manifest_path = args.data_root / "reid_with_angles_1000_frames.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path), "peak_rss_kib": manifest["peak_rss_kib"],
                      "sim_ids": [item["source_sim_id"] for item in selected]}), flush=True)


if __name__ == "__main__":
    main()
