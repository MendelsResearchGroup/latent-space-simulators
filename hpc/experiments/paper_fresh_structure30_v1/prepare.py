"""Freeze a response-blind, topology-disjoint archive cohort before physics."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = ROOT / "hpc/experiments/paper_fresh_structure30_v1"
OUT = ROOT / "notebooks/results/paper_fresh_structure30_v1"
PREFIX = ROOT / "data/mini_data_converted.manifest.json"
FULL = ROOT / "data/mini_data_full200.manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_signature(graph: Data) -> tuple[str, int, int]:
    undirected = nx.Graph()
    undirected.add_nodes_from(range(int(graph.num_nodes)))
    undirected.add_edges_from(graph.edge_index.T.tolist())
    return (nx.weisfeiler_lehman_graph_hash(undirected, iterations=3),
            undirected.number_of_nodes(), undirected.number_of_edges())


def main() -> None:
    protocol = json.loads((CODE / "protocol.json").read_text())
    prefix = json.loads(PREFIX.read_text())
    full = json.loads(FULL.read_text())
    if prefix["archive_sha256"] != protocol["archive_sha256"]:
        raise ValueError("Recorded source archive identity changed")
    if full["archive_sha256"] != protocol["archive_sha256"] or full["prefix_manifest_sha256"] != sha256(PREFIX):
        raise ValueError("Conversion manifest ancestry changed")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Fresh cohort output already exists: {OUT}")

    source_order = protocol["source_order"]
    category_for = protocol["source_categories"]
    selected_current = {
        category: {row["topology_sha256"] for row in full["records"][category]}
        for category in category_for.values()
    }
    if any(len(groups) != 200 for groups in selected_current.values()):
        raise ValueError("Current200 topology identities changed")

    datasets: dict[str, list] = {}
    graph_by_group: dict[str, dict[str, Data]] = {}
    records_by_group: dict[str, dict[str, list[dict]]] = {}
    signature_by_group: dict[str, dict[str, tuple[str, int, int]]] = {}
    for source in source_order:
        category = category_for[source]
        rows = prefix["records"][category]
        dataset_path = Path(prefix["outputs"][category]["path"])
        if sha256(dataset_path) != prefix["outputs"][category]["sha256"]:
            raise ValueError(f"Converted first50 dataset changed: {source}")
        datasets[source] = torch.load(dataset_path, map_location="cpu", weights_only=False, mmap=True)
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            grouped[row["topology_sha256"]].append(row)
        records_by_group[source] = dict(grouped)
        graph_by_group[source] = {}
        signature_by_group[source] = {}
        for topology, members in grouped.items():
            representative = min(members, key=lambda row: row["file_path"])
            graph = datasets[source][representative["trajectory_index"]][0]
            if graph.source_frame_index != 0 or int(graph.num_nodes) != representative["nodes"]:
                raise ValueError("Static archive graph mismatch")
            graph_by_group[source][topology] = graph
            signature_by_group[source][topology] = graph_signature(graph)

    current_signatures = {
        signature_by_group[source][topology]
        for source in source_order
        for topology in selected_current[category_for[source]]
    }
    chosen: dict[str, list[dict]] = {}
    used_signatures = set(current_signatures)
    for source_index, source in enumerate(source_order):
        category = category_for[source]
        candidates = [topology for topology in records_by_group[source]
                      if topology not in selected_current[category]
                      and signature_by_group[source][topology] not in current_signatures]
        candidates.sort(key=lambda topology: (hashlib.sha256(
            f"paper_fresh_structure30_v1|{source}|{topology}".encode()).hexdigest(), topology))
        available = len(candidates)
        selected = []
        for topology in candidates:
            signature = signature_by_group[source][topology]
            if signature in used_signatures:
                continue
            selected.append(topology)
            used_signatures.add(signature)
            if len(selected) == 30:
                break
        if len(selected) != 30:
            raise ValueError(f"Only {len(selected)} eligible {source} groups; need 30")
        temperatures = [float(value) for value in protocol["temperature_grid_K"] for _ in range(5)]
        random.Random(protocol["temperature_assignment_seed"] + source_index).shuffle(temperatures)
        source_rows = []
        for local_index, (topology, temperature) in enumerate(zip(selected, temperatures)):
            representative = min(records_by_group[source][topology], key=lambda row: row["file_path"])
            new_id = 200 + local_index
            label = f"network_{new_id:05d}"
            graph = graph_by_group[source][topology]
            initial = Data(x=graph.x.clone(), edge_index=graph.edge_index.clone(),
                           edge_attr=graph.edge_attr.clone(), box=graph.box)
            target = OUT / "inputs" / source / label / "initial_graph.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            torch.save(initial, target)
            source_rows.append({
                "source": source, "source_index": new_id, "source_category": category,
                "archive_member": representative["file_path"],
                "topology_sha256": topology,
                "initial_network_identity_sha256": representative["initial_network_identity_sha256"],
                "wl3_signature": signature_by_group[source][topology][0],
                "nodes": int(graph.num_nodes), "directed_edges": int(graph.edge_index.shape[1]),
                "temperature_K": temperature,
                "initial_graph": str(target), "initial_graph_sha256": sha256(target),
            })
        chosen[source] = source_rows
        print(f"{source}: {available} eligible groups, selected {len(source_rows)}", flush=True)

    code_files = ["protocol.json", "prepare.py", "simulate.py", "simulate.pbs", "submit.py"]
    manifest = {
        "study": protocol["study"], "status": "prepared_before_physics",
        "archive_sha256": protocol["archive_sha256"],
        "source_input_basis": protocol["source_input_basis"],
        "converted_input_sha256": {
            source: prefix["outputs"][category_for[source]]["sha256"]
            for source in source_order
        },
        "prefix_manifest_sha256": sha256(PREFIX), "full_manifest_sha256": sha256(FULL),
        "code_sha256": {name: sha256(CODE / name) for name in code_files},
        "selection": protocol["selection"], "temperature_grid_K": protocol["temperature_grid_K"],
        "temperature_assignment_seed": protocol["temperature_assignment_seed"],
        "thermal_seed_bases": protocol["thermal_seed_bases"],
        "source_order": source_order, "records": chosen,
        "eligibility": {
            source: {"archive_groups": len(records_by_group[source]),
                     "current200_groups": len(selected_current[category_for[source]]),
                     "unused_labeled_topology_groups": len(records_by_group[source]) - 200,
                     "wl3_excluded_unused": sum(1 for topology in records_by_group[source]
                                                if topology not in selected_current[category_for[source]]
                                                and signature_by_group[source][topology] in current_signatures)}
            for source in source_order
        },
        "response_access": "No archive response fields or nonzero trajectory frames accessed by selector",
    }
    pending = OUT / "cohort_manifest.json.pending"
    pending.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    pending.replace(OUT / "cohort_manifest.json")
    print(OUT / "cohort_manifest.json", flush=True)


if __name__ == "__main__":
    main()
