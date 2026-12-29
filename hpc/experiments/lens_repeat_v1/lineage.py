"""Read-only topology lineage audit for the low, mixed, and engineering cohorts.

Indexed edge equality proves that graph labels agree. WL hashes only create
candidate buckets; networkx exact isomorphism decides relabeled equality.
Shared identities across studies are recorded separately from within-task
split conflicts. Parent packing independence is not inferred from topology.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import torch


ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed")
SOURCE = Path("/home/alexz/GNNInverseDesign/data/data_mini")
REPEAT = ROOT / "notebooks/results/lens_repeat_v1/protocol.json"
LOW = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
FRESH = ROOT / "notebooks/results/lens_fresh_holdout_v1/protocol.json"
OUT = ROOT / "notebooks/results/lens_repeat_v1/lineage"
FAMILIES = {
    "node_low": ("node_optimized", "mini_node_optimized_200_500"),
    "stiffness_low": ("stiff_optimized", "mini_stiff_optimized_200_1500"),
}
FILE_NAMES = ("graphs.csv", "matches.csv", "summary.json", "provenance.json")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_hash(path: Path, expected: str) -> str:
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return actual


def read(path: Path):
    return json.loads(path.read_text())


def edges_from_chunk(path: Path):
    # Archived pickles contain PyG Data objects from the source project.
    frames = torch.load(path, map_location="cpu", weights_only=False)
    first = frames[0]
    n = int(first.x.shape[0])
    edge_index = first.edge_index.tolist()
    return n, {(min(i, j), max(i, j)) for i, j in zip(*edge_index) if i != j}


def edges_from_lammps(path: Path):
    lines = path.read_text().splitlines()
    atom_count = next(int(line.split()[0]) for line in lines if line.strip().endswith(" atoms"))
    bond_count = next(int(line.split()[0]) for line in lines if line.strip().endswith(" bonds"))
    start = next(i for i, line in enumerate(lines) if line.startswith("Bonds #")) + 2
    bonds = [line.split() for line in lines[start:start + bond_count]]
    if len(bonds) != bond_count or any(len(b) < 4 for b in bonds):
        raise ValueError(f"Invalid bond section: {path}")
    edges = {(min(int(b[2]), int(b[3])) - 1, max(int(b[2]), int(b[3])) - 1) for b in bonds}
    return atom_count, edges


def indexed_hash(n, edges):
    payload = json.dumps([n, sorted(map(list, edges))], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def graph_from_edges(n, edges):
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    if graph.number_of_edges() != len(edges):
        raise ValueError("Duplicate or invalid bond list")
    return graph


def role(row, repeat):
    if row["cohort"] == "engineering":
        return "engineering_original"
    if row["cohort"] == "mixed":
        return "mixed_all"
    i = row["source_index"]
    if i in repeat["validation"]:
        return "validation"
    if i in repeat["evaluation"]:
        return "evaluation"
    return "training_pool"


def collect():
    repeat, low, fresh = read(REPEAT), read(LOW), read(FRESH)
    provenance = {str(p): sha(p) for p in (REPEAT, LOW, FRESH, Path(__file__))}
    for relative, expected in repeat["inputs"].items():
        if relative in ("notebooks/results/mini_temperature200_frames500/data_manifest.json",
                        "notebooks/results/lens_fresh_holdout_v1/protocol.json"):
            require_hash(ROOT / relative, expected)
    if len(fresh["rows"]) != 71:
        raise ValueError("Expected 71 engineering originals")
    records, graphs = [], {}
    chunk_hashes = {}
    for family, (chunk_dir, mixed_dir) in FAMILIES.items():
        low_rows = low["datasets"][family]["records"]
        manifest_path = DATA / mixed_dir / "manifest.json"
        expected_manifest = fresh["manifests"][str(manifest_path)]
        provenance[str(manifest_path)] = require_hash(manifest_path, expected_manifest)
        mixed_rows = read(manifest_path)["records"]
        if len(low_rows) != 120 or len(mixed_rows) != 200:
            raise ValueError(f"Unexpected low/mixed count for {family}")
        if [r["source_index"] for r in low_rows] != list(range(120)):
            raise ValueError(f"Low IDs are not 0..119: {family}")
        if [r["source_index"] for r in mixed_rows] != list(range(200)):
            raise ValueError(f"Mixed IDs are not 0..199: {family}")
        for i in range(120):
            if low_rows[i]["source_chunk"] != mixed_rows[i]["source_chunk"]:
                raise ValueError(f"Low/mixed source chunk mismatch: {family} {i}")
        for cohort, source_rows in (("low", low_rows), ("mixed", mixed_rows)):
            for item in source_rows:
                i = int(item["source_index"])
                key = f"{cohort}/{family}/{i}"
                if cohort == "low":
                    path = SOURCE / chunk_dir / item["source_chunk"]
                    if path not in chunk_hashes:
                        chunk_hashes[path] = sha(path)
                    n, edges = edges_from_chunk(path)
                    artifact_hash = chunk_hashes[path]
                    declared = item["frame0_topology_sha256"]
                else:
                    path = DATA / mixed_dir / "runs" / f"network_{i:05d}" / "network.lmp"
                    n, edges = edges_from_lammps(path)
                    artifact_hash = sha(path)
                    declared = ""
                parent = SOURCE / chunk_dir / item["source_chunk"]
                if parent.exists() and parent not in chunk_hashes:
                    chunk_hashes[parent] = sha(parent)
                graph = graph_from_edges(n, edges)
                graphs[key] = graph
                record = {
                    "key": key, "cohort": cohort, "family": family,
                    "source_index": i, "source_chunk": item["source_chunk"],
                    "parent_chunk_path": str(parent) if parent.exists() else "",
                    "parent_chunk_sha256": chunk_hashes.get(parent, ""),
                    "artifact": str(path), "artifact_sha256": artifact_hash,
                    "declared_topology_sha256": declared,
                    "indexed_topology_sha256": indexed_hash(n, edges),
                    "nodes": n, "edges": len(edges),
                    "degree_sequence_sha256": hashlib.sha256(json.dumps(sorted(dict(graph.degree()).values())).encode()).hexdigest(),
                    "wl_hash": nx.weisfeiler_lehman_graph_hash(graph, iterations=5),
                    "parent_chunk_indexed_equal": "", "parent_chunk_isomorphic": "",
                }
                record["role"] = role(record, repeat)
                record["repeat_training_draws"] = ",".join(
                    draw for draw, split in repeat["splits"].items()
                    if draw.startswith("p") and cohort == "low" and i in split[family]
                )
                record["calibration_reference"] = cohort == "low" and family == "node_low" and i == repeat["engineering"]["reference"]
                records.append(record)
        for item in (r for r in fresh["rows"] if r["source"] == family):
            i = int(item["index"])
            path = Path(item["folder"]) / "network.lmp"
            artifact_hash = require_hash(path, item["network_sha256"])
            chunk = Path(item["chunk"])
            if chunk not in chunk_hashes:
                chunk_hashes[chunk] = require_hash(chunk, item["chunk_hash"])
            else:
                require_hash(chunk, item["chunk_hash"])
            n, edges = edges_from_lammps(path)
            graph = graph_from_edges(n, edges)
            parent_n, parent_edges = edges_from_chunk(chunk)
            parent_graph = graph_from_edges(parent_n, parent_edges)
            parent_indexed_equal = n == parent_n and edges == parent_edges
            parent_isomorphic = nx.is_isomorphic(graph, parent_graph)
            if not parent_isomorphic:
                raise ValueError(f"Engineering original differs from archived source chunk: {path}")
            key = f"engineering/{family}/{i}"
            graphs[key] = graph
            record = {
                "key": key, "cohort": "engineering", "family": family,
                "source_index": i, "source_chunk": chunk.name,
                "parent_chunk_path": str(chunk),
                "parent_chunk_sha256": chunk_hashes[chunk],
                "artifact": str(path), "artifact_sha256": artifact_hash,
                "declared_topology_sha256": item["topology"],
                "indexed_topology_sha256": indexed_hash(n, edges),
                "nodes": n, "edges": len(edges),
                "degree_sequence_sha256": hashlib.sha256(json.dumps(sorted(dict(graph.degree()).values())).encode()).hexdigest(),
                "wl_hash": nx.weisfeiler_lehman_graph_hash(graph, iterations=5),
                "parent_chunk_indexed_equal": parent_indexed_equal,
                "parent_chunk_isomorphic": parent_isomorphic,
                "role": "engineering_original",
                "repeat_training_draws": "", "calibration_reference": False,
            }
            records.append(record)
    if len(records) != 2 * (120 + 200) + 71:
        raise ValueError("Incomplete graph census")
    by_key = {r["key"]: r for r in records}
    for family in FAMILIES:
        for i in range(120):
            a, b = by_key[f"low/{family}/{i}"], by_key[f"mixed/{family}/{i}"]
            if a["indexed_topology_sha256"] != b["indexed_topology_sha256"]:
                raise ValueError(f"Expected indexed low/mixed match failed: {family} {i}")
    provenance.update({"host": platform.node(), "python": sys.executable,
                       "networkx": nx.__version__, "torch": torch.__version__,
                       "time_utc": datetime.now(timezone.utc).isoformat(),
                       "graphs": len(records), "source_chunk_count": len(chunk_hashes)})
    return repeat, records, graphs, provenance


def classify(a, b, repeat):
    if a["cohort"] != b["cohort"]:
        sharing = "shared_across_experiments"
    else:
        sharing = "repeat_within_cohort"
    # Within-task conflicts compare *distinct* graph IDs assigned to distinct
    # roles. Low/mixed copies of the same source ID are expected provenance.
    roles = {a["role"], b["role"]}
    conflict = []
    if a["family"] == b["family"] and a["source_index"] != b["source_index"]:
        if a["cohort"] == b["cohort"] == "low" and "training_pool" in roles and roles & {"validation", "evaluation"}:
            draws = set(filter(None, (a["repeat_training_draws"] + "," + b["repeat_training_draws"]).split(",")))
            conflict.extend(f"repeat_model_split_{draw}" for draw in sorted(draws))
        if "engineering_original" in roles and "training_pool" in roles:
            low = a if a["cohort"] == "low" else b
            conflict.extend(f"engineering_vs_model_training_{draw}" for draw in low["repeat_training_draws"].split(",") if draw)
        if "engineering_original" in roles and "validation" in roles:
            conflict.append("engineering_vs_model_validation")
        if "engineering_original" in roles and (a["calibration_reference"] or b["calibration_reference"]):
            conflict.append("engineering_vs_response_selected_reference")
    return sharing, ";".join(conflict)


def matches(records, graphs, repeat):
    buckets = defaultdict(list)
    for row in records:
        signature = (row["nodes"], row["edges"], row["degree_sequence_sha256"], row["wl_hash"])
        buckets[signature].append(row)
    found = []
    candidate_count = 0
    exact_count = 0
    for group in buckets.values():
        for a, b in itertools.combinations(group, 2):
            candidate_count += 1
            indexed = a["indexed_topology_sha256"] == b["indexed_topology_sha256"]
            if indexed:
                exact = True
            else:
                exact_count += 1
                exact = nx.is_isomorphic(graphs[a["key"]], graphs[b["key"]])
            if not exact:
                continue
            sharing, conflict = classify(a, b, repeat)
            found.append({
                "key_a": a["key"], "key_b": b["key"],
                "family_a": a["family"], "family_b": b["family"],
                "cohort_a": a["cohort"], "cohort_b": b["cohort"],
                "role_a": a["role"], "role_b": b["role"],
                "source_index_a": a["source_index"], "source_index_b": b["source_index"],
                "source_chunk_a": a["source_chunk"], "source_chunk_b": b["source_chunk"],
                "parent_chunk_sha256_a": a["parent_chunk_sha256"],
                "parent_chunk_sha256_b": b["parent_chunk_sha256"],
                "indexed_equal": indexed, "relabeled_only": not indexed,
                "sharing": sharing, "within_task_conflict": conflict,
            })
    return found, candidate_count, exact_count


def write_csv(path: Path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT}")
    os.nice(8)
    # Archived PyG pickles resolve their Data classes through this source tree.
    sys.path.insert(0, str(SOURCE.parents[1]))
    repeat, records, graphs, provenance = collect()
    found, candidates, exact_checks = matches(records, graphs, repeat)
    if len(found) == 0:
        raise ValueError("Expected low/mixed shared topologies were not found")
    summary = {
        "graphs": len(records),
        "counts": dict(Counter((r["cohort"] + "/" + r["family"]) for r in records)),
        "expected_indexed_low_mixed_matches": 240,
        "candidate_pairs_after_wl": candidates,
        "nonindexed_exact_isomorphism_checks": exact_checks,
        "exact_matches": len(found),
        "indexed_matches": sum(r["indexed_equal"] for r in found),
        "relabeled_only_matches": sum(r["relabeled_only"] for r in found),
        "within_task_conflict_pairs": sum(bool(r["within_task_conflict"]) for r in found),
        "conflict_types": dict(Counter(t for r in found for t in r["within_task_conflict"].split(";") if t)),
        "sharing": dict(Counter(r["sharing"] for r in found)),
        "interpretation_boundary": "Graph identity does not prove distinct or shared parent packing. Shared low/mixed and repeated historical cohorts are provenance, not automatically leakage within a task.",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUT / "graphs.csv", records)
    write_csv(OUT / "matches.csv", found)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "graphs": len(records), "matches": len(found),
                      "conflicts": summary["within_task_conflict_pairs"]}), flush=True)


if __name__ == "__main__":
    main()
