"""Extend the verified 120/source raw prefixes to 200/source without changing old caches."""
from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path

import torch

import common as M


def topology_sha(graph) -> str:
    edge = graph.edge_index.detach().cpu().contiguous()
    nodes = int(getattr(graph, "num_nodes", graph.x.shape[0]))
    return hashlib.sha256(
        f"nodes={nodes};shape={tuple(edge.shape)};dtype={edge.dtype};".encode()
        + edge.numpy().tobytes()).hexdigest()


def build(root: Path, old_manifest: dict, out: Path, sources: list[str]) -> dict:
    cache_dir = out / "raw_data"
    cache_dir.mkdir(parents=True, exist_ok=False)
    datasets = {}
    for source in sources:
        old = old_manifest["datasets"][source]
        assert M.sha(Path(old["cache_path"])) == old["cache_sha256"]
        raw_path = Path(old["manifest_path"])
        recipe_path = Path(old["recipe_path"])
        assert M.sha(raw_path) == old["manifest_sha256"]
        assert M.sha(recipe_path) == old["recipe_sha256"]
        raw = json.loads(raw_path.read_text())
        assert raw["status"] == "complete" and raw["source_trajectory_count"] == 200
        assert raw["frames_per_trajectory"] == 1500
        assert len(raw["records"]) == 200 and len(old["records"]) == 120
        prefixes = torch.load(old["cache_path"], map_location="cpu", weights_only=False)
        assert len(prefixes) == 120
        records = list(old["records"])
        for i in range(120):
            a, b = records[i], raw["records"][i]
            assert a["source_index"] == b["source_index"] == i
            assert a["trajectory_sha256"] == b["sha256"]
            assert a["source_chunk"] == b["source_chunk"]
            assert a["thermal_seed"] == b["thermal_seed"]
            assert float(a["temperature_K"]) == float(b["temperature_K"])
            assert int(prefixes[i][0].source_sim_id) == i
        for i in range(120, 200):
            item = raw["records"][i]
            assert item["source_index"] == i
            path = Path(item["trajectory"])
            assert M.sha(path) == item["sha256"], (source, i)
            frames = torch.load(path, map_location="cpu", weights_only=False)
            assert len(frames) == 1500
            prefix = frames[:500]
            ref = prefix[0]
            edge = ref.edge_index
            stiff = ref.edge_attr[:, -1]
            assert all(int(graph.time) == 200 * t and
                       torch.equal(graph.edge_index, edge) and
                       torch.equal(graph.edge_attr[:, -1], stiff) and
                       bool(torch.isfinite(graph.x[:, :2]).all())
                       for t, graph in enumerate(prefix))
            for graph in prefix:
                graph.source_sim_id = i
            prefixes.append(prefix)
            records.append({"source_index": i, "source_chunk": item["source_chunk"],
                            "temperature_K": item["temperature_K"],
                            "thermal_seed": item["thermal_seed"],
                            "trajectory_path": str(path),
                            "trajectory_sha256": item["sha256"],
                            "frame0_topology_sha256": topology_sha(ref)})
            del frames
        assert len(prefixes) == len(records) == 200
        cache_path = cache_dir / f"{source}_ids000_199_frames000_499.pt"
        torch.save(prefixes, cache_path)
        cohorts = {"train": records[:60], "validation": records[60:100],
                   "test_former_dev": records[100:120], "test_fresh": records[120:200],
                   "test_all": records[100:200]}
        chunks = {name: {r["source_chunk"] for r in group} for name, group in cohorts.items()}
        topologies = {name: {r["frame0_topology_sha256"] for r in group}
                      for name, group in cohorts.items()}
        assert len({r["source_chunk"] for r in records}) == 200
        assert len({r["frame0_topology_sha256"] for r in records}) == 200
        assert not chunks["train"] & chunks["test_all"]
        assert not chunks["validation"] & chunks["test_all"]
        assert not topologies["train"] & topologies["test_all"]
        assert not topologies["validation"] & topologies["test_all"]
        cohort_metadata = {name: {"count": len(group),
            "temperature_counts": dict(sorted(Counter(str(r["temperature_K"]) for r in group).items()))}
            for name, group in cohorts.items()}
        cohort_metadata["source_chunk_overlap"] = {
            "train_test": len(chunks["train"] & chunks["test_all"]),
            "validation_test": len(chunks["validation"] & chunks["test_all"])}
        cohort_metadata["frame0_topology_overlap"] = {
            "train_test": len(topologies["train"] & topologies["test_all"]),
            "validation_test": len(topologies["validation"] & topologies["test_all"])}
        datasets[source] = {"cache_path": str(cache_path),
            "cache_sha256": M.sha(cache_path), "cache_bytes": cache_path.stat().st_size,
            "raw_manifest_path": str(raw_path), "raw_manifest_sha256": M.sha(raw_path),
            "raw_recipe_path": str(recipe_path), "raw_recipe_sha256": M.sha(recipe_path),
            "old_120_cache_sha256": old["cache_sha256"],
            "cohort_metadata": cohort_metadata, "records": records}
        del prefixes
    result = {"status": "complete", "cached_prefix_frames": 500,
              "cache_mutation": "Only source_sim_id assigned to raw frames 120..199; old frames 0..119 are copied unchanged.",
              "datasets": datasets}
    M.dump(out / "raw_data_manifest.json", result)
    return result
