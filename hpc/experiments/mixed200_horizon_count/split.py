"""Metadata-only, temperature-balanced nested training IDs for mixed-T data."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path


SOURCES = ("node_mixed", "stiffness_mixed")
COUNTS = (10, 20, 40)
SEED = 20261015


def balanced_order(manifest: dict) -> list[int]:
    records = {name: manifest["datasets"][name]["records"] for name in SOURCES}
    assert all(len(records[name]) == 120 for name in SOURCES)
    for index in range(120):
        assert records[SOURCES[0]][index]["temperature_K"] == records[SOURCES[1]][index]["temperature_K"]
        assert records[SOURCES[0]][index]["source_index"] == index
        assert records[SOURCES[1]][index]["source_index"] == index
    bins: dict[float, list[int]] = defaultdict(list)
    for index in range(60):
        bins[float(records[SOURCES[0]][index]["temperature_K"])].append(index)
    rng = random.Random(SEED)
    for temperature in sorted(bins):
        rng.shuffle(bins[temperature])
    temperatures = sorted(bins)
    rng.shuffle(temperatures)
    order = []
    for offset in range(max(map(len, bins.values()))):
        for temperature in temperatures:
            if offset < len(bins[temperature]):
                order.append(bins[temperature][offset])
    assert sorted(order) == list(range(60))
    for count in COUNTS:
        composition = Counter(float(records[SOURCES[0]][index]["temperature_K"]) for index in order[:count])
        assert max(composition.values()) - min(composition.values()) <= 1, composition
    return order


def write_split(manifest_path: Path, destination: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    order = balanced_order(manifest)
    records = manifest["datasets"][SOURCES[0]]["records"]
    split = {
        "shuffle_seed": SEED,
        "temperature_bin_order": sorted({float(records[i]["temperature_K"]) for i in range(60)}),
        "train_order": order,
        "train_ids_by_count": {str(n): order[:n] for n in COUNTS},
        "train_temperature_counts_by_count": {
            str(n): dict(Counter(str(records[i]["temperature_K"]) for i in order[:n])) for n in COUNTS
        },
        "validation_ids": list(range(60, 80)),
        "development_ids": list(range(80, 120)),
        "reserved_final_ids_start": 120,
        "sources": list(SOURCES),
    }
    assert not (set(order) & set(split["validation_ids"]))
    assert not (set(order) & set(split["development_ids"]))
    assert not (set(split["validation_ids"]) & set(split["development_ids"]))
    destination.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
    return split
