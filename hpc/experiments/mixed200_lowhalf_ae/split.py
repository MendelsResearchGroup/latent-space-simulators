"""Metadata-only lower-half-temperature 20/source split."""
import json
import random
from collections import Counter
from pathlib import Path

TEMPERATURES = (0.1, 1.0, 5.0)
SOURCES = ("node_mixed", "stiffness_mixed")
SEED = 20261015


def make_split(manifest_path: Path, old_split_path: Path, destination: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    records = [manifest["datasets"][name]["records"] for name in SOURCES]
    assert all(len(source) == 120 for source in records)
    assert all(float(records[0][i]["temperature_K"]) == float(records[1][i]["temperature_K"])
               for i in range(120))
    old = json.loads(old_split_path.read_text())
    anchor = [i for i in old["train_ids_by_count"]["20"]
              if float(records[0][i]["temperature_K"]) in TEMPERATURES]
    assert len(anchor) == 10
    bins = {temperature: [i for i in range(60) if i not in anchor
            and float(records[0][i]["temperature_K"]) == temperature] for temperature in TEMPERATURES}
    rng = random.Random(SEED)
    for temperature in TEMPERATURES:
        rng.shuffle(bins[temperature])
    train = list(anchor)
    desired = {0.1: 7, 1.0: 7, 5.0: 6}
    for temperature in TEMPERATURES:
        need = desired[temperature] - sum(float(records[0][i]["temperature_K"]) == temperature for i in train)
        assert 0 <= need <= len(bins[temperature])
        train.extend(bins[temperature][:need])
    val = [i for i in range(60, 80) if float(records[0][i]["temperature_K"]) in TEMPERATURES]
    development = list(range(80, 120))
    assert len(train) == 20 and len(val) == 13 and len(development) == 40
    assert len(set(train + val + development)) == 73
    counts = Counter(float(records[0][i]["temperature_K"]) for i in train)
    assert max(counts.values()) - min(counts.values()) <= 1
    split = {"sources": list(SOURCES), "shuffle_seed": SEED,
             "selected_temperatures_K": list(TEMPERATURES),
             "anchored_all_temperature_train_ids": anchor,
             "train_ids_by_count": {"20": train}, "train_temperature_counts": {str(k): v for k, v in sorted(counts.items())},
             "validation_ids": val, "development_ids": development,
             "reserved_final_ids_start": 120,
             "validation_temperature_counts": dict(Counter(str(records[0][i]["temperature_K"]) for i in val)),
             "development_temperature_counts": dict(Counter(str(records[0][i]["temperature_K"]) for i in development))}
    destination.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
    return split


if __name__ == "__main__":
    root = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
    result = make_split(root / "notebooks/results/mixed200_horizon_count/data_manifest.json",
                        root / "notebooks/results/mixed200_horizon_count/split.json",
                        root / "notebooks/results/mixed200_lowhalf_ae/split.json")
    print(json.dumps(result, indent=2, sort_keys=True))
