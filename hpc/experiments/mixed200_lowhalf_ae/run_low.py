"""Lower-T split adapter around the frozen, unchanged AE-only runner."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
BASE = ROOT / PROTOCOL["base_frozen_code"]
OUT = ROOT / "notebooks/results/mixed200_lowhalf_ae"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


assert sha(BASE / "run.py") == PROTOCOL["base_run_sha256"]
assert sha(BASE / "manifest.json") == PROTOCOL["base_manifest_sha256"]
spec = importlib.util.spec_from_file_location("frozen_mixed200_ae_run", BASE / "run.py")
assert spec and spec.loader
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.CODE = CODE
base.OUT = OUT


def low_source_spec(manifest: dict, split: dict) -> dict:
    mixture = []
    for name in split["sources"]:
        mixture.append({"name": name, "label": name, "path": manifest["datasets"][name]["cache_path"],
                        "train_count": 20, "val_count": len(split["validation_ids"]),
                        "split_indices": {"train": split["train_ids_by_count"]["20"],
                                          "val": split["validation_ids"], "test": []}})
    return {"name": "mixed200_lowhalf_ae", "label": "mixed200_lowhalf_ae",
            "path": mixture[0]["path"], "dataset_name": "mixed200_lowhalf_ae",
            "source_name": "mixed200_lowhalf_ae", "coordinate_normalization": "position_normalization",
            "dataset_mixture": mixture}


base.source_spec = low_source_spec


def grouped_metrics(folder: Path, manifest: dict, split: dict) -> None:
    path = folder / "development"
    prefix = pd.read_csv(path / "per_network_prefix.csv")
    frames = pd.read_csv(path / "per_network_frame.csv")
    metadata = []
    for source in split["sources"]:
        records = manifest["datasets"][source]["records"]
        for i in split["development_ids"]:
            temperature = float(records[i]["temperature_K"])
            metadata.append({"source": source, "trajectory_id": i, "temperature_K": temperature,
                             "temperature_half": "lower" if temperature in (0.1, 1.0, 5.0) else "higher"})
    groups = pd.DataFrame(metadata)
    assert len(groups) == 80 and not groups.duplicated(["source", "trajectory_id"]).any()
    groups.to_csv(path / "development_group_map.csv", index=False)
    prefix = prefix.merge(groups, on=["source", "trajectory_id"], validate="many_to_one")
    frames = frames.merge(groups, on=["source", "trajectory_id"], validate="many_to_one")
    assert len(prefix) == 80 * len(base.HORIZONS) and len(frames) == 80 * base.EVAL_FRAMES
    summary = []
    for source in split["sources"]:
        for grouping, choices in (("all", ["all"]), ("half", ["lower", "higher"]),
                                  ("temperature_K", sorted(groups.temperature_K.unique()))):
            for choice in choices:
                for horizon in base.HORIZONS:
                    subset = prefix[(prefix.source == source) & (prefix.horizon == horizon)]
                    endpoint = frames[(frames.source == source) & (frames.frame == horizon)]
                    if grouping == "half":
                        subset = subset[subset.temperature_half == choice]
                        endpoint = endpoint[endpoint.temperature_half == choice]
                    elif grouping == "temperature_K":
                        subset = subset[subset.temperature_K == choice]
                        endpoint = endpoint[endpoint.temperature_K == choice]
                    score = base.scalar_prediction_metrics(subset.true_p_ratio, subset.pred_p_ratio)
                    ep = base.scalar_prediction_metrics(endpoint.true_endpoint_p_ratio,
                                                        endpoint.pred_endpoint_p_ratio)
                    summary.append({"source": source, "grouping": grouping, "group": choice,
                                    "horizon": horizon, "p_ratio_r2": score["p_ratio_r2"],
                                    "p_ratio_mae": score["mae"],
                                    "valid": score["valid"], "total": score["total"],
                                    "true_valid": score["true_valid"],
                                    "pred_nonfinite": score["pred_nonfinite"],
                                    "endpoint_p_ratio_r2": ep["p_ratio_r2"],
                                    "endpoint_p_ratio_mae": ep["mae"],
                                    "endpoint_valid": ep["valid"], "endpoint_total": ep["total"]})
    pd.DataFrame(summary).to_csv(path / "source_temperature_summary.csv", index=False)


def main() -> None:
    cell = PROTOCOL["cells"][int(os.environ["PBS_ARRAY_INDEX"])]
    assert cell["target"] == "raw" and cell["latent_dim"] == 2
    base.main(cell["latent_dim"], cell["target"], cell["train_horizon"])
    manifest = json.loads((ROOT / PROTOCOL["data_manifest"]).read_text())
    split = json.loads((ROOT / PROTOCOL["split"]).read_text())
    folder = OUT / f"h{cell['train_horizon']}_d2_raw_s123"
    grouped_metrics(folder, manifest, split)
    completion = json.loads((folder / "completed.json").read_text())
    completion["temperature_groups_completed"] = True
    (folder / "completed.json").write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
