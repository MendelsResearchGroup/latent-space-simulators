"""Audit and cache the reduced-T data, then run one frozen canonical AE cell."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_temperature_ae"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
BASE = ROOT / PROTOCOL["base_frozen_code"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare() -> dict:
    audit = imported("frozen_data_audit", CODE / "prepare_base.py")
    audit.BASE = Path(PROTOCOL["source_root"])
    audit.OUT = OUT
    audit.CACHE = OUT / "data"
    datasets, topology = {}, {}
    for name, family in (("node_mixed", "mini_node_optimized_200_500"),
                         ("stiffness_mixed", "mini_stiff_optimized_200_1500")):
        datasets[name], topology[name] = audit.audit_source(name, "mixed", family)
    assert not set(topology["node_mixed"]).intersection(topology["stiffness_mixed"])
    old = json.loads((ROOT / "notebooks/results/mixed200_horizon_count/data_manifest.json").read_text())
    for name in PROTOCOL["sources"]:
        newer, earlier = datasets[name]["records"], old["datasets"][name]["records"]
        assert len(newer) == len(earlier) == 120
        assert all(a["source_index"] == b["source_index"] and
                   a["source_chunk"] == b["source_chunk"] and
                   a["thermal_seed"] == b["thermal_seed"] and
                   a["frame0_topology_sha256"] == b["frame0_topology_sha256"]
                   for a, b in zip(newer, earlier)), name
    manifest = {"status": "complete", "study": PROTOCOL["study"],
                "pbs_job_id": os.environ.get("PBS_JOBID"), "source_frames": 1500,
                "cached_prefix_frames": 500, "saved_md_step_stride": 200,
                "cached_time_range_md_steps": [0, 99800],
                "cached_total_axial_strain": 0.00998,
                "source_root": PROTOCOL["source_root"],
                "split": {"train_pool": list(range(60)), "validation": list(range(60, 80)),
                          "development": list(range(80, 120)), "reserved_final_start": 120},
                "pairing": "Source chunk, index, thermal seed and frame-zero topology match the old mixed-temperature data for IDs0..119 within each source.",
                "cache_mutation": "Only source_sim_id assigned; first500 raw graph frames unchanged.",
                "datasets": datasets, "audit_script_sha256": sha(CODE / "prepare_base.py"),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def grouped_metrics(folder: Path, manifest: dict, split: dict, base) -> None:
    path = folder / "development"
    prefix = pd.read_csv(path / "per_network_prefix.csv")
    frames = pd.read_csv(path / "per_network_frame.csv")
    metadata = pd.DataFrame([
        {"source": source, "trajectory_id": i,
         "temperature_K": float(manifest["datasets"][source]["records"][i]["temperature_K"])}
        for source in split["sources"] for i in split["development_ids"]
    ])
    assert len(metadata) == 80 and not metadata.duplicated(["source", "trajectory_id"]).any()
    metadata.to_csv(path / "development_group_map.csv", index=False)
    prefix = prefix.merge(metadata, on=["source", "trajectory_id"], validate="many_to_one")
    frames = frames.merge(metadata, on=["source", "trajectory_id"], validate="many_to_one")
    assert len(prefix) == 80 * len(base.HORIZONS) and len(frames) == 80 * base.EVAL_FRAMES
    summary = []
    for source in split["sources"]:
        for group in ("all", *sorted(metadata.temperature_K.unique())):
            for horizon in base.HORIZONS:
                selected = prefix[(prefix.source == source) & (prefix.horizon == horizon)]
                endpoint = frames[(frames.source == source) & (frames.frame == horizon)]
                if group != "all":
                    selected = selected[selected.temperature_K == group]
                    endpoint = endpoint[endpoint.temperature_K == group]
                score = base.scalar_prediction_metrics(selected.true_p_ratio, selected.pred_p_ratio)
                ep = base.scalar_prediction_metrics(endpoint.true_endpoint_p_ratio,
                                                    endpoint.pred_endpoint_p_ratio)
                summary.append({"source": source, "group": group, "horizon": horizon,
                                "p_ratio_r2": score["p_ratio_r2"], "p_ratio_mae": score["mae"],
                                "valid": score["valid"], "total": score["total"],
                                "true_valid": score["true_valid"], "pred_nonfinite": score["pred_nonfinite"],
                                "endpoint_p_ratio_r2": ep["p_ratio_r2"],
                                "endpoint_p_ratio_mae": ep["mae"],
                                "endpoint_valid": ep["valid"], "endpoint_total": ep["total"]})
    pd.DataFrame(summary).to_csv(path / "source_temperature_summary.csv", index=False)


def main() -> None:
    assert sha(BASE / "run.py") == PROTOCOL["base_run_sha256"]
    assert sha(BASE / "manifest.json") == PROTOCOL["base_manifest_sha256"]
    split = json.loads((ROOT / PROTOCOL["split"]).read_text())
    assert split["sources"] == PROTOCOL["sources"]
    assert len(split["train_ids_by_count"]["20"]) == 20
    assert split["validation_ids"] == list(range(60, 80))
    assert split["development_ids"] == list(range(80, 120))
    assert max(split["train_ids_by_count"]["20"]) < 60
    manifest = prepare()
    base = imported("frozen_reduced_ae", BASE / "run.py")
    base.CODE, base.OUT = CODE, OUT
    base.main(2, "raw", 499)
    folder = OUT / "h499_d2_raw_s123"
    grouped_metrics(folder, manifest, split, base)
    completion = json.loads((folder / "completed.json").read_text())
    completion["temperature_groups_completed"] = True
    (folder / "completed.json").write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
