"""CPU end-to-end prediction timing on a fixed reused fresh-structure cohort."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import resource
import sys
import time
import types
from pathlib import Path

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_inference_speed_v1"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_matched_gnn60_v1 import evaluate_transfer as F
from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E

SOURCE_ORDER = ("node_mixed", "stiffness_mixed")
SEED_BASE = 904297
METHODS = ("gnn_h16_clean_s123", "gnn_h8_noise_f01_s123", "latent_h8_s123")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tick():
    return time.perf_counter_ns()


@torch.no_grad()
def gnn_prediction(sim, model, stats, mode, tuning):
    t0 = tick()
    record = E.prepare_record(FROZEN, sim)
    t1 = tick()
    normalized = tuning.rollout_many(model, [record], stats, mode, horizon=200)[0]
    t2 = tick()
    physical = E.physical(record, normalized)
    physical[:3] = E.physical(record, record["positions"][:3])
    physical[0] = record["physical_reference"].x[:, :2].double().numpy()
    t3 = tick()
    return physical, {"graph_prepare_ns": t1-t0, "static_encode_ns": 0,
                      "propagate_ns": t2-t1, "decode_ns": 0, "physical_invert_ns": t3-t2,
                      "total_ns": t3-t0}


@torch.no_grad()
def latent_prediction(sim, model, stats, ae, norm, frozen):
    t0 = tick()
    record = E.prepare_record(frozen, sim)
    t1 = tick()
    record["h0"] = frozen.T.E.L.static_reference(ae, norm, sim)
    z = frozen.T.E.L.encode_times(ae, norm, sim, [0, 1, 2])
    context = record["h0"].mean(0)
    item = {"source": record["source"], "trajectory_id": record["trajectory_id"],
            "z": z, "context": context, "record": record}
    t2 = tick()
    R = frozen.T.R
    window = z[None]
    tokens, mask = R.tokens_for([item], [0], train=False)
    standardized_context, encoded = R.context_features(model, context[None], tokens, mask, stats)
    future = []
    for _ in range(3, 201):
        following = R.step(model, window, standardized_context, stats, encoded, mask)
        future.append(following[0])
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    predicted_z = torch.stack(future)
    t3 = tick()
    decoded = frozen.T.E.L.decode_many(ae, norm, record, predicted_z)
    positions = torch.cat((record["positions"][:3], decoded))
    t4 = tick()
    physical = E.physical(record, positions)
    physical[0] = record["physical_reference"].x[:, :2].double().numpy()
    t5 = tick()
    return physical, {"graph_prepare_ns": t1-t0, "static_encode_ns": t2-t1,
                      "propagate_ns": t3-t2, "decode_ns": t4-t3, "physical_invert_ns": t5-t4,
                      "total_ns": t5-t0}


def main():
    global FROZEN
    torch.set_num_threads(8)
    if torch.get_num_threads() != 8:
        raise ValueError("Thread setting failed")
    receipt_path = OUT / "freeze_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    for path, digest in receipt["frozen_files"].items():
        if sha(path) != digest:
            raise ValueError(f"Frozen dependency changed: {path}")
    if receipt["cohort_ids"] != list(range(200, 210)) or receipt["warmup_ids"] != [210]:
        raise ValueError("Timing cohort changed")
    frozen, _, _, _, _ = F.frozen_dependencies()
    FROZEN = frozen
    ae, norm, latent_stats, latents, _ = F.load_latents(frozen)
    latent = latents["latent_h8_s123"]
    package = types.ModuleType("speed_active_dynamics")
    package.__path__ = [str(ROOT / "src/lss/dynamics")]
    sys.modules[package.__name__] = package
    tuning = importlib.import_module("speed_active_dynamics.gnn_tuning")
    gnns = {}
    for method, config in (("gnn_h16_clean_s123", "h16_clean_w64_d4_lr3e4"),
                           ("gnn_h8_noise_f01_s123", "h8_noise_f01_w64_d4_lr3e4")):
        folder = ROOT / "notebooks/results/paper_gnn_stability_v1" / f"{config}_s123"
        gnns[method] = tuning.load_tuned(folder / "best_response.pt")
        if gnns[method][2] != "acceleration":
            raise ValueError("Dynamics mode changed")
    fresh_root = ROOT / "notebooks/results/paper_fresh_structure30_v1"
    cohort = json.loads((fresh_root / "cohort_manifest.json").read_text())
    cohort_sha, freeze_sha = sha(fresh_root / "cohort_manifest.json"), sha(fresh_root / "global_freeze.json")
    resident, data_hashes = {}, {}
    load_started = tick()
    for source in SOURCE_ORDER:
        for ident in range(200, 211):
            row = cohort["records"][source][ident-200]
            if int(row["source_index"]) != ident:
                raise ValueError("Cohort identity changed")
            sim, status, digest = E.load_simulation(frozen, row, SEED_BASE, cohort_sha, freeze_sha)
            if status != "complete" or len(sim) != 201:
                raise ValueError(f"Incomplete resident trajectory: {source}/{ident}")
            resident[(source, ident)] = sim
            data_hashes[f"{source}/{ident}"] = digest
    load_ns = tick() - load_started
    if len(resident) != 22:
        raise ValueError("Resident cohort incomplete")

    def predict(method, sim):
        if method == "latent_h8_s123":
            return latent_prediction(sim, latent, latent_stats, ae, norm, frozen)
        return gnn_prediction(sim, *gnns[method], tuning)

    # Compatibility/parity on response-blind warmup IDs, outside timed measurements.
    parity = {}
    for source in SOURCE_ORDER:
        sim = resident[(source, 210)]
        for method in METHODS:
            physical, _ = predict(method, sim)
            if physical.shape[0] != 201 or physical.shape[2] != 2 or not np.isfinite(physical).all():
                raise ValueError(f"Nonfinite or incomplete warmup prediction: {source}/{method}")
            if method == "latent_h8_s123":
                record = E.prepare_record(frozen, sim)
                record["h0"] = frozen.T.E.L.static_reference(ae, norm, sim)
                z = frozen.T.E.L.encode_times(ae, norm, sim, [0, 1, 2])
                item = {"source": source, "trajectory_id": 210, "z": z,
                        "context": record["h0"].mean(0), "record": record}
                reference = frozen.T.R.rollout_paths(latent, [item], latent_stats, ae, norm)[0][2]
                difference = float(np.max(np.abs(physical-reference)))
                if difference > 1e-6:
                    raise ValueError(f"Latent reference rollout differs: {difference}")
                parity[source] = difference
    rows = []
    for repeat in range(5):
        for source in SOURCE_ORDER:
            for ident in range(200, 210):
                sim = resident[(source, ident)]
                order = METHODS if repeat % 2 == 0 else tuple(reversed(METHODS))
                for method in order:
                    physical, timings = predict(method, sim)
                    if physical.shape[0] != 201 or not np.isfinite(physical).all():
                        raise ValueError(f"Incomplete timed prediction: {source}/{ident}/{method}")
                    rows.append({"repeat": repeat, "source": source, "trajectory_id": ident,
                                 "method": method, "nodes": physical.shape[1], **timings})
                print("timed", repeat, source, ident, flush=True)
    target = OUT / "cpu_shared8_v1"
    target.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(rows)
    if len(frame) != 300:
        raise ValueError("Missing timing rows")
    frame.to_csv(target / "per_timing.csv", index=False)
    network_summary = []
    for (method, source, ident), group in frame.groupby(["method", "source", "trajectory_id"], sort=True):
        values = group.total_ns.to_numpy(float) / 1e9
        network_summary.append({"method": method, "source": source, "trajectory_id": int(ident),
                                "repeats": len(values), "median_total_s": float(np.median(values)),
                                "q25_total_s": float(np.quantile(values, .25)),
                                "q75_total_s": float(np.quantile(values, .75)),
                                "sum_total_s": float(values.sum()),
                                "median_model_only_s": float(np.median((group.total_ns-group.graph_prepare_ns).to_numpy(float)/1e9))})
    pd.DataFrame(network_summary).to_csv(target / "per_network_summary.csv", index=False)
    summary = []
    for method in METHODS:
        group = frame[frame.method == method]
        values = group.total_ns.to_numpy(float) / 1e9
        summary.append({"method": method, "runs": len(values), "networks": 20, "repeats": 5,
                        "median_total_s": float(np.median(values)),
                        "q25_total_s": float(np.quantile(values, .25)),
                        "q75_total_s": float(np.quantile(values, .75)),
                        "sum_total_s": float(values.sum()),
                        "median_model_only_s": float(np.median((group.total_ns-group.graph_prepare_ns).to_numpy(float)/1e9)),
                        **{f"sum_{stage}_s": float(group[f"{stage}_ns"].sum())/1e9 for stage in
                           ("graph_prepare", "static_encode", "propagate", "decode", "physical_invert")}})
    pd.DataFrame(summary).to_csv(target / "summary.csv", index=False)
    metadata = {"status": "completed", "job_id": os.getenv("PBS_JOBID"),
                "freeze_receipt_sha256": sha(receipt_path), "machine": platform.node(),
                "platform": platform.platform(), "python": platform.python_version(),
                "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
                "intraop_threads": 8, "dtype": "float32", "eval_no_grad": True,
                "cohort": "reused fresh structure IDs200..209/source, seed base904297",
                "warmup": "ID210/source, all methods once, excluded",
                "timing_boundary": "resident normalized trajectories to full 201 physical positions; shared E.prepare_record stacks all 201 positions and is reported separately as graph_prepare even though only first 3 positions feed inference; model_only=total-graph_prepare; disk and model loading excluded; no physics or metric scoring timed",
                "data_load_excluded_ns": load_ns,
                "model_loading_excluded": True,
                "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                   if line.startswith("model name")), "unknown"),
                "trajectory_sha256": data_hashes, "latent_reference_max_abs_warmup": parity,
                "output_sha256": {name: sha(target / name) for name in
                                  ("per_timing.csv", "per_network_summary.csv", "summary.csv")},
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (target / "completed.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
