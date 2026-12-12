"""One gated physical-response evaluation of the frozen three-arm comparison."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("LSS_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))
from hpc.experiments.paper_spatial_jepa_evidence_v2 import run as E
from lss import data
from lss.dynamics.response_metrics import scalar_prediction_metrics

V = E.V
ROOT = E.ROOT
OUT = E.OUT
P = E.P
HORIZONS = tuple(P["horizons"])
ARMS = tuple(P["arms"])
SEEDS = tuple(P["seeds"])


def freeze_gate():
    V.verify_manifest()
    if (OUT / "evaluation_completed.json").exists():
        raise FileExistsError("Held-out evaluation already completed")
    identity = json.loads((OUT / "warm_identity.json").read_text())
    if identity["protocol_sha256"] != V.J.sha(E.CODE / "protocol.json"):
        raise ValueError("Predeclared evidence protocol changed")
    if identity["wrapper_sha256"] != V.J.sha(E.CODE / "run.py"):
        raise ValueError("Warm-control wrapper changed after its identity gate")
    selections = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = (OUT if arm == "warm_ae" else E.ORIGINAL) / f"{arm}_s{seed}"
            ae_receipt = json.loads((folder / "ae_completed.json").read_text())
            prop_receipt = json.loads((folder / "prop_completed.json").read_text())
            if ae_receipt["status"] != "completed" or prop_receipt["status"] != "completed":
                raise ValueError(f"Incomplete frozen fit: {arm}/{seed}")
            if arm == "warm_ae" and ae_receipt["stage"] != "cache_alias_only_no_ae_fit":
                raise ValueError("Warm AE cache alias provenance missing")
            for key, filename in (("selected_ae_sha256", "selected_ae.pt"),
                                  ("train_cache_sha256", "train_cache.pt"),
                                  ("validation_cache_sha256", "validation_cache.pt"),
                                  ("train_statistics_sha256", "train_statistics.pt")):
                if V.J.sha(folder / filename) != ae_receipt[key]:
                    raise ValueError(f"Frozen AE input changed: {arm}/{seed}/{filename}")
            if V.J.sha(folder / "selected_prop.pt") != prop_receipt["selected_prop_sha256"]:
                raise ValueError(f"Selected propagator changed: {arm}/{seed}")
            selections[f"{arm}_s{seed}"] = {
                "ae_checkpoint_sha256": ae_receipt["selected_ae_sha256"],
                "ae_selected_epoch": ae_receipt["selected_epoch"],
                "prop_checkpoint_sha256": prop_receipt["selected_prop_sha256"],
                "prop_selected_epoch": prop_receipt["selected_epoch"],
                "ae_receipt_sha256": V.J.sha(folder / "ae_completed.json"),
                "prop_receipt_sha256": V.J.sha(folder / "prop_completed.json"),
                "prop_alias_only": prop_receipt.get("stage") == "prop_alias_only_no_fit"}
    ledger = {"status": "all_15_selected_checkpoints_frozen_before_heldout_read",
              "host": platform.node(), "python": sys.version, "torch": torch.__version__,
              "protocol_sha256": V.J.sha(E.CODE / "protocol.json"),
              "evaluator_sha256": V.J.sha(Path(__file__)),
              "wrapper_sha256": V.J.sha(E.CODE / "run.py"),
              "v3_runner_sha256": V.J.sha(V.CODE / "run.py"),
              "warm_identity_sha256": V.J.sha(OUT / "warm_identity.json"),
              "selections": selections}
    V.J.dump(OUT / "frozen_selection_ledger.json", ledger)
    return selections


def load_network(source, ident):
    path = V.J.source_dir(source) / f"network_{ident:05d}.pt"
    digest = V.J.sha(path)
    sim = torch.load(path, map_location="cpu", weights_only=False)[:201]
    if len(sim) != 201 or any(int(frame.time) != 200 * t for t, frame in enumerate(sim)):
        raise ValueError(f"Wrong held-out frame count or cadence: {source}/{ident}")
    data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    data.tag_simulation_source(sim, source)
    for frame in sim:
        frame.source_sim_id = ident
    return sim, {"source": source, "trajectory_id": ident, "path": str(path), "sha256": digest}


def models(R):
    ae_models = {}
    prop_models = {}
    stats = {}
    norm = None
    for arm in ARMS:
        for seed in SEEDS:
            label = f"{arm}_s{seed}"
            folder = (OUT if arm == "warm_ae" else E.ORIGINAL) / label
            ae_hash = V.J.sha(folder / "selected_ae.pt")
            if ae_hash not in ae_models:
                ae, candidate_norm = V.J.warm_model()
                V.S.widen_node_input(ae)
                state = torch.load(folder / "selected_ae.pt", map_location="cpu", weights_only=False)
                ae.load_state_dict(state["ae_state_dict"], strict=True)
                ae_models[ae_hash] = ae.cpu().eval().requires_grad_(False)
                if norm is None:
                    norm = {k: v.cpu() for k, v in candidate_norm.items()}
            model = R.RollingHistoryGraphPropagator(attention=True)
            checkpoint = torch.load(folder / "selected_prop.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            prop_models[label] = (ae_hash, model.cpu().eval().requires_grad_(False))
            stats[label] = torch.load(folder / "train_statistics.pt", map_location="cpu", weights_only=False)
    return ae_models, prop_models, stats, norm


def record_for(R, ae, norm, sim):
    simulations = [sim]
    h0, edges = V.prepared(ae, norm, simulations)
    z = torch.stack([V.unmasked_latent(ae, norm, simulations, h0, edges, (0, t)).cpu()
                     for t in range(201)])
    record = R.M.prepare_record(sim)
    record["h0"] = h0[0].cpu()
    record["positions"] = record["positions"][:201]
    item = {"source": str(sim[0].source_name), "trajectory_id": int(sim[0].source_sim_id),
            "z": z, "context": h0[0].cpu().mean(0), "record": record}
    return item


def summarize(rows):
    table = pd.DataFrame(rows)
    results = []
    for (label, source, horizon), group in table.groupby(["label", "source", "horizon"], sort=True):
        metric = scalar_prediction_metrics(group.true_p_ratio, group.pred_p_ratio)
        result = {"label": label, "source": source, "horizon": int(horizon),
                  "p_ratio_r2": metric["p_ratio_r2"], "p_ratio_mae": metric["mae"],
                  "valid": metric["valid"], "total": metric["total"],
                  "true_valid": metric["true_valid"], "pred_nonfinite": metric["pred_nonfinite"]}
        results.append(result)
    return table, pd.DataFrame(results)


def seed_summary(source_summary):
    parts = source_summary.label.str.extract(r"^(warm_ae|masked_ae|spatial_jepa)_s(\d+)$")
    frame = source_summary.assign(arm=parts[0], seed=parts[1].astype(int))
    grouped = frame.groupby(["arm", "source", "horizon"], sort=True)
    result = grouped.agg(mean_r2=("p_ratio_r2", "mean"), sd_r2=("p_ratio_r2", "std"),
                         seed_count=("p_ratio_r2", "count"), valid_min=("valid", "min"),
                         valid_max=("valid", "max"), total_per_seed=("total", "first")).reset_index()
    pairs = frame.pivot(index=["seed", "source", "horizon"], columns="arm", values="p_ratio_r2")
    differences = []
    for control in ("warm_ae", "masked_ae"):
        delta = pairs["spatial_jepa"] - pairs[control]
        differences.extend({"seed": int(seed), "source": source, "horizon": int(horizon),
                            "contrast": f"spatial_jepa_minus_{control}", "delta_r2": float(value)}
                           for (seed, source, horizon), value in delta.items())
    return result, pd.DataFrame(differences)


@torch.no_grad()
def evaluate():
    started = time.time()
    torch.set_num_threads(6)
    V.DEVICE = V.J.DEVICE = torch.device("cpu")
    freeze_gate()
    R = V.H.frozen_modules()
    aes, props, stats, norm = models(R)
    ae_rows, prop_rows, raw_hashes = [], [], {}
    prediction_dir = OUT / "heldout_predictions"
    prediction_dir.mkdir(exist_ok=False)
    for source in P["sources"]:
        raw_hashes[source] = {}
        for ident in range(100, 200):
            sim, identity = load_network(source, ident)
            raw_hashes[source][str(ident)] = identity
            records = {ae_hash: record_for(R, ae, norm, sim) for ae_hash, ae in aes.items()}
            predictions = {"identity": identity, "arms": {}}
            for ae_hash, item in records.items():
                ae = aes[ae_hash]
                record = item["record"]
                decoded = R.L.decode_many(ae, norm, record, item["z"])
                truth = R.M.physical_truth(record)
                physical = R.M.physical_xy(record, decoded)
                rows, _ = R.score_physical_paths([(record, truth, physical)], HORIZONS)
                rows["ae_checkpoint_sha256"] = ae_hash
                ae_rows.extend(rows.to_dict("records"))
                predictions["arms"][f"ae_{ae_hash[:12]}"] = physical
            for label, (ae_hash, model) in props.items():
                record, truth, physical = R.rollout_paths(model, [records[ae_hash]], stats[label], aes[ae_hash], norm)[0]
                rows, _ = R.score_physical_paths([(record, truth, physical)], HORIZONS)
                rows["label"] = label
                prop_rows.extend(rows.to_dict("records"))
                predictions["arms"][label] = physical
            V.J.save(prediction_dir / f"{source}_{ident:05d}.pt", predictions)
            print("EVAL", source, ident, flush=True)
    V.J.dump(OUT / "heldout_raw_hashes.json", raw_hashes)
    ae_table = pd.DataFrame(ae_rows).sort_values(["ae_checkpoint_sha256", "source", "trajectory_id", "horizon"])
    ae_table.to_csv(OUT / "heldout_ae_per_network.csv", index=False)
    # Reconstruction scoring is shared once per exact AE checkpoint, not repeated for paired propagator seeds.
    ae_table["label"] = ae_table.ae_checkpoint_sha256
    _, ae_summary = summarize(ae_table.to_dict("records"))
    ae_summary.to_csv(OUT / "heldout_ae_source_horizon.csv", index=False)
    table, summary = summarize(prop_rows)
    table.to_csv(OUT / "heldout_rollout_per_network.csv", index=False)
    summary.to_csv(OUT / "heldout_rollout_source_horizon.csv", index=False)
    means, deltas = seed_summary(summary)
    means.to_csv(OUT / "heldout_rollout_seed_summary.csv", index=False)
    deltas.to_csv(OUT / "heldout_rollout_paired_deltas.csv", index=False)
    V.J.dump(OUT / "evaluation_completed.json", {"status": "completed", "host": platform.node(),
        "environment": sys.executable, "protocol_sha256": V.J.sha(E.CODE / "protocol.json"),
        "evaluator_sha256": V.J.sha(Path(__file__)), "ledger_sha256": V.J.sha(OUT / "frozen_selection_ledger.json"),
        "raw_hashes_sha256": V.J.sha(OUT / "heldout_raw_hashes.json"),
        "rollout_per_network_sha256": V.J.sha(OUT / "heldout_rollout_per_network.csv"),
        "rollout_summary_sha256": V.J.sha(OUT / "heldout_rollout_source_horizon.csv"),
        "ae_per_network_sha256": V.J.sha(OUT / "heldout_ae_per_network.csv"),
        "ae_summary_sha256": V.J.sha(OUT / "heldout_ae_source_horizon.csv"),
        "elapsed_seconds": time.time() - started})


def wait_and_evaluate():
    while True:
        ready = all(((OUT if arm == "warm_ae" else E.ORIGINAL) / f"{arm}_s{seed}" / "prop_completed.json").exists()
                    for arm in ARMS for seed in SEEDS)
        if ready:
            break
        warm_job = ROOT / "notebooks/results/remote_jobs/paper_spatial_jepa_evidence_v2_warm_worker/completed.json"
        spatial_job = ROOT / "notebooks/results/remote_jobs/paper_spatial_jepa_2d_v3_prop_worker/completed.json"
        for path in (warm_job, spatial_job):
            if path.exists() and json.loads(path.read_text())["exit_code"] != 0:
                raise RuntimeError(f"Upstream fit worker failed: {path}")
        time.sleep(300)
    evaluate()


if __name__ == "__main__":
    wait_and_evaluate()
