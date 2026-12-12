"""Train-cache-only sampled long-rollout loss concentration audit."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_training_loss_audit_v1"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
MULTI = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
P = json.loads((CODE / "protocol.json").read_text())
sys.path.insert(0, str(MULTI))
import fit as multistep  # Frozen helper, imported without calling load_prepared().


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def check_inputs():
    if sha(OLD / "code_v1/manifest.json") != P["old_code_manifest_sha256"] or \
            sha(MULTI / "manifest.json") != P["multistep_code_manifest_sha256"] or \
            sha(OLD / "cache/receipt.json") != P["prepared_cache_receipt_sha256"] or \
            sha(OLD / "cache/training.pt") != P["training_cache_sha256"] or \
            sha(OLD / "cache/statistics.pt") != P["statistics_cache_sha256"]:
        raise ValueError("Frozen training source/cache hash mismatch")
    manifest = json.loads((CODE / "manifest.json").read_text())
    if any(sha(CODE / name) != digest for name, digest in manifest.items()):
        raise ValueError("Frozen audit code changed")
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    if receipt["status"] != "completed" or receipt["train_networks"] != 120 or \
            receipt["files_sha256"]["training"] != P["training_cache_sha256"] or \
            receipt["files_sha256"]["statistics"] != P["statistics_cache_sha256"]:
        raise ValueError("Training cache receipt mismatch")
    for metadata in P["warm_checkpoints"].values():
        path = ROOT / metadata["path"]
        selected = json.loads((path.parent / "selected_frozen.json").read_text())
        if sha(path) != metadata["sha256"] or \
                selected["selected_checkpoint_sha256"] != metadata["sha256"] or \
                selected["selected_epoch"] != metadata["selected_epoch"]:
            raise ValueError("Frozen warm checkpoint mismatch")
    train = torch.load(OLD / "cache/training.pt", map_location="cpu", weights_only=False)
    stats = torch.load(OLD / "cache/statistics.pt", map_location="cpu", weights_only=False)
    if len(train) != 120 or stats["fit_networks"] != 120 or \
            [(x["source"], x["trajectory_id"]) for x in train] != \
            [(source, network_id) for source in P["sources"] for network_id in range(60)] or \
            any(x["z"].shape != (500, 2) or x["context"].shape != (16,) or
                x["h0"].ndim != 2 or x["h0"].shape[1] != 16 for x in train):
        raise ValueError("Training-only cache schema/split mismatch")
    if tuple(P["starts"]) != (2,25,50,75,100,150,200,250,300,307) or \
            P["horizon"] != 192 or P["batch_graphs"] != 16 or \
            any(start < 2 or start + 192 > 499 for start in P["starts"]):
        raise ValueError("Frozen diagnostic sample changed")
    return train, stats


def summarize(rows: list[dict]) -> tuple[list[dict], dict]:
    by_network = {}
    for row in rows:
        key = (row["seed"], row["source"], row["trajectory_id"])
        by_network.setdefault(key, []).append(row["raw192_mse"])
    network_rows = []
    for (seed, source, network_id), values in sorted(by_network.items()):
        if len(values) != 10:
            raise ValueError("Incomplete fixed-start sample")
        network_rows.append({"seed": seed, "source": source, "trajectory_id": network_id,
                             "sampled_window_count": len(values), "sampled_mse_sum": float(sum(values)),
                             "sampled_mse_mean": float(np.mean(values)), "sampled_mse_median": float(np.median(values))})
    by_seed_source = {}
    leaders = {}
    for seed in P["seeds"]:
        leaders[seed] = {}
        by_seed_source[str(seed)] = {}
        for source in P["sources"]:
            group = [x for x in network_rows if x["seed"] == seed and x["source"] == source]
            if len(group) != 60:
                raise ValueError("Missing source networks")
            ranked = sorted(group, key=lambda x: (-x["sampled_mse_sum"], x["trajectory_id"]))
            total = sum(x["sampled_mse_sum"] for x in ranked)
            if not np.isfinite(total) or total <= 0:
                raise ValueError("Nonfinite sampled loss")
            leaders[seed][source] = [x["trajectory_id"] for x in ranked[:10]]
            by_seed_source[str(seed)][source] = {
                "networks": 60, "sampled_windows": 600,
                "mean_raw192_mse": total / 600,
                "median_network_mean_raw192_mse": float(np.median([x["sampled_mse_mean"] for x in group])),
                "median_network_within_start_median_raw192_mse": float(np.median([x["sampled_mse_median"] for x in group])),
                "top1_sse_fraction": sum(x["sampled_mse_sum"] for x in ranked[:1]) / total,
                "top5_sse_fraction": sum(x["sampled_mse_sum"] for x in ranked[:5]) / total,
                "top10_sse_fraction": sum(x["sampled_mse_sum"] for x in ranked[:10]) / total,
                "top10_network_ids": leaders[seed][source],
            }
    cross_seed = {source: {"top1_same_id": leaders[123][source][0] == leaders[456][source][0],
                           "top5_id_overlap": sorted(set(leaders[123][source][:5]) & set(leaders[456][source][:5])),
                           "top10_id_overlap": sorted(set(leaders[123][source]) & set(leaders[456][source]))}
                  for source in P["sources"]}
    return network_rows, {"by_seed_source": by_seed_source, "cross_seed": cross_seed}


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    train, stats = check_inputs()
    rows = []
    for seed in P["seeds"]:
        metadata = P["warm_checkpoints"][str(seed)]
        warm = torch.load(ROOT / metadata["path"], map_location="cpu", weights_only=False)
        if any(not torch.equal(stats[key], warm["stats"][key]) for key in
               ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std")):
            raise ValueError("Seed checkpoint and frozen training statistics differ")
        model = multistep.RollingHistoryGraphPropagator(attention=True)
        model.load_state_dict(warm["model_state_dict"], strict=True)
        model.eval().requires_grad_(False)
        examples = [(i, t) for i in range(len(train)) for t in P["starts"]]
        if len(examples) != 1200:
            raise ValueError("Unexpected sampled-window count")
        for start in range(0, len(examples), P["batch_graphs"]):
            piece = examples[start:start + P["batch_graphs"]]
            batch = multistep.make_batch(train, piece, 192, train=True)
            prediction = multistep.unroll(model, batch, stats, 192, truncated=False)
            loss = ((prediction - batch[1]) / stats["dz_std"]).square().mean(dim=(1, 2))
            if loss.shape != (len(piece),) or not bool(torch.isfinite(loss).all()):
                raise ValueError("Nonfinite/incorrect sampled loss")
            for (index, frame), value in zip(piece, loss.tolist()):
                record = train[index]
                rows.append({"seed": seed, "source": record["source"],
                             "trajectory_id": record["trajectory_id"], "start": frame,
                             "raw192_mse": float(value)})
    network_rows, concentration = summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    window_path = OUT / "per_window.csv"
    network_path = OUT / "per_network.csv"
    summary_path = OUT / "summary.json"
    write_rows(window_path, rows, ["seed", "source", "trajectory_id", "start", "raw192_mse"])
    write_rows(network_path, network_rows, ["seed", "source", "trajectory_id", "sampled_window_count",
                                    "sampled_mse_sum", "sampled_mse_mean", "sampled_mse_median"])
    dump(summary_path, concentration)
    dump(OUT / "completed.json", {
        "status": "completed", "job_id": os.environ["PBS_JOBID"],
        "protocol_sha256": sha(CODE / "protocol.json"), "code_manifest_sha256": sha(CODE / "manifest.json"),
        "old_code_manifest_sha256": P["old_code_manifest_sha256"],
        "multistep_code_manifest_sha256": P["multistep_code_manifest_sha256"],
        "prepared_cache_receipt_sha256": P["prepared_cache_receipt_sha256"],
        "training_cache_sha256": P["training_cache_sha256"], "statistics_cache_sha256": P["statistics_cache_sha256"],
        "warm_checkpoint_sha256": {seed: value["sha256"] for seed, value in P["warm_checkpoints"].items()},
        "rows_per_seed": 1200, "network_rows_per_seed": 120,
        "per_window_sha256": sha(window_path), "per_network_sha256": sha(network_path),
        "summary_sha256": sha(summary_path),
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "training_only": True, "validation_or_test_loaded": False,
        "no_grad_or_optimizer_step": True,
        "caveat": "Fixed ten-start sample, not full 36720 training windows per seed or a gradient-contribution measure."})


if __name__ == "__main__":
    main()
