"""Prepare and fit the frozen matched 60/source three-frame direct GNN."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
from lss.dynamics.paper_matched_gnn import fit_statistics, edge_features, one_step_acceleration_loss, rollout_many

ROOT = Path(os.environ.get("LSS_PROJECT_ROOT", Path(__file__).resolve().parents[3]))
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_matched_gnn60_v1"
P = json.loads((CODE / "protocol.json").read_text())
sys.path.insert(0, str(CODE / "dependencies" / "frozen"))
SOURCES = tuple(P["sources"])
STARTS = tuple(range(2, 499))
VAL_STARTS = tuple(np.rint(np.linspace(2, 498, 32)).astype(int).tolist())
assert len(STARTS) == 497 and len(VAL_STARTS) == len(set(VAL_STARTS)) == 32
assert P["training_horizon"] == 1 and P["training_starts_inclusive"] == [2, 498]


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = imported("paper_matched_frozen_common", CODE / "dependencies" / "frozen" / "common.py")
S = imported("paper_matched_frozen_scoring", CODE / "dependencies" / "frozen" / "scoring.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_code():
    manifest = json.loads((CODE / "manifest.json").read_text())
    for relative, digest in manifest["snapshot_files"].items():
        assert sha(CODE / relative) == digest, relative
    for relative, digest in manifest["frozen_external_files"].items():
        assert sha(ROOT / relative) == digest, relative
    assert sha(CODE / "protocol.json") == manifest["snapshot_files"]["protocol.json"]
    data_path = ROOT / P["data_manifest"]
    assert sha(data_path) == P["data_manifest_sha256"]
    manifest_data = json.loads(data_path.read_text())
    assert manifest_data["status"] == "complete"
    for source in SOURCES:
        entry = manifest_data["datasets"][source]
        assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        assert len(entry["records"]) >= 100
        for i in range(100):
            assert entry["records"][i]["source_index"] == i
            assert float(entry["records"][i]["temperature_K"]) in P["training_temperature_K"]
    return manifest_data


def validation_truth_parity(val):
    baseline = pd.read_csv(ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/validation_ae_per_network.csv")
    baseline = baseline[baseline.horizon.eq(200)].set_index(["source", "trajectory_id"])
    assert len(baseline) == 80
    paths = [(record, M.physical_truth(record), M.physical_truth(record)) for record in val]
    rows, _ = S.score_physical_paths(paths, (200,))
    maximum = 0.0
    for row in rows.itertuples():
        frozen = baseline.loc[(row.source, row.trajectory_id)]
        assert bool(row.true_valid) == bool(frozen.true_valid)
        difference = abs(float(row.true_p_ratio) - float(frozen.true_p_ratio))
        maximum = max(maximum, difference)
        assert difference <= 1e-10, (row.source, row.trajectory_id, difference)
    return maximum


def source_records(manifest_data: dict, source: str):
    ids_train = list(range(60))
    ids_val = list(range(60, 100))
    entry = manifest_data["datasets"][source]
    part = {"name": source, "label": source, "path": entry["cache_path"],
            "train_count": 60, "val_count": 40,
            "split_indices": {"train": ids_train, "val": ids_val, "test": []}}
    spec = {"name": source, "label": source, "path": entry["cache_path"],
            "dataset_name": source, "source_name": source,
            "coordinate_normalization": "position_normalization", "dataset_mixture": [part]}
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization",
              "edge_mode": "compact_stored"}
    train, val, test, _ = resolve_train_val_test(spec, params, split_seed=123)
    assert not test and len(train) == 60 and len(val) == 40
    train_records = sorted((M.prepare_record(sim) for sim in train), key=lambda r: r["trajectory_id"])
    val_records = sorted((M.prepare_record(sim) for sim in val), key=lambda r: r["trajectory_id"])
    assert [r["trajectory_id"] for r in train_records] == ids_train
    assert [r["trajectory_id"] for r in val_records] == ids_val
    return train_records, val_records


def check_geometry(record: dict) -> float:
    frame0 = record["positions"][0]
    a, b = record["edge_index"]
    physical = record["ref_physical"]
    physical_box = record["box0"].double() * record["half"]
    physical_vec = (physical[b] - physical[a]).double()
    physical_vec -= torch.round(physical_vec / physical_box) * physical_box
    normalized_vec = edge_features(record, frame0)[:, :2].double() * record["half"]
    difference = float((physical_vec - normalized_vec).abs().max())
    assert difference < 5e-5, difference
    return difference


def prepare():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    manifest_data = verify_code()
    cache = OUT / "cache"
    assert not cache.exists(), "prepared cache already exists; never overwrite a frozen cache"
    cache.mkdir(parents=True)
    train, val = [], []
    geometry_max = 0.0
    for source in SOURCES:
        a, b = source_records(manifest_data, source)
        for record in a + b:
            geometry_max = max(geometry_max, check_geometry(record))
        train.extend(a)
        val.extend(b)
    assert len(train) == 120 and len(val) == 80
    truth_parity_max = validation_truth_parity(val)
    stats = fit_statistics(train)
    assert stats["node_mean"].shape == (8,) and stats["edge_mean"].shape == (10,)
    assert stats["acc_mean"].shape == stats["acc_std"].shape == (2,)
    assert bool((stats["acc_std"] > 0).all())
    sample = edge_features(train[0], train[0]["positions"][2])
    signed = (sample[:, :4] - stats["edge_mean"][:4]) / stats["edge_std"][:4]
    reverse = (-sample[:, :4] - stats["edge_mean"][:4]) / stats["edge_std"][:4]
    assert torch.allclose(signed, -reverse, atol=1e-6)
    for name, item in (("training", train), ("validation", val), ("statistics", stats)):
        torch.save(item, cache / f"{name}.pt")
    receipt = {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
               "protocol_sha256": sha(CODE / "protocol.json"),
               "code_manifest_sha256": sha(CODE / "manifest.json"),
               "data_manifest_sha256": P["data_manifest_sha256"],
               "data_cache_sha256": {s: manifest_data["datasets"][s]["cache_sha256"] for s in SOURCES},
               "files_sha256": {name: sha(cache / f"{name}.pt") for name in
                                ("training", "validation", "statistics")},
               "train_ids": [0, 59], "validation_ids": [60, 99],
               "train_networks": 120, "validation_networks": 80,
               "geometry_max_abs_difference": geometry_max,
               "validation_truth_p_ratio_max_abs_difference": truth_parity_max,
               "normalizer_counts": {key: stats[key] for key in
                                     ("node_count", "edge_count", "acc_count")},
               "wall_seconds": time.monotonic() - started,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(cache / "receipt.json", receipt)
    print("PREPARATION_COMPLETE", receipt["wall_seconds"], receipt["peak_rss_kib"], flush=True)


def load_prepared():
    verify_code()
    cache = OUT / "cache"
    receipt = json.loads((cache / "receipt.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["protocol_sha256"] == sha(CODE / "protocol.json")
    assert receipt["code_manifest_sha256"] == sha(CODE / "manifest.json")
    for name, digest in receipt["files_sha256"].items():
        assert sha(cache / f"{name}.pt") == digest
    train = torch.load(cache / "training.pt", map_location="cpu", weights_only=False)
    val = torch.load(cache / "validation.pt", map_location="cpu", weights_only=False)
    stats = torch.load(cache / "statistics.pt", map_location="cpu", weights_only=False)
    assert len(train) == 120 and len(val) == 80
    for source in SOURCES:
        assert [r["trajectory_id"] for r in train if r["source"] == source] == list(range(60))
        assert [r["trajectory_id"] for r in val if r["source"] == source] == list(range(60, 100))
    return train, val, stats, receipt


@torch.no_grad()
def state_diagnostic(model, val, stats):
    model.eval()
    by_source = {}
    for source in SOURCES:
        indices = [i for i, r in enumerate(val) if r["source"] == source]
        examples = [(i, t) for i in indices for t in VAL_STARTS]
        one_step_total = 0.0
        micro_size = P["training"]["microbatch_graph_windows"]
        for start in range(0, len(examples), micro_size):
            part = examples[start:start+micro_size]
            loss = one_step_acceleration_loss(model, val, part, stats)
            one_step_total += float(loss) * len(part)
        by_source[source] = {"one_step": one_step_total / len(examples)}
    return {"one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "by_source": by_source}


@torch.no_grad()
def response_check(epoch, steps, model, val, stats, folder):
    model.eval()
    paths = []
    for start in range(0, len(val), 8):
        group = val[start:start+8]
        predictions = rollout_many(model, group, stats)
        for record, prediction in zip(group, predictions):
            truth = M.physical_truth(record)
            physical = M.physical_xy(record, prediction)
            physical[:3] = truth[:3]
            paths.append((record, truth, physical))
    rows, summaries = S.score_physical_paths(paths, (100, 150, 200))
    target = folder / "validation" / f"epoch_{epoch:03d}"
    # A walltime interruption after writing metrics but before the resume
    # checkpoint may replay this exact deterministic validation check.
    target.mkdir(parents=True, exist_ok=True)
    identity = {"epoch": epoch, "optimizer_steps": steps, "model_state_sha256": state_hash(model)}
    identity_path = target / "identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, "validation replay model mismatch"
    else:
        dump(identity_path, identity)
    rows.to_csv(target / "per_network.csv", index=False)
    summaries.to_csv(target / "source_horizon_summary.csv", index=False)
    h200 = summaries[summaries.horizon.eq(200)].set_index("source")
    assert set(h200.index) == set(SOURCES)
    eligible = all(int(h200.loc[s, "total"]) == 40 and
                   int(h200.loc[s, "true_valid"]) == 40 and
                   int(h200.loc[s, "valid"]) == 40 and
                   np.isfinite(h200.loc[s, "p_ratio_r2"]) for s in SOURCES)
    score = float(h200.p_ratio_r2.mean()) if eligible else None
    return {"epoch": epoch, "optimizer_steps": steps, "eligible": eligible, "score": score,
            "h200_valid": {s: int(h200.loc[s, "valid"]) for s in SOURCES},
            "h200_total": {s: int(h200.loc[s, "total"]) for s in SOURCES},
            "h200_true_valid": {s: int(h200.loc[s, "true_valid"]) for s in SOURCES},
            "per_network_sha256": sha(target / "per_network.csv"),
            "summary_sha256": sha(target / "source_horizon_summary.csv")}


def save_atomic(path, bundle):
    temp = path.with_suffix(".tmp")
    torch.save(bundle, temp)
    os.replace(temp, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def fit(seed: int):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    train, val, stats, receipt = load_prepared()
    seed_everything(seed)
    model = NormalizedAccelerationGNN(node_dim=8, edge_dim=10, hidden_dim=64, steps=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"gnn_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "validation").mkdir(exist_ok=True)
    assert not (folder / "selected_frozen.json").exists()
    rows = [(i, t) for i in range(120) for t in STARTS]
    assert len(rows) == 59640
    best_score = best_epoch = last_improvement_epoch = first_eligible_epoch = None
    steps = 0
    epoch = 0
    cursor = 0
    epoch_loss_sum = 0.0
    finished = False
    training_history, response_history = [], []
    resume = folder / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["protocol_sha256"] == sha(CODE / "protocol.json")
        assert saved["code_manifest_sha256"] == sha(CODE / "manifest.json")
        assert saved["cache_receipt_sha256"] == sha(OUT / "cache/receipt.json")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        restore_rng(saved["rng"])
        epoch, cursor, rows = saved["epoch"], saved["cursor"], saved["rows"]
        steps = saved["steps"]
        best_score, best_epoch = saved["best_score"], saved["best_epoch"]
        last_improvement_epoch = saved["last_improvement_epoch"]
        first_eligible_epoch = saved["first_eligible_epoch"]
        training_history, response_history = saved["training_history"], saved["response_history"]
        epoch_loss_sum = saved["epoch_loss_sum"]
        finished = saved["finished"]
        assert 0 <= cursor <= len(rows)
    else:
        recipe = {"seed": seed, "job_id": os.environ.get("PBS_JOBID"),
            "protocol_sha256": sha(CODE / "protocol.json"),
            "code_manifest_sha256": sha(CODE / "manifest.json"),
            "cache_receipt_sha256": sha(OUT / "cache/receipt.json"),
            "architecture": P["architecture"], "training": P["training"],
            "selection": P["selection"], "response_in_validation_selection_only": True,
            "transfer_not_used_for_selection": True}
        if (folder / "recipe.json").exists():
            previous = json.loads((folder / "recipe.json").read_text())
            for key in ("seed", "protocol_sha256", "code_manifest_sha256", "cache_receipt_sha256"):
                assert previous[key] == recipe[key], key
        else:
            dump(folder / "recipe.json", recipe)

    def checkpoint(next_epoch, next_cursor, ordered_rows):
        save_atomic(resume, {"model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "rng": rng_state(),
            "epoch": next_epoch, "cursor": next_cursor, "rows": ordered_rows,
            "steps": steps, "best_score": best_score, "best_epoch": best_epoch,
            "last_improvement_epoch": last_improvement_epoch,
            "first_eligible_epoch": first_eligible_epoch,
            "training_history": training_history, "response_history": response_history,
            "epoch_loss_sum": epoch_loss_sum,
            "finished": finished,
            "protocol_sha256": sha(CODE / "protocol.json"),
            "code_manifest_sha256": sha(CODE / "manifest.json"),
            "cache_receipt_sha256": sha(OUT / "cache/receipt.json")})

    def check(completed_epoch):
        nonlocal best_score, best_epoch, last_improvement_epoch, first_eligible_epoch
        diagnostic = state_diagnostic(model, val, stats)
        response = response_check(completed_epoch, steps, model, val, stats, folder)
        response.update({"one_step_loss": diagnostic["one_step"],
                         "one_step_by_source": {s: diagnostic["by_source"][s]["one_step"] for s in SOURCES},
                         "lr_before_scheduler": optimizer.param_groups[0]["lr"]})
        if response["eligible"]:
            if first_eligible_epoch is None:
                first_eligible_epoch = completed_epoch
            if best_score is None or response["score"] > best_score + 1e-4:
                best_score = response["score"]
                best_epoch = last_improvement_epoch = completed_epoch
                save_atomic(folder / "best_response.pt", {"model_state_dict": copy.deepcopy(model.state_dict()),
                    "stats": stats, "epoch": completed_epoch, "optimizer_steps": steps,
                    "criterion": "validation_h200_source_mean_p_ratio_r2_full_40_each", "value": best_score})
        if first_eligible_epoch is not None:
            scheduler.step(response["score"] if response["eligible"] else -1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        response_history.append(response)
        dump(folder / "validation_history.json", response_history)
        return diagnostic

    if epoch == 0 and cursor == 0 and not response_history:
        diagnostic = check(0)
        training_history.append({"epoch": 0, "optimizer_steps": 0, "train_one_step_loss": None,
                                 "val_one_step_loss": diagnostic["one_step"],
                                 "lr": optimizer.param_groups[0]["lr"]})
        epoch = 1
        checkpoint(epoch, 0, rows)

    while epoch <= P["training"]["maximum_epochs"] and not finished:
        if cursor == 0:
            random.shuffle(rows)
            epoch_loss_sum = 0.0
        model.train()
        effective_size = P["training"]["effective_batch_graph_windows"]
        micro_size = P["training"]["microbatch_graph_windows"]
        for start in range(cursor, len(rows), effective_size):
            part = rows[start:start+effective_size]
            batch_started = time.monotonic() if steps == 0 else None
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for microstart in range(0, len(part), micro_size):
                micro = part[microstart:microstart+micro_size]
                loss = one_step_acceleration_loss(model, train, micro, stats)
                assert bool(torch.isfinite(loss)), (epoch, start, microstart)
                (loss * (len(micro) / len(part))).backward()
                batch_loss += float(loss.detach()) * len(micro)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            assert bool(torch.isfinite(grad_norm))
            optimizer.step()
            steps += 1
            epoch_loss_sum += batch_loss
            cursor = start + len(part)
            if steps == 1:
                dump(folder / "first_batch_resource.json", {"status": "passed",
                    "microbatch_graph_windows": micro_size, "effective_batch_graph_windows": len(part),
                    "horizon": 1, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "batch_wall_seconds": time.monotonic() - batch_started,
                    "gradient_norm_before_clip": float(grad_norm)})
            if steps % 16 == 0 or cursor == len(rows):
                checkpoint(epoch, cursor, rows)
        cursor = 0
        diagnostic = check(epoch) if epoch % 2 == 0 else None
        training_history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_one_step_loss": epoch_loss_sum / len(rows),
            "val_one_step_loss": diagnostic["one_step"] if diagnostic else None,
            "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(training_history).to_csv(folder / "training_history.csv", index=False)
        print("GNN", seed, epoch, steps, best_score, flush=True)
        stop = (first_eligible_epoch is not None and epoch % 2 == 0 and
                epoch - last_improvement_epoch >= 20)
        finished = stop or epoch == P["training"]["maximum_epochs"]
        checkpoint(epoch + 1, 0, rows)
        if finished:
            break
        epoch += 1
    last_epoch = training_history[-1]["epoch"]
    status = "completed" if best_score is not None else "selection_failure"
    fit_receipt = {"status": status, "seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_score": best_score,
        "first_eligible_epoch": first_eligible_epoch, "last_epoch": last_epoch,
        "optimizer_steps": steps, "response_checks": len(response_history),
        "early_stopped": last_epoch < 200, "budget_limited": last_epoch == 200,
        "best_response_sha256": sha(folder / "best_response.pt") if best_score is not None else None,
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "training_history_sha256": sha(folder / "training_history.csv"),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "segment_wall_seconds": time.monotonic() - started}
    dump(folder / "fit_completed.json", fit_receipt)
    if best_score is None:
        raise RuntimeError("no validation checkpoint had 40/40 valid p estimates per source")
    dump(folder / "selected_frozen.json", {"status": "frozen_before_transfer", "seed": seed,
        "selected_epoch": best_epoch, "selection_validation_h200_mean_r2": best_score,
        "selected_checkpoint_sha256": sha(folder / "best_response.pt"),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "fit_completed_sha256": sha(folder / "fit_completed.json"),
        "transfer_used_for_selection": False})
    print("FIT_COMPLETE", seed, last_epoch, best_epoch, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "fit"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode == "prepare":
        assert args.seed is None
        prepare()
    else:
        assert args.seed in P["seeds"]
        fit(args.seed)


if __name__ == "__main__":
    main()
