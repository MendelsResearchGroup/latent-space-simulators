"""Matched-horizon full-BPTT fit of the frozen-AE history-attention propagator."""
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

ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_latent_horizon_sweep_v1"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
MATCHED = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
BASE = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
P = json.loads((CODE / "protocol.json").read_text())
H1 = ROOT / P["frozen_h1_snapshot"]["code_root"]
sys.path[:0] = [str(H1 / "dependencies/src"), str(H1 / "dependencies/frozen"),
                str(MATCHED), str(OLD), str(BASE)]
SOURCES = tuple(P["sources"])
HORIZON = int(sys.argv[1])
if HORIZON not in P["horizons"]:
    raise ValueError(f"Undeclared horizon {HORIZON}")
LAST_START = 499 - HORIZON
STARTS = tuple(range(2, LAST_START + 1))
VAL_STARTS = tuple(int(t) for t in np.rint(np.linspace(2, LAST_START, 32)))
assert len(STARTS) == 498 - HORIZON and len(set(VAL_STARTS)) == 32
assert STARTS[-1] + HORIZON == 499


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen helper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_code_snapshot():
    manifest = json.loads((CODE / "manifest.json").read_text())
    for name, digest in manifest["snapshot_files"].items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Horizon-sweep code snapshot changed: {name}")


def frozen_modules():
    h1_manifest = ROOT / P["frozen_h1_snapshot"]["manifest"]
    if sha(h1_manifest) != P["frozen_h1_snapshot"]["manifest_sha256"]:
        raise ValueError("Frozen H1 dependency manifest changed")
    h1_files = json.loads(h1_manifest.read_text())["snapshot_files"]
    for relative, digest in h1_files.items():
        if sha(H1 / relative) != digest:
            raise ValueError(f"Frozen H1 dependency changed: {relative}")
    manifest = json.loads((OLD / "manifest.json").read_text())
    for name in ("run.py", "history_graph_propagator.py", "scoring.py", "protocol.json"):
        if sha(OLD / name) != manifest[name]:
            raise ValueError(f"Frozen rich helper changed: {name}")
    old_protocol = json.loads((OLD / "protocol.json").read_text())
    for key in ("matched_common", "matched_latent"):
        if sha(ROOT / old_protocol["frozen_helpers"][key]) != old_protocol["frozen_helpers"][key + "_sha256"]:
            raise ValueError(f"Frozen matched helper changed: {key}")
    return imported("paper_matched_h1_frozen_rich", OLD / "run.py")


def load_prepared(R):
    predictor = P["latent_predictor"]
    receipt_path = ROOT / predictor["cache_receipt"]
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "completed" or receipt["frozen_ae_sha256"] != predictor["frozen_ae_sha256"]:
        raise ValueError("Frozen latent cache receipt is not eligible")
    if sha(ROOT / predictor["frozen_ae"]) != predictor["frozen_ae_sha256"]:
        raise ValueError("Frozen AE checkpoint changed")
    train, val, stats, checked = R.load_prepared()
    if checked != receipt:
        raise ValueError("Frozen cache receipt changed during load")
    if tuple(R.SOURCES) != SOURCES:
        raise ValueError("Frozen rich source order changed")
    ae, norm = R.D.load_ae(ROOT / predictor["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    return train, val, stats, ae, norm, sha(receipt_path)


def examples_batch(R, records: list[dict], examples: list[tuple[int, int]], train: bool):
    indices = [i for i, _ in examples]
    window = torch.stack([records[i]["z"][t-2:t+1] for i, t in examples])
    truth = torch.stack([records[i]["z"][t+1:t+HORIZON+1] for i, t in examples])
    context = torch.stack([records[i]["context"] for i in indices])
    tokens, mask = R.tokens_for(records, indices, train=train)
    if window.shape != (len(examples), 3, 2) or truth.shape != (len(examples), HORIZON, 2):
        raise ValueError("Matched-horizon cached latent window shape changed")
    return window, truth, context, tokens, mask


def losses(R, model, batch, stats):
    window, truth, context, tokens, mask = batch
    standardized_context, encoded = R.context_features(model, context, tokens, mask, stats)
    errors = []
    for k in range(HORIZON):
        following = R.step(model, window, standardized_context, stats, encoded, mask)
        errors.append(((following - truth[:, k]) / stats["dz_std"]).square().mean())
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def state_diagnostic(R, model, val, stats):
    model.eval()
    by_source = {}
    for source in SOURCES:
        indices = [i for i, item in enumerate(val) if item["source"] == source]
        examples = [(i, t) for i in indices for t in VAL_STARTS]
        one_sum = horizon_sum = 0.0
        for start in range(0, len(examples), 64):
            part = examples[start:start+64]
            one, horizon_loss = losses(R, model, examples_batch(R, val, part, False), stats)
            one_sum += float(one) * len(part)
            horizon_sum += float(horizon_loss) * len(part)
        by_source[source] = {"one_step": one_sum / len(examples),
                             "horizon": horizon_sum / len(examples)}
    return {"one_step": float(np.mean([v["one_step"] for v in by_source.values()])),
            "horizon": float(np.mean([v["horizon"] for v in by_source.values()])),
            "by_source": by_source}


@torch.no_grad()
def response_check(R, epoch, steps, model, val, stats, ae, norm, folder):
    model.eval()
    paths = R.rollout_paths(model, val, stats, ae, norm)
    rows, summary = R.score_physical_paths(paths, (100, 150, 200))
    target = folder / "validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=True)
    identity = {"epoch": epoch, "optimizer_steps": steps,
                "model_state_sha256": state_hash(model)}
    identity_path = target / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Validation replay model changed")
    dump(identity_path, identity)
    rows.to_csv(target / "per_network.csv", index=False)
    summary.to_csv(target / "source_horizon_summary.csv", index=False)
    h200 = summary[summary.horizon.eq(200)].set_index("source")
    eligible = set(h200.index) == set(SOURCES) and all(
        int(h200.loc[source, "total"]) == 40 and int(h200.loc[source, "true_valid"]) == 40
        and int(h200.loc[source, "valid"]) == 40 and np.isfinite(h200.loc[source, "p_ratio_r2"])
        for source in SOURCES)
    score = float(h200.p_ratio_r2.mean()) if eligible else None
    return {"epoch": epoch, "optimizer_steps": steps, "eligible": eligible, "score": score,
            "h200_valid": {source: int(h200.loc[source, "valid"]) for source in SOURCES},
            "h200_total": {source: int(h200.loc[source, "total"]) for source in SOURCES},
            "h200_true_valid": {source: int(h200.loc[source, "true_valid"]) for source in SOURCES},
            "per_network_sha256": sha(target / "per_network.csv"),
            "summary_sha256": sha(target / "source_horizon_summary.csv")}


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_atomic(path: Path, bundle):
    temporary = path.with_suffix(".tmp")
    torch.save(bundle, temporary)
    os.replace(temporary, path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def fit(seed: int):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    verify_code_snapshot()
    R = frozen_modules()
    train, val, stats, ae, norm, cache_receipt_sha = load_prepared(R)
    R.seed_everything(seed)
    model = R.RollingHistoryGraphPropagator(attention=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"h{HORIZON}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "validation").mkdir(exist_ok=True)
    if (folder / "selected_frozen.json").exists():
        raise FileExistsError("Selected latent checkpoint is already frozen")
    rows = [(i, t) for i in range(120) for t in STARTS]
    if len(rows) != 120 * (498 - HORIZON):
        raise ValueError("Matched-horizon latent window count changed")
    best_score = best_epoch = last_improvement_epoch = first_eligible_epoch = None
    steps = epoch = cursor = 0
    epoch_loss_sum = 0.0
    finished = False
    training_history, response_history = [], []
    resume = folder / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        for key, value in (("protocol_sha256", sha(CODE / "protocol.json")),
                           ("code_manifest_sha256", sha(CODE / "manifest.json")),
                           ("cache_receipt_sha256", cache_receipt_sha)):
            if saved[key] != value:
                raise ValueError(f"Latent resume input changed: {key}")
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
        epoch_loss_sum, finished = saved["epoch_loss_sum"], saved["finished"]
    else:
        recipe = {"seed": seed, "job_id": os.environ.get("PBS_JOBID"),
            "protocol_sha256": sha(CODE / "protocol.json"),
            "code_manifest_sha256": sha(CODE / "manifest.json"),
            "cache_receipt_sha256": cache_receipt_sha,
            "frozen_ae_sha256": P["latent_predictor"]["frozen_ae_sha256"],
            "architecture": P["latent_predictor"]["architecture"],
            "training": P["training"], "selection": P["selection"],
            "training_horizon": HORIZON, "training_starts_inclusive": [2, LAST_START],
            "training_windows_per_epoch": len(rows),
            "validation_starts": list(VAL_STARTS),
            "parameter_count": sum(x.numel() for x in model.parameters()),
            "response_in_validation_selection_only": True, "transfer_not_used_for_selection": True}
        recipe_path = folder / "recipe.json"
        if recipe_path.exists():
            previous = json.loads(recipe_path.read_text())
            for key in recipe:
                if key != "job_id" and previous[key] != recipe[key]:
                    raise ValueError(f"Interrupted latent recipe changed: {key}")
        else:
            dump(recipe_path, recipe)

    def checkpoint(next_epoch, next_cursor, ordered_rows):
        save_atomic(resume, {"model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "rng": rng_state(), "epoch": next_epoch, "cursor": next_cursor, "rows": ordered_rows,
            "steps": steps, "best_score": best_score, "best_epoch": best_epoch,
            "last_improvement_epoch": last_improvement_epoch,
            "first_eligible_epoch": first_eligible_epoch,
            "training_history": training_history, "response_history": response_history,
            "epoch_loss_sum": epoch_loss_sum, "finished": finished,
            "protocol_sha256": sha(CODE / "protocol.json"),
            "code_manifest_sha256": sha(CODE / "manifest.json"),
            "cache_receipt_sha256": cache_receipt_sha})

    def check(completed_epoch):
        nonlocal best_score, best_epoch, last_improvement_epoch, first_eligible_epoch
        diagnostic = state_diagnostic(R, model, val, stats)
        response = response_check(R, completed_epoch, steps, model, val, stats, ae, norm, folder)
        response.update({"one_step_loss": diagnostic["one_step"], "horizon_loss": diagnostic["horizon"],
                         "state_loss_by_source": diagnostic["by_source"],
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
        training_history.append({"epoch": 0, "optimizer_steps": 0, "train_horizon_loss": None,
                                 "val_one_step_loss": diagnostic["one_step"],
                                 "val_horizon_loss": diagnostic["horizon"], "lr": optimizer.param_groups[0]["lr"]})
        epoch = 1
        checkpoint(epoch, 0, rows)
    while epoch <= P["training"]["maximum_epochs"] and not finished:
        if cursor == 0:
            random.shuffle(rows)
            epoch_loss_sum = 0.0
        model.train()
        effective = P["training"]["effective_batch_graph_windows"]
        micro = P["training"]["microbatch_graph_windows"]
        for start in range(cursor, len(rows), effective):
            part = rows[start:start+effective]
            first_tick = time.monotonic() if steps == 0 else None
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for inner in range(0, len(part), micro):
                sub = part[inner:inner+micro]
                _, loss = losses(R, model, examples_batch(R, train, sub, True), stats)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite latent horizon-sweep training loss")
                (loss * (len(sub) / len(part))).backward()
                batch_loss += float(loss.detach()) * len(sub)
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            epoch_loss_sum += batch_loss
            cursor = start + len(part)
            if steps == 1:
                dump(folder / "first_batch_resource.json", {"status": "passed", "horizon": HORIZON,
                    "microbatch_graph_windows": micro, "effective_batch_graph_windows": len(part),
                    "gradient_norm_before_clip": float(gradient_norm),
                    "batch_wall_seconds": time.monotonic()-first_tick,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            if steps % 16 == 0 or cursor == len(rows):
                checkpoint(epoch, cursor, rows)
        cursor = 0
        diagnostic = check(epoch) if epoch % 2 == 0 else None
        training_history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_horizon_loss": epoch_loss_sum / len(rows),
            "val_one_step_loss": diagnostic["one_step"] if diagnostic else None,
            "val_horizon_loss": diagnostic["horizon"] if diagnostic else None, "lr": optimizer.param_groups[0]["lr"]})
        pd.DataFrame(training_history).to_csv(folder / "training_history.csv", index=False)
        print("LATENT", seed, epoch, steps, best_score, flush=True)
        stop = first_eligible_epoch is not None and epoch % 2 == 0 and epoch-last_improvement_epoch >= 20
        finished = stop or epoch == P["training"]["maximum_epochs"]
        checkpoint(epoch+1, 0, rows)
        if finished:
            break
        epoch += 1
    last_epoch = training_history[-1]["epoch"]
    fit_receipt = {"status": "completed" if best_score is not None else "selection_failure",
        "seed": seed, "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_score": best_score,
        "first_eligible_epoch": first_eligible_epoch, "last_epoch": last_epoch,
        "optimizer_steps": steps, "response_checks": len(response_history),
        "early_stopped": last_epoch < 200, "budget_limited": last_epoch == 200,
        "best_response_sha256": sha(folder / "best_response.pt") if best_score is not None else None,
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "training_history_sha256": sha(folder / "training_history.csv"),
        "cache_receipt_sha256": cache_receipt_sha,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "segment_wall_seconds": time.monotonic()-started}
    dump(folder / "fit_completed.json", fit_receipt)
    if best_score is None:
        raise RuntimeError("No eligible latent response checkpoint")
    dump(folder / "selected_frozen.json", {"status": "frozen_before_transfer", "seed": seed,
        "selected_epoch": best_epoch, "selection_validation_h200_mean_r2": best_score,
        "selected_checkpoint_sha256": sha(folder / "best_response.pt"),
        "protocol_sha256": sha(CODE / "protocol.json"), "code_manifest_sha256": sha(CODE / "manifest.json"),
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "fit_completed_sha256": sha(folder / "fit_completed.json"), "transfer_used_for_selection": False})
    print("LATENT_FIT_COMPLETE", seed, last_epoch, best_epoch, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("horizon", type=int, choices=P["horizons"])
    parser.add_argument("seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    if args.horizon != HORIZON:
        raise ValueError("Horizon argument changed during setup")
    fit(args.seed)
