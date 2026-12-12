"""Fresh three-arm H16 latent fits with frozen-AE ensemble-response selection."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import ensemble_data as data
import ensemble_scoring as scoring
from history_ablation import PhaseAccelerationPropagator, StateDeltaPropagator
from history3_model_frozen import RollingHistoryGraphPropagator

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_max2k_history_ablation_v1/retry_v2"
P = json.loads((CODE / "protocol.json").read_text())
STARTS = tuple(np.rint(np.linspace(2, 184, 32)).astype(int).tolist())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def save(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(value, pending)
    pending.replace(path)


def verify_code() -> None:
    manifest = json.loads((CODE / "manifest.json").read_text())
    for name, digest in manifest.items():
        if sha(CODE / name) != digest:
            raise ValueError(f"Frozen code changed: {name}")
    for name, digest in P["source_sha256"].items():
        path = (ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1" /
                name) if name == "history_graph_propagator.py" else CODE / name
        if sha(path) != digest:
            raise ValueError(f"Pinned model or helper source changed: {name}")
    if sha(CODE / "history3_model_frozen.py") != \
            P["source_sha256"]["history_graph_propagator.py"]:
        raise ValueError("Private C model copy differs from frozen rich source")
    if sha(ROOT / P["frozen_ae"]["path"]) != P["frozen_ae"]["sha256"]:
        raise ValueError("Frozen AE changed")
    for name, digest in P["training_cache_sha256"].items():
        if sha(ROOT / P["training_cache"] / name) != digest:
            raise ValueError(f"Training cache changed: {name}")
    if sha(ROOT / P["training_initial_velocity_diagnostic"]["path"]) != \
            P["training_initial_velocity_diagnostic"]["sha256"]:
        raise ValueError("Training-only initial-velocity diagnostic changed")


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        cpu = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def initialized_models(seed: int):
    classes = {"state_delta": StateDeltaPropagator,
               "phase_acceleration": PhaseAccelerationPropagator,
               "history3_delta": lambda: RollingHistoryGraphPropagator(attention=True)}
    models = {}
    for arm, cls in classes.items():
        torch.manual_seed(seed)
        models[arm] = cls()
    a, b = models["state_delta"], models["phase_acceleration"]
    for arm in ("phase_acceleration", "history3_delta"):
        for name in ("token_encoder", "cross_attention", "head"):
            getattr(models[arm], name).load_state_dict(getattr(a, name).state_dict(), strict=True)
    for name in ("token_encoder", "cross_attention", "head"):
        for arm in ("phase_acceleration", "history3_delta"):
            if state_hash(getattr(a, name).state_dict()) != \
                    state_hash(getattr(models[arm], name).state_dict()):
                raise ValueError(f"Common module initialization differs: {arm}/{name}")
    return models, {arm: state_hash(model.state_dict()) for arm, model in models.items()}, \
        {arm: sum(x.numel() for x in model.parameters()) for arm, model in models.items()}


def batch(records: list[dict], pairs: list[tuple[int, int]]):
    indices = [i for i, _ in pairs]
    truth = torch.stack([records[i]["z"][t + 1:t + 17] for i, t in pairs])
    nodes = [records[i]["h0"] if "h0" in records[i] else records[i]["record"]["h0"]
             for i in indices]
    lengths = torch.tensor([len(x) for x in nodes])
    tokens = pad_sequence(nodes, batch_first=True)
    mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    context = torch.stack([records[i]["context"] for i in indices])
    return truth, context, tokens, mask


def make_state(records: list[dict], pairs: list[tuple[int, int]], arm: str) -> torch.Tensor:
    t0 = min(x[1] for x in pairs)
    if arm == "state_delta":
        return torch.stack([records[i]["z"][t] for i, t in pairs])
    if arm == "phase_acceleration":
        return torch.stack([records[i]["z"][t - 1:t + 1] for i, t in pairs])
    if t0 < 2:
        raise ValueError("History arm requires three observed states")
    return torch.stack([records[i]["z"][t - 2:t + 1] for i, t in pairs])


def step(model, arm: str, state: torch.Tensor, context: torch.Tensor,
         encoded: torch.Tensor, mask: torch.Tensor, stats: dict):
    zmean, zstd = stats["z_mean"], stats["z_std"]
    if arm == "state_delta":
        out = model((state - zmean) / zstd, encoded, mask)
        following = state + stats["dz_mean"] + stats["dz_std"] * out
        return following, following
    if arm == "phase_acceleration":
        z0, z1 = state[:, 0], state[:, 1]
        velocity = z1 - z0
        phase = torch.cat(((z1 - zmean) / zstd,
                           (velocity - stats["dz_mean"]) / stats["dz_std"]), dim=-1)
        out = model(phase, encoded, mask)
        acceleration = stats["acceleration_mean"] + stats["acceleration_std"] * out
        following = z1 + velocity + acceleration
        return following, torch.stack((z1, following), dim=1)
    standardized_context = (context - stats["context_mean"]) / stats["context_std"]
    out = model((state - zmean) / zstd, standardized_context,
                encoded_tokens=encoded, padding_mask=mask)
    following = state[:, -1] + stats["dz_mean"] + stats["dz_std"] * out
    return following, torch.cat((state[:, 1:], following[:, None]), dim=1)


def losses(model, records, pairs, arm, stats):
    state = make_state(records, pairs, arm)
    truth, context, tokens, mask = batch(records, pairs)
    encoded = model.encode_tokens(tokens, mask)
    errors = []
    for k in range(16):
        following, state = step(model, arm, state, context, encoded, mask, stats)
        errors.append(((following - truth[:, k]) / stats["dz_std"]).square().mean())
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def latent_diagnostic(model, records, arm, stats):
    result = {}
    for source in P["sources"]:
        pairs = [(i, t) for i, row in enumerate(records) if row["source"] == source
                 for t in STARTS]
        sums = [0.0, 0.0]
        for offset in range(0, len(pairs), 64):
            part = pairs[offset:offset + 64]
            one, h16 = losses(model, records, part, arm, stats)
            sums[0] += float(one) * len(part)
            sums[1] += float(h16) * len(part)
        result[source] = {"one_step": sums[0] / len(pairs), "h16": sums[1] / len(pairs),
                          "windows": len(pairs)}
    return result


@torch.no_grad()
def rollout(model, records, arm, stats):
    model.eval()
    observed = P["observed_frames"][arm]
    paths = []
    for offset in range(0, len(records), 24):
        part = records[offset:offset + 24]
        tokens = pad_sequence([r["record"]["h0"] for r in part], batch_first=True)
        lengths = torch.tensor([len(r["record"]["h0"]) for r in part])
        mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
        encoded = model.encode_tokens(tokens, mask)
        context = torch.stack([r["context"] for r in part])
        state = torch.stack([r["z"][:observed] for r in part])
        if observed == 1:
            state = state[:, 0]
        predicted = [state] if observed == 1 else [state[:, k] for k in range(observed)]
        for _ in range(observed, 201):
            next_z, state = step(model, arm, state, context, encoded, mask, stats)
            predicted.append(next_z)
        full = torch.stack(predicted, dim=1)
        paths.extend(full[i].cpu() for i in range(len(part)))
    return paths


@torch.no_grad()
def validation(model, records, arm, stats, ae, norm, folder, epoch, diagnostic):
    model.eval()
    target = folder / "validation" / f"epoch_{epoch:03d}"
    if target.exists():
        raise FileExistsError(target)
    score = scoring.evaluate_latent_paths(rollout(model, records, arm, stats),
        records, ae, norm, P["observed_frames"][arm], target)
    score["epoch"] = epoch
    score["latent_diagnostic"] = diagnostic
    dump(target / "check.json", score)
    return score


def recovery(folder, arm, seed, epoch, model, optimizer, order, train, checks,
             best_epoch, best_score, selected, no_improve):
    dump(folder / "training_history.json", train)
    dump(folder / "validation_history.json", checks)
    save(folder / "recovery.pt", {"arm": arm, "seed": seed, "epoch": epoch,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "order": order,
        "train": train, "checks": checks, "best_epoch": best_epoch,
        "best_score": best_score, "selected": selected, "no_improve": no_improve,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(), "protocol_sha256": sha(CODE / "protocol.json"),
        "manifest_sha256": sha(CODE / "manifest.json")})


def fit(arm: str, seed: int) -> None:
    started = time.monotonic()
    verify_code()
    records, stats, train_receipt = data.load_training_cache()
    validation_records, validation_receipt = data.load_validation_cache(OUT / "cache")
    ae, norm = data.load_ae()
    models, initial_hashes, counts = initialized_models(seed)
    model = models[arm]
    common_hashes = {name: state_hash(getattr(model, name).state_dict())
                     for name in ("token_encoder", "cross_attention", "head")}
    del models
    torch.manual_seed(seed + 10000)
    random.seed(seed)
    np.random.seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["training"]["learning_rate"],
                                 weight_decay=P["training"]["weight_decay"])
    folder = OUT / arm / f"s{seed}"
    if (folder / "fit_completed.json").exists() or (folder / "terminal.pt").exists():
        raise FileExistsError("Fit already completed or terminal; preserve artifacts")
    first, last = P["training"]["starts"][arm]
    order = [(i, t) for i in range(120) for t in range(first, last + 1)]
    if len(order) != P["training"]["examples_per_epoch"][arm]:
        raise ValueError("Training window count changed")
    if (folder / "recovery.pt").exists():
        saved = torch.load(folder / "recovery.pt", map_location="cpu", weights_only=False)
        if saved["arm"] != arm or saved["seed"] != seed or \
                saved["protocol_sha256"] != sha(CODE / "protocol.json") or \
                saved["manifest_sha256"] != sha(CODE / "manifest.json"):
            raise ValueError("Recovery identity changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        order, train, checks = saved["order"], saved["train"], saved["checks"]
        best_epoch, best_score, selected, no_improve = saved["best_epoch"], \
            saved["best_score"], saved["selected"], saved["no_improve"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        completed = saved["epoch"]
    else:
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError("Unrecognized partial fit")
        folder.mkdir(parents=True, exist_ok=True)
        check = validation(model, validation_records, arm, stats, ae, norm, folder, 0,
                           latent_diagnostic(model, validation_records, arm, stats))
        checks, train = [check], []
        best_epoch = best_score = selected = None
        no_improve = 0
        if check["eligible"]:
            best_epoch, best_score, selected = 0, check["selection_score"], "selected_epoch_000.pt"
            save(folder / selected, {"model": copy.deepcopy(model.state_dict()), "epoch": 0,
                                     "selection_score": best_score})
        recovery(folder, arm, seed, 0, model, optimizer, order, train, checks,
                 best_epoch, best_score, selected, no_improve)
        completed = 0
    steps = sum(row["optimizer_steps"] for row in train)
    termination = "maximum_epochs"
    for epoch in range(completed + 1, P["training"]["maximum_epochs"] + 1):
        if best_epoch is not None and epoch - 1 - best_epoch >= 20:
            termination = "patience20_completed_epochs"
            break
        random.shuffle(order)
        order_digest = hashlib.sha256()
        model.train()
        total = 0.0
        for offset in range(0, len(order), 64):
            pairs = order[offset:offset + 64]
            for i, t in pairs:
                order_digest.update(i.to_bytes(2, "little") + t.to_bytes(2, "little"))
            _, loss = losses(model, records, pairs, arm, stats)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training H16 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if any(parameter.grad is not None for parameter in ae.parameters()):
                raise ValueError("Frozen AE acquired gradient")
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(pairs)
        model.eval()
        diagnostic = latent_diagnostic(model, validation_records, arm, stats)
        train.append({"epoch": epoch, "train_h16": total / len(order),
            "validation_latent_diagnostic": diagnostic, "optimizer_steps": len(range(0, len(order), 64)),
            "cumulative_optimizer_steps": steps, "lr": optimizer.param_groups[0]["lr"],
            "training_order_sha256": order_digest.hexdigest()})
        if epoch % 2 == 0:
            check = validation(model, validation_records, arm, stats, ae, norm, folder,
                               epoch, diagnostic)
            score = check["selection_score"]
            improved = check["eligible"] and (best_score is None or score > best_score + 1e-4)
            if improved:
                best_epoch, best_score, selected = epoch, score, f"selected_epoch_{epoch:03d}.pt"
                save(folder / selected, {"model": copy.deepcopy(model.state_dict()), "epoch": epoch,
                                         "selection_score": score})
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 3:
                    optimizer.param_groups[0]["lr"] = max(1e-6, optimizer.param_groups[0]["lr"] / 2)
                    no_improve = 0
            check["lr_after_check"] = optimizer.param_groups[0]["lr"]
            checks.append(check)
        recovery(folder, arm, seed, epoch, model, optimizer, order, train, checks,
                 best_epoch, best_score, selected, no_improve)
        print("FIT", arm, seed, epoch, best_epoch, best_score, flush=True)
    save(folder / "terminal.pt", {"model": model.state_dict(), "epoch": train[-1]["epoch"]})
    if selected is None:
        dump(folder / "fit_failure.json", {"failure": "no_eligible_validation_checkpoint",
             "job_id": os.environ.get("PBS_JOBID"), "arm": arm, "seed": seed,
             "terminal_sha256": sha(folder / "terminal.pt"), "final_test_used": False})
        raise ValueError("No eligible validation checkpoint; no fallback")
    check = next(row for row in checks if row["epoch"] == best_epoch)
    selected_folder = folder / "validation" / f"epoch_{best_epoch:03d}"
    dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "arm": arm, "seed": seed, "selected_epoch": best_epoch,
        "selected_score": best_score, "selected_checkpoint": selected,
        "selected_checkpoint_sha256": sha(folder / selected),
        "selected_check": check, "terminal_sha256": sha(folder / "terminal.pt"),
        "selected_check_sha256": sha(selected_folder / "check.json"),
        "selected_output_sha256": check["output_sha256"],
        "train_history_sha256": sha(folder / "training_history.json"),
        "validation_history_sha256": sha(folder / "validation_history.json"),
        "train_cache_receipt_sha256": sha(data.OLD / "cache/receipt.json"),
        "validation_cache_receipt_sha256": sha(OUT / "cache/validation_ensemble_receipt.json"),
        "initial_model_hashes": initial_hashes, "parameter_counts": counts,
        "shared_initial_module_hashes": common_hashes,
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "termination": termination, "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "final_test_used": False})


def prepare() -> None:
    verify_code()
    _, _, train_receipt = data.load_training_cache()
    records, receipt = data.prepare_validation_cache(OUT / "cache")
    if len(records) != 240:
        raise ValueError("Validation cache cardinality changed")
    dump(OUT / "cache/prep_completed.json", {"status": "completed",
        "job_id": os.environ.get("PBS_JOBID"), "train_cache_receipt_sha256": sha(data.OLD / "cache/receipt.json"),
        "validation_cache_receipt_sha256": sha(OUT / "cache/validation_ensemble_receipt.json"),
        "protocol_sha256": sha(CODE / "protocol.json"), "code_manifest_sha256": sha(CODE / "manifest.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit"))
    parser.add_argument("arm", nargs="?", choices=P["arms"])
    parser.add_argument("seed", nargs="?", type=int, choices=P["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    if args.action == "prepare":
        if args.arm is not None or args.seed is not None:
            parser.error("prepare takes no arm or seed")
        prepare()
    else:
        if args.arm is None or args.seed is None:
            parser.error("fit needs arm and seed")
        fit(args.arm, args.seed)
