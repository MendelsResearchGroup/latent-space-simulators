"""Serial low-T fits of the already defined same-frame spatial JEPA AE."""
from __future__ import annotations

import argparse
import copy
import math
import os
import platform
import random
import sys
import time

import numpy as np
import torch

from hpc.experiments.paper_jepa_lowt_v1 import core as C


def _input_receipt(study: str, seed: int) -> dict:
    entry, _ = C._warm_entry(study, seed)
    manifest = C._manifest()
    return {"protocol_sha256": C.sha(C.CODE / "protocol.json"),
            "core_sha256": C.sha(C.CODE / "core.py"), "trainer_sha256": C.sha(C.CODE / "train.py"),
            "spatial_objective_sha256": C.sha(C.SPATIAL.__file__),
            "spatial_helper_sha256": C.sha(C.SPATIAL.S.__file__),
            "spatial_batch_sha256": C.sha(C.SPATIAL.B.__file__),
            "data_manifest_sha256": C.P["data_manifest_sha256"],
            "cache_sha256": {s: manifest["datasets"][s]["cache_sha256"] for s in C.SOURCES},
            "warm_ae_sha256": entry["sha256"], "warm_recipe_sha256": entry["recipe_sha256"]}


def _scale_rows(train, seed: int):
    frames = (0, 63, 127, 191, 255, 319, 383, 499)
    rng = random.Random(seed)
    rows = [(i, t) for i in range(len(train)) for t in frames]
    rng.shuffle(rows)
    return rows if len(rows) == 16 else rows[:64]


@torch.no_grad()
def _warm_z_std(ae, norm, train, h0):
    ae.eval()
    total = torch.zeros(2, dtype=torch.float64, device="cuda")
    squares = torch.zeros_like(total)
    count = 0
    for i in range(len(train)):
        for first in range(0, 500, 64):
            rows = [(i, t) for t in range(first, min(first+64, 500))]
            z = C.SPATIAL.unmasked_latents_many(ae, norm, train, h0, rows).double()
            total += z.sum(0)
            squares += z.square().sum(0)
            count += len(rows)
    variance = (squares - total.square()/count)/(count-1)
    result = variance.clamp_min(0).sqrt().float().clamp_min(1e-6)
    if result.shape != (2,) or not bool(torch.isfinite(result).all()):
        raise ValueError("Warm training latent scale invalid")
    return result, count


def fit(study: str, seed: int):
    if seed not in C.study_spec(study)["seeds"]:
        raise ValueError(f"Undeclared seed {study}/{seed}")
    if not torch.cuda.is_available():
        raise RuntimeError("The documented PC GPU is required for spatial JEPA training")
    torch.set_num_threads(6)
    started = time.monotonic()
    folder = C.selected_folder(study, seed)
    receipt = _input_receipt(study, seed)
    if (folder / "ae_completed.json").exists():
        completed = __import__("json").loads((folder / "ae_completed.json").read_text())
        selected = __import__("json").loads((folder / "ae_selected_frozen.json").read_text())
        old_recipe = __import__("json").loads((folder / "ae_recipe.json").read_text())
        if (completed["status"] != "completed" or old_recipe["inputs"] != receipt or
            selected["selected_ae_sha256"] != C.sha(folder / "selected_ae.pt") or
            completed["recipe_sha256"] != C.sha(folder / "ae_recipe.json")):
            raise ValueError(f"Completed fit identity changed: {study}/{seed}")
        print("ALREADY_COMPLETE", study, seed, selected["selected_epoch"], flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    recipe_path = folder / "ae_recipe.json"
    if recipe_path.exists():
        if __import__("json").loads(recipe_path.read_text())["inputs"] != receipt:
            raise ValueError("Training input or code identity changed")
    else:
        C.dump(recipe_path, {"study": study, "seed": seed, "inputs": receipt,
                             "train_ids": C._ids(study, "train"),
                             "validation_ids": C._ids(study, "validation"),
                             "frames": [0, 499], "cadence_md": 200,
                             "selection": C.P["selection"], "training": C.P["training"],
                             "host": platform.node(), "python": sys.executable,
                             "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})
    train = C.load_split(study, "train")
    val = C.load_split(study, "validation")
    count = len(train) // 2
    if len(train) != 2 * len(C._ids(study, "train")) or len(val) != 40:
        raise ValueError("Low-T source-balanced cohort changed")
    ae, norm, warm_receipt = C.load_warm(study, seed, "cuda")
    warm_parameters = {name: value.detach().cpu().clone() for name, value in ae.named_parameters()}
    ae.requires_grad_(True)
    for module in (ae.ref_edge_in, ae.ref_node_in):
        module.requires_grad_(False)
    ema = copy.deepcopy(ae).eval().requires_grad_(False)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    predictor = C.SPATIAL.RegionPredictor().to("cuda")
    h0_train, edge_train = C.SPATIAL.prepared(ae, norm, train)
    h0_val, edge_val = C.SPATIAL.prepared(ae, norm, val)
    scale_rows = _scale_rows(train, seed)
    with torch.no_grad():
        z_std, z_count = _warm_z_std(ae, norm, train, h0_train)
        reconstruction, latent, targets, deltas = C.SPATIAL.spatial_losses(
            ae, ema, predictor, norm, z_std, train, h0_train, edge_train,
            scale_rows, seed, 0, "spatial_jepa")
    scales = {"reconstruction": float(reconstruction), "latent": float(latent),
              "z_std": z_std.detach().cpu().tolist(),
              "z_std_training_graphs": z_count,
              "teacher_target_variance": targets.var(0).cpu().tolist(),
              "teacher_displacement_variance": deltas.var(0).cpu().tolist(),
              "scale_rows": [list(row) for row in scale_rows]}
    if not all(math.isfinite(scales[key]) and scales[key] > 0 for key in ("reconstruction", "latent")):
        raise ValueError("Initial paired loss scales are nonpositive or nonfinite")
    scales_path = folder / "initial_scales.json"
    if scales_path.exists():
        if __import__("json").loads(scales_path.read_text()) != scales:
            raise ValueError("Train-only loss scaling changed")
    else:
        C.dump(scales_path, scales)
    optimizer = torch.optim.Adam([p for p in ae.parameters() if p.requires_grad] +
                                 list(predictor.parameters()), lr=1e-5, weight_decay=1e-5)
    rows_by_source = {source: [(i, t) for i in range(j*count, (j+1)*count) for t in range(500)]
                      for j, source in enumerate(C.SOURCES)}
    best, best_epoch, last_improvement = math.inf, None, None
    history = []
    first_epoch = 0
    recovery_path = folder / "ae_recovery.pt"
    if recovery_path.exists():
        recovery = torch.load(recovery_path, map_location="cuda", weights_only=False)
        if recovery["recipe_sha256"] != C.sha(recipe_path) or recovery["scales_sha256"] != C.sha(scales_path):
            raise ValueError("AE recovery recipe or scale identity changed")
        ae.load_state_dict(recovery["ae"])
        ema.load_state_dict(recovery["ema"])
        predictor.load_state_dict(recovery["predictor"])
        optimizer.load_state_dict(recovery["optimizer"])
        rows_by_source = recovery["rows_by_source"]
        best, best_epoch = recovery["best"], recovery["best_epoch"]
        last_improvement, history = recovery["last_improvement"], recovery["history"]
        torch.set_rng_state(recovery["torch_rng"].cpu())
        torch.cuda.set_rng_state_all(recovery["cuda_rng"])
        random.setstate(recovery["python_rng"])
        np.random.set_state(recovery["numpy_rng"])
        first_epoch = recovery["next_epoch"]
        if last_improvement is not None and history[-1]["epoch"] % 2 == 0 and history[-1]["epoch"] - last_improvement >= 20:
            first_epoch = 201
    for epoch in range(first_epoch, 201):
        if epoch:
            ae.train(); predictor.train(); ema.eval()
            for j, source in enumerate(C.SOURCES):
                random.Random(seed * 1000003 + epoch * 2 + j).shuffle(rows_by_source[source])
            running = [0., 0., 0]
            for cursor in range(0, count * 500, 32):
                examples = (rows_by_source[C.SOURCES[0]][cursor:cursor+32] +
                            rows_by_source[C.SOURCES[1]][cursor:cursor+32])
                optimizer.zero_grad(set_to_none=True)
                for first in range(0, len(examples), 8):
                    part = examples[first:first+8]
                    recon, regional, _, _ = C.SPATIAL.spatial_losses(ae, ema, predictor,
                        norm, z_std, train, h0_train, edge_train, part, seed, epoch, "spatial_jepa")
                    objective = recon / scales["reconstruction"] + regional / scales["latent"]
                    (objective * len(part) / len(examples)).backward()
                    running[0] += float(recon.detach()) * len(part)
                    running[1] += float(regional.detach()) * len(part)
                    running[2] += len(part)
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1., error_if_nonfinite=True)
                optimizer.step()
                C.SPATIAL.update_ema(ae, ema)
            train_loss = {"hidden_position_mse": running[0]/running[2],
                          "regional_latent_mse": running[1]/running[2],
                          "frames_seen": running[2]}
        else:
            train_loss = None
        report = C.SPATIAL.ae_validation(ae, norm, val, h0_val, edge_val, seed, epoch,
                                          folder, C.SOURCES) if epoch % 2 == 0 else None
        if report is not None:
            C.dump(folder / f"ae_validation_epoch_{epoch:03d}.json", report)
        if report is not None:
            score = report["score"]
            if not math.isfinite(score):
                raise ValueError("Nonfinite validation hidden-position score")
            if score < best * (1 - 1e-4):
                best, best_epoch, last_improvement = score, epoch, epoch
                C.save(folder / "selected_ae.pt", {"ae_state_dict": copy.deepcopy(ae.state_dict()),
                    "epoch": epoch, "validation_hidden_mse": best,
                    "protocol_sha256": receipt["protocol_sha256"]})
        history.append({"epoch": epoch, "train": train_loss, "validation": report,
                        "best_epoch": best_epoch, "best_score": best})
        C.dump(folder / "ae_history.json", history)
        C.save(recovery_path, {"next_epoch": epoch+1, "ae": ae.state_dict(),
            "ema": ema.state_dict(), "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(), "rows_by_source": rows_by_source,
            "best": best, "best_epoch": best_epoch, "last_improvement": last_improvement,
            "history": history, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(), "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(), "recipe_sha256": C.sha(recipe_path),
            "scales_sha256": C.sha(scales_path)})
        print(study, seed, "epoch", epoch, "best", best, flush=True)
        if epoch % 2 == 0 and epoch - last_improvement >= 20:
            break
    if best_epoch is None:
        raise RuntimeError("No selected low-T spatial JEPA AE checkpoint")
    selected_path = folder / "selected_ae.pt"
    selected = torch.load(selected_path, map_location="cuda", weights_only=False)
    ae.load_state_dict(selected["ae_state_dict"], strict=True)
    changes = [float((value.detach().cpu()-warm_parameters[name]).abs().max())
               for name, value in ae.named_parameters()]
    selected_receipt = {"selected_epoch": best_epoch,
                        "selected_ae_sha256": C.sha(selected_path),
                        "validation_hidden_mse": best,
                        "max_abs_parameter_change_from_warm": max(changes),
                        "changed_tensor_count": sum(value > 0 for value in changes),
                        "representation_changed": bool(best_epoch > 0 and any(value > 0 for value in changes)),
                        "warm_ae_sha256": warm_receipt["warm_ae_sha256"],
                        "response_informed_selection": False}
    C.dump(folder / "ae_selected_frozen.json", selected_receipt)
    C.dump(folder / "ae_completed.json", {"status": "completed", "study": study, "seed": seed,
            "selected": selected_receipt, "recipe_sha256": C.sha(recipe_path),
            "initial_scales_sha256": C.sha(scales_path),
            "elapsed_seconds": time.monotonic()-started,
            "host": platform.node(), "environment": sys.executable})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--study", choices=("one", "forty"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.all:
        if args.study is not None or args.seed is not None:
            parser.error("--all cannot be combined with --study or --seed")
        for study, seed in (("one", 123), ("one", 456), ("one", 786), ("forty", 123)):
            fit(study, seed)
    else:
        if args.study is None or args.seed is None:
            parser.error("Specify --all or both --study and --seed")
        fit(args.study, args.seed)


if __name__ == "__main__":
    main()
