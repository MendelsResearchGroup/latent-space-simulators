"""Focused frozen-input, loss/gradient, and warm epoch-zero parity checks."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)
import fit as F

OUT = F.OUT


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    torch.set_num_threads(6)
    train, val, stats, cache = F.baseline.load_prepared()
    if len(train) != 120 or len(val) != 80 or \
            [x["trajectory_id"] for x in train if x["source"] == "node_mixed"] != list(range(60)) or \
            [x["trajectory_id"] for x in val if x["source"] == "node_mixed"] != list(range(60,100)):
        raise ValueError("Frozen train/validation split mismatch")
    F.seed_everything(123)
    seed_meta = F.P["warm_checkpoints"]["123"]
    warm_path = ROOT / seed_meta["path"]
    if sha(warm_path) != seed_meta["sha256"]:
        raise ValueError("Warm checkpoint changed")
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    model = F.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(warm["model_state_dict"], strict=True)
    model.train()
    first_four_per_source = [i for source in F.SOURCES
                             for i, record in enumerate(train) if record["source"] == source][:4]
    first_four_per_source += [i for i, record in enumerate(train)
                              if record["source"] == "stiffness_mixed"][:4]
    examples = [(i, t) for i in first_four_per_source for t in range(2, 10)]
    if len(examples) != 64 or [train[i]["source"] for i in first_four_per_source].count("node_mixed") != 4:
        raise ValueError("Focused batch is not four networks per source")
    counts = {h: len(F.training_examples(train, h)) for h in (16,64,192)}
    if counts != {16:57840,64:52080,192:36720}:
        raise ValueError("All-valid-start training window counts changed")
    data = F.make_batch(train, examples, 192, train=True)
    parameters = list(model.parameters())
    tick = time.perf_counter()
    full_pred = F.unroll(model, data, stats, 192, truncated=False)
    full_error = (full_pred-data[1])/stats["dz_std"]
    full_one, full_loss = full_error[:,0].square().mean(), full_error.square().mean()
    full_grad = torch.autograd.grad(full_loss, parameters)
    full_seconds = time.perf_counter()-tick
    full_saved = full_pred.detach().clone()
    del full_pred, full_error
    tick = time.perf_counter()
    trunc_pred = F.unroll(model, data, stats, 192, truncated=True)
    trunc_error = (trunc_pred-data[1])/stats["dz_std"]
    trunc_one, trunc_loss = trunc_error[:,0].square().mean(), trunc_error.square().mean()
    trunc_grad = torch.autograd.grad(trunc_loss, parameters)
    trunc_seconds = time.perf_counter()-tick
    forward_max_diff = float((full_saved-trunc_pred.detach()).abs().max())
    full_vector = torch.cat([g.reshape(-1) for g in full_grad])
    trunc_vector = torch.cat([g.reshape(-1) for g in trunc_grad])
    cosine = torch.nn.functional.cosine_similarity(full_vector, trunc_vector, dim=0)
    attention_norms = {}
    for name, grads in (("full", full_grad), ("truncated", trunc_grad)):
        attention_norms[name] = float(torch.linalg.vector_norm(torch.cat([
            g.reshape(-1) for (parameter_name, _), g in zip(model.named_parameters(), grads)
            if parameter_name.startswith(("token_encoder", "cross_attention"))])))
    if not all(bool(torch.isfinite(x)) for x in (full_one, full_loss, trunc_one, trunc_loss, cosine)) or \
            forward_max_diff != 0 or float(full_loss.detach()) != float(trunc_loss.detach()) or \
            any(value <= 0 for value in attention_norms.values()) or \
            bool(torch.allclose(full_vector, trunc_vector, atol=1e-7, rtol=1e-5)):
        raise ValueError("Actual full/truncated H192 forward parity or gradient distinction failed")
    # Epoch-zero parity for both seed-matched warm checkpoints, no optimization.
    ae, norm = F.baseline.D.load_ae(ROOT / F.baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    parity = {}
    for seed in F.P["seeds"]:
        metadata = F.P["warm_checkpoints"][str(seed)]
        path = ROOT / metadata["path"]
        if sha(path) != metadata["sha256"]:
            raise ValueError(f"Warm checkpoint changed: seed{seed}")
        warm_seed = torch.load(path, map_location="cpu", weights_only=False)
        parity_model = F.RollingHistoryGraphPropagator(attention=True)
        parity_model.load_state_dict(warm_seed["model_state_dict"], strict=True)
        parity_model.eval()
        folder = OUT / f"checks_epoch0_fulltrunc_s{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        response = F.baseline.response_check(0, 0, parity_model, val, stats, ae, norm, folder)
        F.assert_epoch0_parity(folder, seed, response)
        old_epoch = metadata["selected_epoch"]
        old_rows = pd.read_csv(F.baseline.OUT / f"history_attention_s{seed}" /
                               "validation" / f"epoch_{old_epoch:03d}" / "per_network.csv")
        new_rows = pd.read_csv(folder / "validation/epoch_000/per_network.csv")
        old_rows = old_rows.sort_values(["source", "trajectory_id", "horizon"]).reset_index(drop=True)
        new_rows = new_rows.sort_values(["source", "trajectory_id", "horizon"]).reset_index(drop=True)
        parity[str(seed)] = {"max_pred_p_abs": float(np.nanmax(np.abs(
            old_rows.pred_p_ratio.to_numpy() - new_rows.pred_p_ratio.to_numpy()))),
            "eligible": response["eligible"], "score": response["score"],
            "new_per_network_sha256": sha(folder / "validation/epoch_000/per_network.csv")}
    if any(parameter.grad is not None for parameter in ae.parameters()):
        raise ValueError("Frozen AE accumulated a gradient")
    # Mirrors the concrete fit recipe types; fail before any HPC submission.
    native_recipe = {"arm": "fixed_full", "seed": 123,
                     "training_starts_by_horizon": {str(h): [2,499-h] for h in (16,64,192)},
                     "training_examples_by_horizon": {str(h): counts[h] for h in (16,64,192)},
                     "validation_diagnostic_starts": list(F.VAL_STARTS),
                     "cache_sha256": cache["files_sha256"],
                     "warm_selected_epoch": int(seed_meta["selected_epoch"]),
                     "initial_state_sha256": F.baseline.state_hash(model.state_dict()),
                     "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                     "train_ids": [0,59], "validation_ids": [60,99]}
    json.dumps(native_recipe)
    receipt = {"status": "passed", "all_valid_start_counts": counts,
        "actual_batch": {"seed": 123, "batch_graphs": len(examples),
        "network_ids_by_source": {source: [int(train[i]["trajectory_id"]) for i in first_four_per_source
                                           if train[i]["source"] == source] for source in F.SOURCES},
        "starts": [2,3,4,5,6,7,8,9],
        "free_unroll_steps": 192,
        "full_one_step": float(full_one.detach()), "full_loss": float(full_loss.detach()),
        "truncated_one_step": float(trunc_one.detach()),
        "truncated_loss": float(trunc_loss.detach()),
        "forward_max_abs_diff": forward_max_diff,
        "full_vs_truncated_gradient_cosine": float(cosine.detach()),
        "full_gradient_norm": float(full_vector.norm()),
        "truncated_gradient_norm": float(trunc_vector.norm()),
        "attention_gradient_norms": attention_norms,
        "full_forward_backward_s": full_seconds,
        "truncated_forward_backward_s": trunc_seconds,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "epoch0_physical_parity": parity,
        "frozen_ae_gradients_none": True, "native_json_preflight": True,
        "prepared_cache_receipt_sha256": sha(F.baseline.OUT / "cache/receipt.json"),
        "old_code_manifest_sha256": sha(F.OLD_CODE / "manifest.json"),
        "checks_script_sha256": sha(Path(__file__)),
        "fit_script_sha256": sha(F.CODE / "fit.py"),
        "protocol_sha256": sha(F.CODE / "protocol.json"),
        "warm_checkpoints_sha256": {str(seed): sha(ROOT / F.P["warm_checkpoints"][str(seed)]["path"])
                                    for seed in F.P["seeds"]},
        "test_response_used": False}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["actual_batch"], indent=2))
    print(json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
