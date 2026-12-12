"""Frozen training-batch forward/backward timing; no optimizer or updates."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
GRAPH = ROOT / "notebooks/results/mixed200_graph_context_v1"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = GRAPH / "runtime_backward_audit_v1"
P = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text())


def import_at(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError("Imported unexpected frozen helper")
    return module


def one_pass(fit, model, batch, stats, *, timed: bool):
    model.zero_grad(set_to_none=True)
    before = time.perf_counter()
    one_step, objective = fit.losses(model, batch, stats, 64, truncated=True)
    between = time.perf_counter()
    objective.backward()
    after = time.perf_counter()
    grads = [parameter.grad for parameter in model.parameters()]
    if any(gradient is None for gradient in grads):
        raise ValueError("Missing training gradient")
    if not bool(torch.isfinite(one_step) and torch.isfinite(objective)) or \
            any(not bool(torch.isfinite(gradient).all()) for gradient in grads):
        raise FloatingPointError("Nonfinite output or gradient")
    values = {"one_step_raw": float(one_step.detach()), "raw64": float(objective.detach())}
    if timed:
        values["forward_seconds"] = between - before
        values["backward_seconds"] = after - between
        values["total_seconds"] = after - before
    return values, [gradient.detach().clone() for gradient in grads]


def main():
    prior = import_at("frozen_forward_audit", GRAPH / "runtime_audit_v1/code_v1/runtime_audit.py")
    fit = import_at("frozen_graph_fit_for_backward", GRAPH / "code_v1/fit.py")
    if prior.sha(GRAPH / "runtime_audit_v1/code_v1/manifest.json") != P["prior_manifest_sha256"] or \
            prior.sha(GRAPH / "runtime_audit_v1/receipt.json") != P["prior_receipt_sha256"]:
        raise ValueError("Prior timing audit changed")
    inputs = prior.verify_inputs()
    train = torch.load(OLD / "cache/training.pt", map_location="cpu", weights_only=False)
    stats = torch.load(OLD / "cache/statistics.pt", map_location="cpu", weights_only=False)
    graphs = torch.load(GRAPH / "graph_cache/training.pt", map_location="cpu", weights_only=False)
    identities = [(item["source"], int(item["trajectory_id"])) for item in train]
    if len(train) != 120 or len(graphs) != 120 or \
            identities != [(item["source"], int(item["trajectory_id"])) for item in graphs] or \
            sorted(identities) != sorted((source, index)
                for source in ("node_mixed", "stiffness_mixed") for index in range(60)) or \
            any(item["z"].shape[0] != 500 for item in train):
        raise ValueError("Training cache identity or frame count changed")
    batches = {}
    batch_identities = {}
    for start in (2, 250):
        examples = [(identities.index((source, index)), start)
                    for source in ("node_mixed", "stiffness_mixed") for index in range(8)]
        batches[start] = fit.make_batch(train, graphs, examples, 64, train=True)
        batch_identities[str(start)] = [dict(source=identities[index][0],
                                             trajectory_id=identities[index][1], start=start)
                                        for index, _ in examples]
    conditions = []
    parameter_hashes = {}
    torch.set_num_threads(6)
    try:
        for seed in (123, 456):
            meta = prior.PROTOCOL["checkpoints"][str(seed)]
            if prior.sha(ROOT / meta["path"]) != meta["sha256"]:
                raise ValueError("Frozen checkpoint changed")
            checkpoint = torch.load(ROOT / meta["path"], map_location="cpu", weights_only=False)
            for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"):
                if not torch.equal(stats[key], checkpoint["stats"][key]):
                    raise ValueError(f"Statistic mismatch: {seed}/{key}")
            master = fit.GraphContextPropagator("neighbor_mp")
            master.load_state_dict(checkpoint["model_state_dict"], strict=True)
            master.train().requires_grad_(True)
            model_hash = fit.baseline.state_hash(master.state_dict())
            parameter_hashes[str(seed)] = {"before": model_hash}
            for start in (2, 250):
                reference = None
                for flush in (False, True):
                    if not torch.set_flush_denormal(flush):
                        raise RuntimeError("CPU flush-denormal control unavailable")
                    model = copy.deepcopy(master)
                    batch = copy.deepcopy(batches[start])
                    _ = one_pass(fit, model, batch, stats, timed=False)
                    values, gradients = one_pass(fit, model, batch, stats, timed=True)
                    if fit.baseline.state_hash(model.state_dict()) != model_hash:
                        raise ValueError("Parameters changed without optimizer")
                    tiny = torch.finfo(gradients[0].dtype).tiny
                    subnormal = sum(int(((g != 0) & (g.abs() < tiny)).sum()) for g in gradients)
                    nonzero = sum(int((g != 0).sum()) for g in gradients)
                    if reference is None:
                        reference = (values, gradients)
                    output_delta = max(abs(values[key] - reference[0][key])
                                       for key in ("one_step_raw", "raw64"))
                    gradient_delta = max(float((g - ref).abs().max())
                                         for g, ref in zip(gradients, reference[1]))
                    if not all(math.isfinite(values[key]) for key in
                               ("forward_seconds", "backward_seconds", "total_seconds")):
                        raise ValueError("Nonfinite time")
                    conditions.append({"seed": seed, "start": start, "threads": 6,
                        "flush_denormal": flush, **values, "gradients_finite": True,
                        "gradient_subnormal_count": subnormal,
                        "gradient_nonzero_count": nonzero,
                        "max_abs_output_difference_vs_flushfalse": output_delta,
                        "max_abs_gradient_difference_vs_flushfalse": gradient_delta,
                        "model_state_sha256": model_hash})
            parameter_hashes[str(seed)]["after"] = fit.baseline.state_hash(master.state_dict())
            if parameter_hashes[str(seed)]["after"] != model_hash:
                raise ValueError("Master parameters changed")
    finally:
        torch.set_flush_denormal(False)
    receipt = {"status": "completed_no_optimizer_or_update",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": os.environ.get("PBS_JOBID"), "runtime_code_manifest_sha256":
            prior.sha(OUT / "code_v1/manifest.json"),
        "graph_code_manifest_sha256": inputs["graph_code_manifest"],
        "prior_manifest_sha256": P["prior_manifest_sha256"],
        "prior_receipt_sha256": P["prior_receipt_sha256"],
        "input_sha256": inputs, "batch_identities": batch_identities,
        "model_training_mode": True, "requires_grad": True,
        "warmup_forward_backward_per_condition": 1,
        "timed_forward_backward_per_condition": 1,
        "optimizer_or_parameter_update": False,
        "validation_or_test_tensors_read": False,
        "parameter_hashes": parameter_hashes, "conditions": conditions}
    target = OUT / "receipt.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("COMPLETED", target, flush=True)


if __name__ == "__main__":
    main()
