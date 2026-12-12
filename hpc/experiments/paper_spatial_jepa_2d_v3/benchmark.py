"""Check spatial batch parity and measure exclusive-GPU training throughput."""
from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from hpc.experiments.paper_spatial_jepa_2d_v1 import run as Old
from hpc.experiments.paper_spatial_jepa_2d_v3 import run as New


def loss(module, ae, ema, pred, norm, z_std, sims, h0, edges, rows, arm, micro,
         backward, scales):
    rec_sum = latent_sum = 0.
    for k in range(0, len(rows), micro):
        part = rows[k:k + micro]
        rec, latent, _, _ = module.spatial_losses(ae, ema, pred, norm, z_std,
                                                  sims, h0, edges, part, 123, 1, arm)
        weight = len(part) / len(rows)
        if backward:
            objective = rec / scales[0] + (latent / scales[1] if arm == "spatial_jepa" else 0)
            (objective * weight).backward()
        rec_sum += float(rec.detach()) * weight
        latent_sum += float(latent.detach()) * weight
    return rec_sum, latent_sum


def run_case(module, models, args, arm, micro, scales, backward=True):
    ae, ema, pred = models
    ae.zero_grad(set_to_none=True)
    pred.zero_grad(set_to_none=True)
    if torch.cuda.is_available() and New.DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    rec, latent = loss(module, ae, ema, pred, *args, arm, micro, backward, scales)
    if torch.cuda.is_available() and New.DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    grads = torch.cat([p.grad.detach().flatten() for p in list(ae.parameters()) +
                       list(pred.parameters()) if p.grad is not None]) if backward else None
    return rec, latent, grads, elapsed


def compare(a, b):
    abs_error = float((a - b).norm())
    return {"absolute_l2": abs_error, "relative_l2": abs_error / max(float(a.norm()), 1e-8),
            "max_absolute": float((a - b).abs().max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    options = parser.parse_args()
    device = torch.device("cpu" if options.cpu else "cuda")
    New.DEVICE = Old.DEVICE = New.J.DEVICE = device
    torch.set_num_threads(6)
    New.verify_manifest()
    sims, hashes = New.J.load_raw(0, 1)
    ae, ema, pred, norm = New.make_models(123)
    h0, edges = New.prepared(ae, norm, sims)
    z_std = New.J.frozen_stats()["z_std"]
    rows = [(i, t) for i in range(4) for t in ((0, 63, 127, 191) if options.cpu else
                                                 (0, 31, 63, 95, 127, 159, 191, 223, 255, 287, 319, 351, 383, 415, 447, 499))]
    selected_rows = [(i, 63) for i in range(4)] if options.cpu else rows
    args = (norm, z_std, sims, h0, edges, selected_rows)
    arms = ("masked_ae", "spatial_jepa")
    candidates = (len(selected_rows),) if options.cpu else (8, 16, 32, 64)
    report = {"status": "checking", "device": str(device), "rows": len(selected_rows),
              "rows_definition": selected_rows, "arms": {}, "candidates": list(candidates),
              "torch": torch.__version__, "cuda_name": torch.cuda.get_device_name(0) if not options.cpu else None,
              "effective_batch": 64 if not options.cpu else 4,
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "tf32_cudnn": torch.backends.cudnn.allow_tf32}
    for arm in arms:
        base_models = (ae, ema, pred)
        initial = run_case(Old, base_models, args, arm, min(8, len(selected_rows)), (1., 1.), False)
        scales = (initial[0], initial[1] if arm == "spatial_jepa" else 1.)
        reference = run_case(Old, base_models, args, arm, min(8, len(selected_rows)), scales)
        report["arms"][arm] = {"reference": {"reconstruction": reference[0],
                                              "latent": reference[1]}, "batched": {}}
        for micro in candidates:
            trial = run_case(New, base_models, args, arm, micro, scales)
            rec_rel = abs(trial[0] - reference[0]) / max(abs(reference[0]), 1e-8)
            latent_rel = abs(trial[1] - reference[1]) / max(abs(reference[1]), 1e-8)
            gradient = compare(reference[2], trial[2])
            passed = rec_rel < 1e-4 and latent_rel < 1e-4 and gradient["relative_l2"] < 1e-3
            report["arms"][arm]["batched"][str(micro)] = {
                "reconstruction": trial[0], "latent": trial[1],
                "reconstruction_relative_error": rec_rel, "latent_relative_error": latent_rel,
                "gradient": gradient, "parity_passed": passed}
            if not passed:
                report["status"] = "failed"
                New.J.dump(New.OUT / ("batch_cpu_parity.json" if options.cpu else "batch_benchmark.json"), report)
                raise ValueError(f"Spatial loss/gradient parity failed: {arm} micro{micro}")
            if not options.cpu:
                times = []
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                run_case(New, base_models, args, arm, micro, scales)
                for _ in range(3):
                    times.append(run_case(New, base_models, args, arm, micro, scales)[3])
                report["arms"][arm]["batched"][str(micro)].update(
                    seconds=times, median_seconds=sorted(times)[1],
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if not options.cpu:
            times = []
            for _ in range(3):
                times.append(run_case(Old, base_models, args, arm, 8, scales)[3])
            report["arms"][arm]["reference"]["seconds"] = times
            report["arms"][arm]["reference"]["median_seconds"] = sorted(times)[1]
    if not options.cpu:
        total = torch.cuda.get_device_properties(0).total_memory
        safe = [m for m in candidates if all(report["arms"][arm]["batched"][str(m)]["peak_reserved_bytes"] <= .8 * total
                                              for arm in arms)]
        if not safe:
            raise RuntimeError("No parity-passed spatial microbatch has 20% GPU memory headroom")
        selected = min(safe, key=lambda m: sum(report["arms"][arm]["batched"][str(m)]["median_seconds"]
                                               for arm in arms))
        report.update(selected_microbatch=selected, total_gpu_bytes=total,
                      selection="minimum summed paired-arm median seconds among parity-passed candidates with reserved memory <=80%")
    report["status"] = "passed"
    New.OUT.mkdir(parents=True, exist_ok=True)
    New.J.dump(New.OUT / ("batch_cpu_parity.json" if options.cpu else "batch_benchmark.json"), report)
    print(json.dumps({"status": report["status"], "device": str(device),
                      "selected_microbatch": report.get("selected_microbatch")}), flush=True)


if __name__ == "__main__":
    main()
