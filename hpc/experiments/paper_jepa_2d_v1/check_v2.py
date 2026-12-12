"""Focused real-graph gradient and EMA check before the paired study."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch

from hpc.experiments.paper_jepa_2d_v1 import run_v2 as J


def norm(parameters, gradients):
    return math.sqrt(sum(float(g.square().sum()) for g in gradients if g is not None))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for resource check")
    torch.set_num_threads(6)
    sims, hashes = J.load_raw(0, 0)
    ae, normalization = J.warm_model()
    ema = copy.deepcopy(ae).eval().requires_grad_(False)
    h0 = J.static_h0(ae, normalization, sims)
    stats = J.frozen_stats()
    targets = [torch.stack([(frame.x[:, :2].float() - sim[0].x[:, :2].float()) /
               (sim[0].x[:, :2].float().amax(0) - sim[0].x[:, :2].float().amin(0)).clamp_min(1e-6)
               for frame in sim]) for sim in sims]
    R = J.H.frozen_modules()
    torch.manual_seed(123)
    base = R.RollingHistoryGraphPropagator(attention=True).to(J.DEVICE)
    rows = [(0, 2), (1, 2)]
    packed = J.pack(sims, rows)
    direct_target = torch.cat([targets[i][t] for i, t in rows]).to(J.DEVICE)
    target_error = float((packed["node_feature"] - direct_target).abs().max())
    if target_error > 2e-7:
        raise ValueError("Manually cached displacement differs from batch_delta_graphs")
    out = {}
    online = [p for p in ae.parameters() if p.requires_grad]
    decoder = list(ae.node_decoder.parameters())
    for arm in J.P["arms"]:
        model = copy.deepcopy(base)
        recon, latent = J.loss_pair(ae, ema, model, normalization, stats,
                                    sims, h0, targets, rows, arm)
        ae_gradient = torch.autograd.grad(latent, online, retain_graph=True, allow_unused=True)
        prop_gradient = torch.autograd.grad(latent, tuple(model.parameters()), retain_graph=True,
                                            allow_unused=False)
        decoder_gradient = torch.autograd.grad(latent, decoder, allow_unused=True)
        ae_norm = norm(online, ae_gradient)
        prop_norm = norm(tuple(model.parameters()), prop_gradient)
        if prop_norm <= 0 or not torch.isfinite(latent) or not torch.isfinite(recon):
            raise ValueError(f"Predictor has no finite future gradient: {arm}")
        if any(g is not None for g in decoder_gradient):
            raise ValueError("Future latent loss reached decoder")
        if arm == "reconstruction_control" and ae_norm != 0:
            raise ValueError("Control future gradient reached online encoder")
        if arm == "temporal_jepa" and ae_norm <= 0:
            raise ValueError("JEPA future gradient missed online encoder")
        out[arm] = {"reconstruction_loss": float(recon), "latent_loss": float(latent),
                    "online_ae_future_gradient_norm": ae_norm,
                    "predictor_future_gradient_norm": prop_norm,
                    "decoder_future_gradient_none": True}
    before = next(ema.node_in.parameters()).detach().clone()
    with torch.no_grad():
        next(ae.node_in.parameters()).add_(1.)
    J.update_ema(ae, ema)
    expected = before + 0.01
    ema_error = float((next(ema.node_in.parameters()) - expected).abs().max())
    if ema_error > 2e-7:
        raise ValueError("EMA momentum .99 update changed")
    receipt = {"status": "passed", "scope": "raw training ID0/source, t=2, no validation/test",
               "raw_trajectory_hashes": hashes, "gradient_routing": out,
               "ema_max_abs_error": ema_error, "target_cache_max_abs_error": target_error,
               "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
    J.OUT.mkdir(parents=True, exist_ok=True)
    J.dump(J.OUT / "focused_check.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
