"""Focused prelaunch check for the new detached gradient rule and real H8 batches."""
from __future__ import annotations

import torch

from hpc.experiments.paper_prop_source_balance_v2 import run as G


def main():
    torch.set_num_threads(6)
    node = [torch.tensor([3., 0.])]
    stiff = [torch.tensor([0., 1.])]
    combined, info = G.combine_norm_balanced(node, stiff)
    if not torch.allclose(combined[0], torch.tensor([1., 1.])):
        raise ValueError("Norm-balanced orthogonal-gradient result differs")
    if info["node_scale"] != 2 / 3 or info["stiffness_scale"] != 2:
        raise ValueError("Norm scales differ")
    combined, info = G.combine_norm_balanced([torch.zeros(2)], stiff)
    if not info["ordinary_fallback"] or not torch.allclose(combined[0], stiff[0] / 2):
        raise ValueError("Zero-norm ordinary-mean fallback differs")
    combined, _ = G.combine_norm_balanced([None], [None])
    if combined != [None]:
        raise ValueError("Unused-gradient handling differs")
    H, R, train, _, stats, _, _, cache_sha = G.dependencies()
    R.seed_everything(123)
    model = R.RollingHistoryGraphPropagator(attention=True)
    examples = {source: [(i, 2) for i, r in enumerate(train) if r["source"] == source][:2]
                for source in G.SOURCES}
    gradients = {}
    for source in G.SOURCES:
        gradients[source], _ = G.G.source_gradient(H, R, model, train, examples[source], stats)
    combined, info = G.combine_norm_balanced(gradients[G.SOURCES[0]], gradients[G.SOURCES[1]])
    if not all(bool(torch.isfinite(g).all()) for g in combined if g is not None):
        raise ValueError("Real combined gradient nonfinite")
    if not info["node_grad_norm"] > 0 or not info["stiffness_grad_norm"] > 0:
        raise ValueError("Real source gradient vanished")
    G.OUT.mkdir(parents=True, exist_ok=True)
    G.G.dump(G.OUT / "prelaunch_check.json", {
        "status": "passed", "protocol_sha256": G.G.sha(G.CODE / "protocol.json"),
        "runner_sha256": G.G.sha(G.CODE / "run.py"),
        "worker_sha256": G.G.sha(G.CODE / "worker.py"),
        "check_sha256": G.G.sha(G.CODE / "check.py"),
        "base_runner_sha256": G.G.sha(G.G.CODE / "run_v2.py"),
        "cache_receipt_sha256": cache_sha,
        "real_gradient_norms": {"node": info["node_grad_norm"], "stiffness": info["stiffness_grad_norm"]}})
    print("prelaunch check passed", info, flush=True)


if __name__ == "__main__":
    main()
