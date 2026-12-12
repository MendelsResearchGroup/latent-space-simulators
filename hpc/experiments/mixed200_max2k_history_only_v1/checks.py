"""Focused compatibility checks for the proposed history-only comparison."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

import fit_history as N


def main() -> None:
    frozen = N.P["frozen_transfer"]["code_root"]
    assert Path(N.F.__file__).resolve() == N.ROOT / frozen / "evaluate_transfer.py"
    assert Path(N.F.S.__file__).resolve() == N.ROOT / \
        N.F.P["frozen_inputs"]["source_loader"]["path"]
    assert Path(N.F.R.__file__).resolve() == N.ROOT / \
        N.F.P["frozen_inputs"]["rich_run"]["path"]
    assert Path(N.F.E.__file__).resolve() == N.ROOT / \
        N.F.P["frozen_inputs"]["evaluator"]["path"]
    assert N.F.verify_inputs()
    model_source = N.ROOT / N.P["history_only_source"]["path"]
    assert list(inspect.signature(N.model_class(model_source).forward).parameters) == ["self", "window"]
    context, history, init_hashes, parameter_counts = N.initialized_pair(123, model_source)
    assert parameter_counts["history_only"] < parameter_counts["context_on"]
    records = []
    for index in range(2):
        torch.manual_seed(index)
        h0 = torch.randn(7 + index, 16)
        records.append({"z": torch.randn(500, 2), "h0": h0,
                        "context": h0.mean(0),
                        "record": {"h0": h0}})
    stats = {"z_mean": torch.zeros(2), "z_std": torch.ones(2),
             "dz_mean": torch.zeros(2), "dz_std": torch.ones(2),
             "context_mean": torch.zeros(16), "context_std": torch.ones(16)}
    for arm, model in (("context_on", context), ("history_only", history)):
        data = N.batch(records, [(0, 2), (1, 3)], arm, True)
        one, full = N.losses(model, data, stats, arm)
        assert bool(torch.isfinite(one)) and bool(torch.isfinite(full))
        full.backward()
        assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and
                   bool(p.grad.abs().sum() > 0) for p in model.history.parameters())
        assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and
                   bool(p.grad.abs().sum() > 0) for p in model.head.parameters())
    try:
        history(torch.randn(2, 3, 2), torch.zeros(2, 16))
    except TypeError:
        pass
    else:
        raise AssertionError("History-only forward accepted static context")
    short = [{"z": r["z"][:201], "context": r["context"],
              "record": r["record"]} for r in records]
    first = N.history_latents(history, short, stats)
    poisoned = [{**item, "z": item["z"].clone()} for item in short]
    for item in poisoned:
        item["z"][3:] = float("nan")
    second = N.history_latents(history, poisoned, stats)
    assert first.shape == (2, 198, 2) and \
           first.numpy().tobytes() == second.numpy().tobytes()
    ae, _ = N.F.E.D.load_ae(N.ROOT / N.P["frozen_ae"]["path"], 2)
    assert all(not parameter.requires_grad and parameter.grad is None
               for parameter in ae.parameters())
    assert not (N.OUT / "cache").exists()
    assert all(not (N.OUT / arm / f"s{seed}").exists()
               for arm in N.P["arms"] for seed in N.P["seeds"])
    receipt = {"status": "passed", "checks": [
        "PBS import order resolves frozen source loader, rich rollout, and evaluator",
        "history-only forward accepts only z[B,3,2]",
        "paired same-seed GRU initialization and unequal recorded capacities",
        "finite one-step and full differentiable H16 losses with nonzero GRU/head gradients",
        "poisoned z[3:] leaves autonomous history-only future bit-identical",
        "frozen AE parameters have no gradients",
        "PBS log/output leaf lifecycle: logs may exist, cache and fit leaves absent"],
        "parameter_counts": parameter_counts, "initial_state_sha256": init_hashes,
        "protocol_sha256": N.sha(N.CODE / "protocol.json"),
        "run_sha256": N.sha(N.CODE / "fit_history.py"),
        "checks_sha256": N.sha(N.CODE / "checks.py"),
        "no_training_or_final_test": True}
    N.dump(N.CODE / "check_receipt.json", receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
