"""Focused local algebra, prefix, and frozen-interface checks; no HPC smoke run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mixed200_max2k_history_ablation_v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src/lss/dynamics"))
sys.path.insert(0, str(ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"))

import torch

import fit_ablation as fit


def main() -> None:
    assert fit.sha(HERE / "history3_model_frozen.py") == \
        fit.P["source_sha256"]["history_graph_propagator.py"]
    assert fit.STARTS == tuple(round(2 + i * 182 / 31) for i in range(32))
    assert fit.P["training"]["starts"] == {
        "state_delta": [0, 483], "phase_acceleration": [1, 483], "history3_delta": [2, 483]}
    models, hashes, counts = fit.initialized_models(123)
    assert counts == {"state_delta": 59810, "phase_acceleration": 59938,
                      "history3_delta": 68514}
    assert len(set(hashes.values())) == 3
    common_hashes = {}
    for name in ("token_encoder", "cross_attention", "head"):
        values = {arm: fit.state_hash(getattr(model, name).state_dict())
                  for arm, model in models.items()}
        assert len(set(values.values())) == 1
        common_hashes[name] = values["state_delta"]
    train, stats, receipt = fit.data.load_training_cache()
    assert len(train) == 120 and receipt["status"] == "completed"
    assert all(row["z"].shape == (500, 2) for row in train)
    for arm in fit.P["arms"]:
        starts = fit.P["training"]["starts"][arm]
        assert (starts[1] - starts[0] + 1) * 120 == \
            fit.P["training"]["examples_per_epoch"][arm]
        first = fit.make_state(train, [(0, starts[0])], arm)
        expected = {"state_delta": (1, 2), "phase_acceleration": (1, 2, 2),
                    "history3_delta": (1, 3, 2)}[arm]
        assert tuple(first.shape) == expected
    # One actual H16 full-backpropagation batch per arm, spanning both sources
    # and the earliest/last feasible training starts.
    backward = {}
    for arm, model in models.items():
        first, last = fit.P["training"]["starts"][arm]
        pairs = [(i, first if i % 2 == 0 else last) for i in range(32)] + \
                [(i + 60, last if i % 2 == 0 else first) for i in range(32)]
        model.zero_grad(set_to_none=True)
        one, h16 = fit.losses(model, train, pairs, arm, stats)
        assert torch.isfinite(one) and torch.isfinite(h16)
        h16.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                                         error_if_nonfinite=True))
        assert grad_norm > 0
        backward[arm] = {"one_step": float(one.detach()), "h16": float(h16.detach()),
                         "grad_norm_before_clipping": grad_norm}
        model.zero_grad(set_to_none=True)
    # The rollouts receive only their observed prefix, even when cached future z is poisoned.
    synthetic = {"source": "node_mixed", "trajectory_id": 60,
                 "z": torch.randn(201, 2) * .01, "context": torch.zeros(16),
                 "record": {"h0": torch.randn(12, 16)}}
    for arm, model in models.items():
        prefix = fit.P["observed_frames"][arm]
        original = fit.rollout(model, [synthetic], arm, stats)[0]
        poisoned = dict(synthetic)
        poisoned["z"] = synthetic["z"].clone()
        poisoned["z"][prefix:] = float("nan")
        alternate = fit.rollout(model, [poisoned], arm, stats)[0]
        assert torch.equal(original, alternate), f"Future latent leaked into {arm}"
        assert torch.equal(original[:prefix], synthetic["z"][:prefix])
    class ZeroAcceleration:
        def __call__(self, phase, encoded, mask):
            return -stats["acceleration_mean"].expand(phase.shape[0], -1) / \
                   stats["acceleration_std"]
    phase = torch.tensor([[[1., 2.], [1.3, 1.8]]])
    following, shifted = fit.step(ZeroAcceleration(), "phase_acceleration", phase,
        torch.zeros(1, 16), torch.zeros(1, 2, 64), torch.zeros(1, 2, dtype=torch.bool), stats)
    assert torch.allclose(following, torch.tensor([[1.6, 1.6]]), atol=1e-6)
    assert torch.equal(shifted[:, 0], phase[:, 1])
    result = {"status": "passed", "checks": ["training_cache", "all_start_counts",
        "shared_initialization", "real_h16_backward", "future_z_poisoning",
        "zero_acceleration_constant_velocity"],
        "initial_model_hashes": hashes, "common_module_hashes": common_hashes,
        "parameter_counts": counts, "backward": backward,
        "pinned_source_sha256": {name: fit.sha((ROOT / "src/lss/dynamics/history_ablation.py")
            if name == "history_ablation.py" else
            (ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1/history_graph_propagator.py")
            if name == "history_graph_propagator.py" else HERE / name)
            for name in fit.P["source_sha256"]},
        "protocol_sha256": fit.sha(HERE / "protocol.json"),
        "fit_sha256": fit.sha(HERE / "fit_ablation.py"),
        "checks_sha256": fit.sha(HERE / "checks.py")}
    fit.dump(HERE / "check_receipt.json", result)
    print(json.dumps({"status": "passed", "parameter_counts": counts}))


if __name__ == "__main__":
    main()
