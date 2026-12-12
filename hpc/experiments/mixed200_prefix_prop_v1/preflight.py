"""Bounded recipe checks for the 200/300-frame attention study; no fitting."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

import run as N


def tensor_digest(stats: dict) -> str:
    digest = hashlib.sha256()
    for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"):
        value = stats[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    N.verify_inputs()
    train = torch.load(N.ROOT / N.P["reference_training_cache"], map_location="cpu", weights_only=False)
    old = torch.load(N.ROOT / N.P["reference_statistics_cache"], map_location="cpu", weights_only=False)
    stats500 = N.prefix_statistics(train, 500)
    assert set(stats500) == set(old)
    assert all(torch.equal(stats500[k], old[k]) for k in
               ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"))
    assert all(stats500[k] == old[k] for k in ("fit_networks", "z_frames", "dz_target_frames"))
    checks = {}
    for length in N.P["prefix_lengths"]:
        stats = N.prefix_statistics(train, length)
        first = train[0]
        poisoned = [{**r, "z": r["z"].clone()} for r in train]
        for record in poisoned:
            record["z"][length:] = float("nan")
        poisoned_stats = N.prefix_statistics(poisoned, length)
        assert all(torch.equal(stats[k], poisoned_stats[k]) for k in
                   ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"))
        clipped = [{**r, "z": r["z"][:length]} for r in poisoned]
        batch = N.R.make_batch(clipped, [(0, length - 17)], attention=True, train=True)
        assert torch.equal(batch[1][0, -1], first["z"][length - 1])
        assert bool(torch.isfinite(batch[0]).all() and torch.isfinite(batch[1]).all())
        assert all(not torch.equal(stats[key], stats500[key]) for key in
                   ("z_mean", "z_std", "dz_mean", "dz_std"))
        checks[str(length)] = {
            "stats_tensor_sha256": tensor_digest(stats),
            "training_windows": 120 * (length - 18),
            "last_training_start": length - 17,
            "last_target_frame": length - 1,
            "z_samples": 120 * (length - 1),
            "dz_samples": 120 * (length - 2),
            "future_frame_poison_invariance": True,
        }
    initial = {}
    for seed in N.P["seeds"]:
        N.R.seed_everything(seed)
        model = N.R.RollingHistoryGraphPropagator(attention=True)
        initial[str(seed)] = N.R.state_hash(model.state_dict())
        assert initial[str(seed)] == N.P["reference_initial_state_sha256"][str(seed)]
        assert sum(parameter.numel() for parameter in model.parameters()) == 68514
    receipt = {
        "status": "passed_no_training_or_physical_evaluation",
        "reference_500_statistics_exact_tensor_parity": True,
        "reference_500_stats_tensor_sha256": tensor_digest(stats500),
        "prefix_checks": checks,
        "initial_state_sha256": initial,
        "protocol_sha256": N.R.M.sha(N.CODE / "protocol.json"),
        "run_source_sha256": N.R.M.sha(N.CODE / "run.py"),
        "preflight_source_sha256": N.R.M.sha(Path(__file__)),
        "reference_manifest_sha256": N.P["reference_code_manifest_sha256"],
        "training_cache_sha256": N.P["reference_training_cache_sha256"],
        "final_test_used": False,
    }
    N.OUT.mkdir(parents=True, exist_ok=True)
    N.R.M.dump(N.OUT / "preflight_receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
