"""Training-only, no-update timing probe for frozen graph neighbor rollouts."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
GRAPH = ROOT / "notebooks/results/mixed200_graph_context_v1"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
CODE = GRAPH / "code_v1"
OUT = GRAPH / "runtime_audit_v1"
PROTOCOL = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs() -> dict:
    got = {}
    for label, item in PROTOCOL["inputs"].items():
        path = ROOT / item["path"]
        got[label] = sha(path)
        if got[label] != item["sha256"]:
            raise ValueError(f"Changed frozen input: {label}")
    for seed in (123, 456):
        history = json.loads((GRAPH / f"neighbor_mp_s{seed}/validation_history.json").read_text())
        entry = next(row for row in history if row["epoch"] == 6)
        if entry["checkpoint_sha256"] != PROTOCOL["checkpoints"][str(seed)]["sha256"]:
            raise ValueError(f"Epoch-6 history mismatch: {seed}")
    return got


def main() -> None:
    spec = importlib.util.spec_from_file_location("frozen_graph_runtime_fit", CODE / "fit.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load frozen graph fit helper")
    frozen_fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen_fit)

    if Path(frozen_fit.__file__).resolve() != CODE / "fit.py":
        raise ValueError("Wrong frozen graph fit helper")
    hashes = verify_inputs()
    train = torch.load(OLD / "cache/training.pt", map_location="cpu", weights_only=False)
    stats = torch.load(OLD / "cache/statistics.pt", map_location="cpu", weights_only=False)
    graphs = torch.load(GRAPH / "graph_cache/training.pt", map_location="cpu", weights_only=False)
    if len(train) != 120 or len(graphs) != 120 or any(item["z"].shape[0] != 500 for item in train):
        raise ValueError("Training cache cohort or frame count changed")
    identities = [(item["source"], int(item["trajectory_id"])) for item in train]
    if identities != [(item["source"], int(item["trajectory_id"])) for item in graphs]:
        raise ValueError("Graph/training ordering mismatch")
    expected = [(source, index) for source in ("node_mixed", "stiffness_mixed") for index in range(60)]
    if sorted(identities) != sorted(expected):
        raise ValueError("Training IDs/sources changed")
    examples = [(identities.index((source, index)), 2)
                for source in ("node_mixed", "stiffness_mixed") for index in range(8)]
    data = frozen_fit.make_batch(train, graphs, examples, 64, train=True)
    results = []
    parameter_hashes = {}
    try:
        for seed in (123, 456):
            checkpoint = torch.load(ROOT / PROTOCOL["checkpoints"][str(seed)]["path"],
                                    map_location="cpu", weights_only=False)
            for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std"):
                if not torch.equal(stats[key], checkpoint["stats"][key]):
                    raise ValueError(f"Frozen stats mismatch {seed}/{key}")
            master = frozen_fit.GraphContextPropagator("neighbor_mp")
            master.load_state_dict(checkpoint["model_state_dict"], strict=True)
            master.eval().requires_grad_(False)
            initial_hash = frozen_fit.baseline.state_hash(master.state_dict())
            parameter_hashes[str(seed)] = {"before": initial_hash}
            reference = None
            for threads, flush in ((6, False), (6, True), (1, False), (1, True)):
                torch.set_num_threads(threads)
                if not torch.set_flush_denormal(flush):
                    raise RuntimeError("CPU flush-denormal control unavailable")
                model = copy.deepcopy(master)
                batch = copy.deepcopy(data)
                before = frozen_fit.baseline.state_hash(model.state_dict())
                with torch.no_grad():
                    _ = frozen_fit.unroll(model, batch, stats, 64, truncated=False)
                    started = time.perf_counter()
                    output = frozen_fit.unroll(model, batch, stats, 64, truncated=False)
                    seconds = time.perf_counter() - started
                after = frozen_fit.baseline.state_hash(model.state_dict())
                if before != after or before != initial_hash:
                    raise ValueError("Model parameters changed during timing")
                if not torch.isfinite(output).all():
                    raise ValueError("Nonfinite rollout output")
                if reference is None:
                    reference = output.clone()
                difference = (output - reference).abs().max().item()
                tiny = torch.finfo(output.dtype).tiny
                subnormals = int(((output != 0) & (output.abs() < tiny)).sum().item())
                results.append({"seed": seed, "threads": threads, "flush_denormal": flush,
                                "timed_forward_seconds": seconds,
                                "max_abs_difference_vs_threads6_flushfalse": difference,
                                "output_shape": list(output.shape), "output_dtype": str(output.dtype),
                                "finite": True, "output_subnormal_count": subnormals,
                                "model_state_sha256": after})
            parameter_hashes[str(seed)]["after"] = frozen_fit.baseline.state_hash(master.state_dict())
            if parameter_hashes[str(seed)]["after"] != initial_hash:
                raise ValueError("Master model changed")
    finally:
        torch.set_flush_denormal(False)
    receipt = {"status": "completed_no_training", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
               "job_id": os.environ.get("PBS_JOBID"), "input_sha256": hashes,
               "runtime_code_manifest_sha256": sha(OUT / "code_v1/manifest.json"),
               "graph_code_manifest_sha256": sha(CODE / "manifest.json"),
               "batch_identities": [{"source": identities[i][0], "trajectory_id": identities[i][1],
                                     "start": t} for i, t in examples],
               "rollout_steps": 64, "warmup_forwards_per_setting": 1,
               "timed_forwards_per_setting": 1, "no_grad": True,
               "training_or_optimizer_step": False, "validation_or_test_tensors_read": False,
               "parameter_hashes": parameter_hashes, "conditions": results}
    target = OUT / "receipt.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("COMPLETED", target, flush=True)


if __name__ == "__main__":
    main()
