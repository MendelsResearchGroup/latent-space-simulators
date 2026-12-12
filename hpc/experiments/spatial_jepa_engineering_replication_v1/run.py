"""Frozen v1 JEPA-only continuation, with source-native temperatures."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.spatial_jepa_engineering_v1 import run_v3 as V1

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
OUT = ROOT / "notebooks/results/spatial_jepa_engineering_replication_v1"
P = json.loads((CODE / "protocol.json").read_text())
V1.CODE, V1.OUT, V1.P, V1.Q = CODE, OUT, P, P["optimizer"]
_read_case = V1.read_case


def read_case(source, ident):
    trajectory = V1.V.J.source_dir(source) / f"network_{ident:05d}.pt"
    raw = torch.load(trajectory, map_location="cpu", weights_only=False)[0]
    temperature = float(raw.temperature_K)
    script = trajectory.parent.parent / "runs" / trajectory.stem / "in.compression"
    contents = script.read_text()
    match = re.findall(r"^fix thermostat all langevin\s+(\S+)\s+(\S+)\s+", contents, re.M)
    if len(match) != 1 or tuple(map(float, match[0])) != (temperature, temperature):
        raise ValueError(f"Native temperature disagrees with trajectory metadata: {source}/{ident}")
    # The frozen reader uses a five-entry positional table. Resolve it from
    # this case's own metadata before invoking its exact geometry/data checks.
    P["physics"]["temperature_assignments_K"] = [temperature] * len(P["ids"])
    case = _read_case(source, ident)
    case["temperature_source"] = "trajectory frame 0 and native Langevin input"
    return case


V1.read_case = read_case


def main(action):
    started = time.monotonic()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    R, models = V1.load_models()
    imported = ROOT / "hpc/experiments/spatial_jepa_engineering_v1"
    code = {"protocol.json": V1.sha(CODE / "protocol.json"),
            "run.py": V1.sha(CODE / "run.py"),
            "verify.py": V1.sha(CODE / "verify.py"),
            "frozen_v1_run_v3.py": V1.sha(imported / "run_v3.py"),
            "frozen_v1_verify_v3.py": V1.sha(imported / "verify_v3.py")}
    if action == "check":
        checks = V1.compatibility(R, models)
        V1.dump(OUT / "compatibility.json", {"code_sha256": code, "checks": checks,
                                                "elapsed_seconds": time.monotonic() - started})
        return
    receipt = OUT / "compatibility.json"
    checks = json.loads(receipt.read_text())
    if checks["code_sha256"] != code:
        raise ValueError("Compatibility code hashes differ")
    device = torch.device("cuda")
    V1.checked(Path(P["physics"]["lammps"]), P["physics"]["lammps_sha256"])
    inputs = {(source, ident): read_case(source, ident) for source in P["sources"] for ident in P["ids"]}
    resolved = {"code_sha256": code, "models": P["models"], "compatibility_sha256": V1.sha(receipt),
                "host": platform.node(), "environment": sys.executable, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(device), "pid": os.getpid(),
                "gpu_compatibility": V1.gpu_compatibility(R, models, inputs, checks, device),
                "source_sha256": {f"{s}_{i}": case["input_sha256"] for (s, i), case in inputs.items()},
                "temperature_K": {f"{s}_{i}": case["temperature_K"] for (s, i), case in inputs.items()}}
    V1.dump(OUT / "frozen_protocol.json", resolved)
    rows = []
    for (source, ident), case in inputs.items():
        tick = time.monotonic()
        chunk = V1.optimize_case(R, models, case, device)
        rows.extend(chunk)
        V1.dump(OUT / f"stage_{source}_{ident:05d}.json", chunk)
        print("FROZEN", source, ident, len(rows), f"seconds={time.monotonic()-tick:.1f}", flush=True)
    if len(rows) != P["final_designs"] or len({r["condition"] for r in rows}) != len(rows):
        raise ValueError("Incomplete global freeze")
    V1.dump(OUT / "global_freeze.json", {"code_sha256": code, "designs": rows,
                                         "frozen_protocol_sha256": V1.sha(OUT / "frozen_protocol.json"),
                                         "elapsed_seconds": time.monotonic() - started,
                                         "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                                         "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "optimize"))
    with torch.backends.cudnn.flags(enabled=False):
        main(parser.parse_args().action)
