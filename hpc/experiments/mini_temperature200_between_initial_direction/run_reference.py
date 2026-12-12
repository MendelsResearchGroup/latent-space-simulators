"""Run the two frozen unchanged originals using the previous acquisition runner."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import sys
import time

from common import ACQUISITION, EARLY, OUT, PRIOR, declared_protocol, dump, sha

sys.path.insert(0, str(EARLY / "code_snapshot/src"))
spec = importlib.util.spec_from_file_location(
    "prior_original_reference_runner", PRIOR / "reference_acquisition/code_snapshot/run_reference.py")
previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)
previous.OUT = ACQUISITION


def preflight() -> dict:
    parent = declared_protocol()
    path = ACQUISITION / "protocol.json"
    protocol = json.loads(path.read_text())
    manifest = json.loads((ACQUISITION / "source_manifest.json").read_text())
    if protocol["status"] != "frozen_before_original_reference_acquisition" or \
       protocol["parent_protocol_sha256"] != sha(OUT / "protocol.json") or \
       protocol["network_ids"] != [89, 118] or protocol["expected_frames"] != 101 or \
       protocol["dump_every_md_steps"] != 200 or \
       protocol["resources"] != parent["resources"]["reference"] or \
       manifest["parent_protocol_sha256"] != sha(OUT / "protocol.json") or \
       manifest["protocol_sha256"] != sha(path):
        raise ValueError("Original reference acquisition freeze changed")
    deps = protocol["dependencies"]
    checks = {
        "prior_script_recipe_sha256": EARLY / "code_snapshot/prepare.py",
        "prior_physical_runner_sha256": EARLY / "code_snapshot/run.py",
        "prior_original_reference_runner_sha256": previous.__file__,
        "prior_physical_helper_sha256": EARLY / "code_snapshot/run_physical.py",
    }
    for name, source in checks.items():
        if sha(source) != deps[name]:
            raise ValueError(f"Frozen acquisition dependency changed: {name}")
    for row in manifest["files"]:
        if sha(ACQUISITION / manifest["snapshot_root"] / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen acquisition source changed: {row['path']}")
    for index in (89, 118):
        network = protocol["networks"][str(index)]
        if network["trajectory_id"] != index or network["thermal_seed"] != 904298 + index:
            raise ValueError("Original identity/seed changed")
        for name in ("original_network", "original_script", "cached_trajectory",
                     "frozen_network", "frozen_script"):
            entry = network[name]
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Frozen acquisition input changed: {index}/{name}")
    if (ACQUISITION / "networks").exists() or (ACQUISITION / "run_batch.json").exists():
        raise FileExistsError("Original reference acquisition already started")
    return protocol


def main() -> None:
    protocol = preflight()
    (ACQUISITION / "networks").mkdir()
    dump(ACQUISITION / "run_batch.json", {
        "job_id": os.environ.get("PBS_JOBID"), "started_at_unix": time.time(),
        "parent_protocol_sha256": sha(OUT / "protocol.json"),
        "protocol_sha256": sha(ACQUISITION / "protocol.json"),
        "source_manifest_sha256": sha(ACQUISITION / "source_manifest.json"),
        "runner_sha256": sha(__file__), "planned_network_ids": [89, 118],
        "workers": 2,
    })
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(previous.run_one, index, protocol): index for index in (89, 118)}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"original {result['trajectory_id']} {result['status']}", flush=True)
    dump(ACQUISITION / "run_complete.json", {
        "job_id": os.environ.get("PBS_JOBID"), "status": "completed",
        "originals_total": 2, "originals_valid": sum(bool(row["valid"]) for row in results),
        "originals_invalid": sum(not bool(row["valid"]) for row in results),
        "results": sorted(results, key=lambda row: row["trajectory_id"]),
        "finished_at_unix": time.time(),
    })


if __name__ == "__main__":
    main()
