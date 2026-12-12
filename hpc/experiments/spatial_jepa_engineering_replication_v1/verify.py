"""Verify every frozen continuation design with paired native thermal replays."""
from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import resource
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

from hpc.experiments.spatial_jepa_engineering_replication_v1 import run as RUN
from hpc.experiments.spatial_jepa_engineering_v1 import verify_v3 as V1

CODE, ROOT, OUT, P = RUN.CODE, RUN.ROOT, RUN.OUT, RUN.P
V1.CODE, V1.OUT, V1.P = CODE, OUT, P
V1.FREEZE = OUT / "global_freeze.json"
V1.OPT_JOB = ROOT / "notebooks/results/remote_jobs/spatial_jepa_engineering_replication_v1_optimize"


def freeze_gate():
    print("Waiting for global design freeze", flush=True)
    while not V1.FREEZE.exists():
        completed = V1.OPT_JOB / "completed.json"
        if completed.exists():
            raise RuntimeError(f"Optimizer exited without freeze: {completed.read_text()}")
        time.sleep(60)
    frozen = json.loads(V1.FREEZE.read_text())
    V1.checked(OUT / "frozen_protocol.json", frozen["frozen_protocol_sha256"])
    imported = ROOT / "hpc/experiments/spatial_jepa_engineering_v1"
    for name, digest in frozen["code_sha256"].items():
        file = imported / name.removeprefix("frozen_v1_") if name.startswith("frozen_v1_") else CODE / name
        V1.checked(file, digest)
    V1.checked(Path(P["physics"]["lammps"]), P["physics"]["lammps_sha256"])
    designs = frozen["designs"]
    keys = {(d["source"], d["id"], d["arm"], d.get("direction")) for d in designs}
    expected = {(source, ident, "original", None) for source, ident in product(P["sources"], P["ids"])}
    expected.update(product(P["sources"], P["ids"], P["models"], P["optimizer"]["directions"]))
    if len(designs) != 50 or keys != expected:
        raise ValueError("Unexpected frozen design identities")
    for design in designs:
        if design["status"] == "frozen":
            V1.checked(OUT / design["network"], design["network_sha256"])
            if [e["seed"] for e in design["scripts"]] != [base+1+design["id"] for base in P["physics"]["thermal_seed_bases"]]:
                raise ValueError("Seed matrix differs")
            for entry in design["scripts"]:
                V1.checked(OUT / entry["path"], entry["sha256"])
    return designs


def summarize(rows, designs):
    originals = {(r["source"], r["id"], r["seed"]): r for r in rows if r["arm"] == "original"}
    for row in rows:
        if row["arm"] == "original":
            continue
        original = originals[row["source"], row["id"], row["seed"]]
        row["paired_valid"] = bool(row["valid"] and original["valid"])
        row["original_p"] = original.get("measured_p")
        row["delta_p"] = row["measured_p"]-original["measured_p"] if row["paired_valid"] else None
        row["direction_hit"] = bool(row["paired_valid"] and (1 if row["direction"] == "raise" else -1)*row["delta_p"] > 0)
        row["new_negative"] = bool(row["paired_valid"] and original["measured_p"] >= 0 and row["measured_p"] < 0)
    per_design = []
    for design in designs:
        matches = [r for r in rows if r["condition"] == design["condition"]]
        valid = [r for r in matches if r["valid"]]
        pairs = [r for r in matches if r.get("paired_valid")]
        per_design.append({"source": design["source"], "id": design["id"], "arm": design["arm"],
                           "direction": design.get("direction"), "status": design["status"],
                           "temperature_K": design["temperature_K"], "valid": len(valid),
                           "paired_valid": len(pairs), "total": len(matches),
                           "thermal_p": V1.mean_sd([r["measured_p"] for r in valid]),
                           "thermal_delta_p": V1.mean_sd([r["delta_p"] for r in pairs]),
                           "direction_hits": sum(r["direction_hit"] for r in pairs),
                           "new_negative_realizations": sum(r["new_negative"] for r in pairs)})
    source_summary = []
    for source, arm, direction in product(P["sources"], P["models"], P["optimizer"]["directions"]):
        matches = [r for r in rows if (r["source"], r["arm"], r.get("direction")) == (source, arm, direction)]
        valid = [r for r in matches if r["paired_valid"]]
        networks = [r for r in per_design if (r["source"], r["arm"], r["direction"]) == (source, arm, direction)]
        complete = [r for r in networks if r["paired_valid"] == 3]
        source_summary.append({"source": source, "arm": arm, "direction": direction,
                               "valid_pairs": len(valid), "total_pairs": len(matches),
                               "valid_networks": len(complete), "total_networks": len(networks),
                               "thermal_network_hits": sum((1 if direction == "raise" else -1)*r["thermal_delta_p"]["mean"] > 0 for r in complete),
                               "new_negative_networks": sum(r["thermal_p"]["mean"] < 0 and
                                   np.mean([originals[source, r["id"], base+1+r["id"]]["measured_p"]
                                            for base in P["physics"]["thermal_seed_bases"]]) >= 0 for r in complete),
                               "thermal_mean_delta_p": V1.mean_sd([r["thermal_delta_p"]["mean"] for r in complete]),
                               "direction_hits": sum(r["direction_hit"] for r in valid),
                               "new_negative_realizations": sum(r["new_negative"] for r in valid)})
    return {"per_design": per_design, "source_summary": source_summary}


def main():
    designs = freeze_gate()
    started = time.monotonic()
    freeze_sha = V1.sha(V1.FREEZE)
    (OUT / "physics").mkdir(exist_ok=False)
    jobs = [(d, base+1+d["id"], next((e for e in d.get("scripts", []) if e["seed"] == base+1+d["id"]), None))
            for d in designs for base in P["physics"]["thermal_seed_bases"]]
    if len(jobs) != 150:
        raise ValueError("Wrong verification condition count")
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=P["physics"]["workers"]) as pool:
        futures = [pool.submit(V1.replay, d, seed, entry, freeze_sha) for d, seed, entry in jobs]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["condition"], row["seed"], row["valid"], row.get("reason"), flush=True)
    rows.sort(key=lambda r: (r["condition"], r["seed"]))
    summary = summarize(rows, designs)
    V1.dump(OUT / "condition_results.json", rows)
    V1.dump(OUT / "completed.json", {**summary, "valid": sum(r["valid"] for r in rows), "total": len(rows),
                                     "frozen_designs_sha256": freeze_sha,
                                     "conditions_sha256": V1.sha(OUT / "condition_results.json"),
                                     "host": platform.node(), "environment": sys.executable, "pid": os.getpid(),
                                     "elapsed_seconds": time.monotonic()-started,
                                     "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})


if __name__ == "__main__":
    main()
