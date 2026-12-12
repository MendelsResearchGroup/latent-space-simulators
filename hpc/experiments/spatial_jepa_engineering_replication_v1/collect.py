"""Recover only the final JSON summary after completed, immutable native replays."""
from __future__ import annotations

import json
import platform
import sys
from itertools import product
from pathlib import Path

import numpy as np

from hpc.experiments.spatial_jepa_engineering_replication_v1 import verify as V


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [native(item) for item in value]
    return value


def main():
    out = V.OUT
    if (out / "completed.json").exists():
        raise FileExistsError(out / "completed.json")
    designs = V.freeze_gate()
    path = out / "condition_results.json"
    rows = json.loads(path.read_text())
    freeze_sha = V.V1.sha(V.V1.FREEZE)
    expected = {(d["condition"], base+1+d["id"]) for d, base in product(designs, V.P["physics"]["thermal_seed_bases"])}
    actual = {(r["condition"], r["seed"]) for r in rows}
    if len(rows) != 150 or len(actual) != 150 or actual != expected or {r["frozen_design_sha256"] for r in rows} != {freeze_sha}:
        raise ValueError("Incomplete or mismatched replay identities")
    for row in rows:
        if row["total_frames"] != 201:
            raise ValueError("Unexpected trajectory horizon")
        if row["status"] == "completed":
            directory = out / "physics" / f"{row['condition']}_seed_{row['seed']}"
            V.V1.checked(directory / "trajectory.lammpstrj", row["trajectory_sha256"])
            V.V1.checked(directory / "network.lmp", row["network_sha256"])
            V.V1.checked(directory / "in.compression", row["script_sha256"])
    summary = native(V.summarize(rows, designs))
    V.V1.dump(out / "completed.json", {**summary, "valid": sum(r["valid"] for r in rows),
                                         "total": len(rows), "frozen_designs_sha256": freeze_sha,
                                         "conditions_sha256": V.V1.sha(path),
                                         "collector_sha256": V.V1.sha(Path(__file__)),
                                         "verifier_sha256": V.V1.sha(Path(V.__file__)),
                                         "host": platform.node(), "environment": sys.executable,
                                         "note": "Versioned summary recovery after verifier JSON numpy.int64 serialization failure; no replay rerun"})
    print(f"Collected {len(rows)} saved rows; valid {sum(r['valid'] for r in rows)}/150", flush=True)


if __name__ == "__main__":
    main()
