"""Collect source-wise validation evidence at frozen v2 selections."""
from __future__ import annotations

import json
from pathlib import Path

from hpc.experiments.paper_prop_gradient_balance_v1.run_v2 import sha, dump
from hpc.experiments.paper_prop_source_balance_v2 import run as V


def main():
    rows = []
    for seed in V.P["seeds"]:
        for arm in V.P["arms"]:
            folder = V.OUT / f"{arm}_s{seed}"
            selected_path = folder / "selected_frozen.json"
            frozen = json.loads(selected_path.read_text())
            history_path = folder / "validation_history.json"
            history = json.loads(history_path.read_text())
            for selector, spec in frozen["selected"].items():
                matches = [item for item in history if item["epoch"] == spec["epoch"]]
                if len(matches) != 1 or matches[0]["scores"][selector] != spec["score"]:
                    raise ValueError(f"Selection does not match validation: {folder}/{selector}")
                item = matches[0]
                rows.append({"arm": arm, "seed": seed, "selector": selector,
                             "epoch": spec["epoch"], "selected_score": spec["score"],
                             "h200_source_r2": item["h200_source_scores"],
                             "h200_valid": item["h200_valid"],
                             "h200_true_valid": item["h200_true_valid"],
                             "h200_total": item["h200_total"],
                             "selected_frozen_sha256": sha(selected_path),
                             "validation_history_sha256": sha(history_path),
                             "checkpoint_sha256": spec["checkpoint_sha256"]})
    dump(V.OUT / "validation_selected_sourcewise_v1.json", {
        "status": "completed", "split": "old0.01–6K validation IDs 60–99 per source",
        "horizon": 200, "response_informed_validation_selection": True,
        "rows": rows})


if __name__ == "__main__":
    main()
