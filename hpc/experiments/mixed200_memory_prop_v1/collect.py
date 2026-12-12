"""Audit and collect frozen validation rows; never open test data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_memory_prop_v1"
P = json.loads((Path(__file__).parent / "protocol.json").read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_selected(rows, model_name, folder):
    frozen = json.loads((folder / "selected_frozen.json").read_text())
    if frozen["test_response_used"]:
        raise ValueError("test response used")
    checkpoint = folder / "best_response.pt"
    if sha(checkpoint) != frozen["selected_checkpoint_sha256"]:
        raise ValueError("selected checkpoint hash mismatch")
    epoch = frozen["selected_epoch"]
    summary = folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv"
    history = json.loads((folder / "validation_history.json").read_text())
    check = next(x for x in history if x["epoch"] == epoch)
    if sha(summary) != check["summary_sha256"]:
        raise ValueError("selected validation summary hash mismatch")
    for _, row in pd.read_csv(summary).iterrows():
        rows.append({"model": model_name, "seed": 123, **row.to_dict()})
    return sha(checkpoint)


def main():
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    ae = OLD / "validation_ae_source_horizon_summary.csv"
    if sha(ae) != receipt["validation_ae_summary_sha256"]:
        raise ValueError("frozen AE validation summary changed")
    rows = [{"model": "ae_reconstruction", "seed": 123, **row.to_dict()}
            for _, row in pd.read_csv(ae).iterrows()]
    hashes = {"frozen_delta_k16_s123": append_selected(rows, "frozen_delta_k16",
                  OLD / "history_mean_s123")}
    if hashes["frozen_delta_k16_s123"] != P["warm_checkpoint_sha256"]:
        raise ValueError("warm baseline checkpoint changed")
    failures = []
    for arm in P["arms"]:
        folder = OUT / f"{arm}_s123"
        if (folder / "selected_frozen.json").exists():
            hashes[f"{arm}_s123"] = append_selected(rows, arm, folder)
        else:
            completed_path = folder / "fit_completed.json"
            completed = json.loads(completed_path.read_text())
            if completed["status"] != "selection_failure":
                raise ValueError("missing selected checkpoint for nonfailed fit")
            failures.append({"arm": arm, "status": "selection_failure",
                             "fit_completed_sha256": sha(completed_path)})
    table = pd.DataFrame(rows).sort_values(["model", "source", "horizon"])
    table.to_csv(OUT / "validation_source_horizon.csv", index=False)
    (OUT / "validation_collected.json").write_text(json.dumps({
        "status": "completed", "split": "validation_ids_60_99_per_source",
        "selected_checkpoint_sha256": hashes, "selection_failures": failures,
        "ae_summary_sha256": sha(ae),
        "source_horizon_sha256": sha(OUT / "validation_source_horizon.csv"),
        "final_test_used": False}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
