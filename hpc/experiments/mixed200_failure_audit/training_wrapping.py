"""Read-only fractional-coordinate wrap audit for the frozen training split."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_failure_audit/data_integrity"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest_path = OLD / "raw_data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = []
    for source in ("node_mixed", "stiffness_mixed"):
        records = manifest["datasets"][source]["records"]
        for trajectory_id in range(60):
            record = records[trajectory_id]
            frames = torch.load(record["trajectory_path"], map_location="cpu", weights_only=False)[:500]
            if len(frames) != 500:
                raise ValueError(f"{source}/{trajectory_id}: fewer than 500 frames")
            xy = np.stack([frame.x[:, :2].numpy() for frame in frames]).astype(float)
            bounds = np.array([[frame.box.x1, frame.box.x2, frame.box.y1, frame.box.y2]
                               for frame in frames], dtype=float)
            widths = bounds[:, [1, 3]] - bounds[:, [0, 2]]
            fractional = (xy - bounds[:, None, [0, 2]]) / widths[:, None, :]
            jumps = np.abs(np.diff(fractional, axis=0)) > .5
            # Differences 0->1,...,199->200 versus 200->201,...,498->499.
            early = jumps[:200]
            late = jumps[200:]
            rows.append({"source": source, "trajectory_id": trajectory_id,
                         "temperature_K": record["temperature_K"],
                         "node_count": xy.shape[1],
                         "early_x_jumps": int(early[:, :, 0].sum()),
                         "early_y_jumps": int(early[:, :, 1].sum()),
                         "late_x_jumps": int(late[:, :, 0].sum()),
                         "late_y_jumps": int(late[:, :, 1].sum()),
                         "prefix_x_jumps": int(jumps[:2, :, 0].sum()),
                         "prefix_y_jumps": int(jumps[:2, :, 1].sum()),
                         "nodes_with_any_jump": int(jumps.any(axis=(0, 2)).sum()),
                         "min_fractional_coordinate": float(fractional.min()),
                         "max_fractional_coordinate": float(fractional.max())})
    table = pd.DataFrame(rows)
    if len(table) != 120:
        raise ValueError("Training split is not 120 trajectories")
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "training_wrapping_audit.csv"
    table.to_csv(csv_path, index=False)
    by_source_temperature = {}
    for (source, temperature), group in table.groupby(["source", "temperature_K"]):
        by_source_temperature[f"{source}/T{temperature:g}"] = {
            "networks": int(len(group)),
            "networks_with_any_jump": int(((group.early_x_jumps + group.early_y_jumps +
                                             group.late_x_jumps + group.late_y_jumps) > 0).sum()),
            "networks_with_early_jump": int(((group.early_x_jumps + group.early_y_jumps) > 0).sum()),
            "networks_with_late_jump": int(((group.late_x_jumps + group.late_y_jumps) > 0).sum()),
            "early_x_jumps": int(group.early_x_jumps.sum()),
            "early_y_jumps": int(group.early_y_jumps.sum()),
            "late_x_jumps": int(group.late_x_jumps.sum()),
            "late_y_jumps": int(group.late_y_jumps.sum()),
            "prefix_x_jumps": int(group.prefix_x_jumps.sum()),
            "prefix_y_jumps": int(group.prefix_y_jumps.sum()),
            "nodes_with_any_jump_summed_over_networks": int(group.nodes_with_any_jump.sum()),
            "nodes_total_summed_over_networks": int(group.node_count.sum()),
        }
    receipt = {"scope": "train_IDs0_59_each_source_first500frames_only",
               "method": "successive per-frame fractional coordinates (x-xlo)/Lx, (y-ylo)/Ly; absolute difference >0.5",
               "early_transitions": "0_to_1_through_199_to_200",
               "late_transitions": "200_to_201_through_498_to_499",
               "summary_by_source_temperature": by_source_temperature,
               "manifest_sha256": sha(manifest_path),
               "csv_sha256": sha(csv_path), "audit_code_sha256": sha(Path(__file__))}
    receipt_path = OUT / "training_wrapping_audit_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(by_source_temperature, indent=2))


if __name__ == "__main__":
    main()
