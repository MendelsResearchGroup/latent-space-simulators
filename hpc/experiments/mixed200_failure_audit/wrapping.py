"""Read-only check of coordinate wrapping in all validation trajectories."""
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
IDS = range(60, 100)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((OLD / "raw_data_manifest.json").read_text())
    output = []
    for source in ("node_mixed", "stiffness_mixed"):
        records = manifest["datasets"][source]["records"]
        for trajectory_id in IDS:
            record = records[trajectory_id]
            frames = torch.load(record["trajectory_path"], map_location="cpu", weights_only=False)[:201]
            xy = np.stack([frame.x[:, :2].numpy() for frame in frames]).astype(float)
            bounds = np.array([[frame.box.x1, frame.box.x2, frame.box.y1, frame.box.y2]
                               for frame in frames], dtype=float)
            widths = bounds[:, [1, 3]] - bounds[:, [0, 2]]
            fractional = (xy - bounds[:, None, [0, 2]]) / widths[:, None, :]
            delta = np.diff(fractional, axis=0)
            large = np.abs(delta) > .5
            # Original first-frame 10% side memberships, exactly as the physical metric.
            sides = {}
            for coordinate, low_name, high_name in ((0, "left", "right"), (1, "bottom", "top")):
                first = xy[0, :, coordinate]
                sides[low_name] = np.flatnonzero(first <= np.quantile(first, .1))
                sides[high_name] = np.flatnonzero(first >= np.quantile(first, .9))
            boundary_crossings = {name: int(large[:, indices, coordinate].sum())
                                  for name, indices, coordinate in (
                                      ("left_x", sides["left"], 0),
                                      ("right_x", sides["right"], 0),
                                      ("bottom_y", sides["bottom"], 1),
                                      ("top_y", sides["top"], 1))}
            output.append({"source": source, "trajectory_id": trajectory_id,
                           "temperature_K": record["temperature_K"],
                           "x_wrap_jumps": int(large[:, :, 0].sum()),
                           "y_wrap_jumps": int(large[:, :, 1].sum()),
                           "any_wrap_nodes": int(large.any(axis=(0, 2)).sum()),
                           "prefix_x_wrap_jumps": int(large[:2, :, 0].sum()),
                           "prefix_y_wrap_jumps": int(large[:2, :, 1].sum()),
                           "prefix_any_wrap_nodes": int(large[:2].any(axis=(0, 2)).sum()),
                           "left_x_boundary_wrap_jumps": boundary_crossings["left_x"],
                           "right_x_boundary_wrap_jumps": boundary_crossings["right_x"],
                           "bottom_y_boundary_wrap_jumps": boundary_crossings["bottom_y"],
                           "top_y_boundary_wrap_jumps": boundary_crossings["top_y"],
                           "node_count": xy.shape[1],
                           "min_fractional_coordinate": float(fractional.min()),
                           "max_fractional_coordinate": float(fractional.max())})
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(output)
    csv_path = OUT / "wrapping_audit.csv"
    table.to_csv(csv_path, index=False)
    summary = {}
    for (source, temp), group in table.groupby(["source", "temperature_K"]):
        key = f"{source}/T{temp:g}"
        summary[key] = {
            "networks": len(group),
            "networks_with_any_wrap": int(((group.x_wrap_jumps + group.y_wrap_jumps) > 0).sum()),
            "networks_with_prefix_wrap": int(((group.prefix_x_wrap_jumps + group.prefix_y_wrap_jumps) > 0).sum()),
            "x_wrap_jumps": int(group.x_wrap_jumps.sum()),
            "y_wrap_jumps": int(group.y_wrap_jumps.sum()),
            "prefix_x_wrap_jumps": int(group.prefix_x_wrap_jumps.sum()),
            "prefix_y_wrap_jumps": int(group.prefix_y_wrap_jumps.sum()),
            "fixed_boundary_x_wrap_jumps": int((group.left_x_boundary_wrap_jumps + group.right_x_boundary_wrap_jumps).sum()),
            "fixed_boundary_y_wrap_jumps": int((group.bottom_y_boundary_wrap_jumps + group.top_y_boundary_wrap_jumps).sum()),
            "nodes_with_any_wrap_summed_over_networks": int(group.any_wrap_nodes.sum()),
            "nodes_total_summed_over_networks": int(group.node_count.sum()),
        }
    receipt = {"scope": "validation_IDs60_99_first201frames_only",
               "method": "successive per-frame fractional coordinates (x-xlo)/Lx, (y-ylo)/Ly; absolute difference >0.5",
               "summary_by_source_temperature": summary,
               "csv_sha256": sha(csv_path), "audit_code_sha256": sha(Path(__file__))}
    (OUT / "wrapping_audit_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
