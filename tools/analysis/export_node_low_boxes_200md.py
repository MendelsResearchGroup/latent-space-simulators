"""Export the actual frame-0..20 boxes for the notebook-03 node readout."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/narrative03_200md/node_rotated_readout"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest_path = BASE / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["datasets"]["node_low"]["records"]
    rows, inputs = [], []
    for network in range(40, 120):
        record = records[network]
        path = Path(record["trajectory_path"])
        digest = sha256(path)
        assert digest == record["trajectory_sha256"]
        trajectory = torch.load(path, map_location="cpu", weights_only=False)
        assert int(trajectory[0].source_index) == network
        for frame, graph in enumerate(trajectory[:21]):
            assert int(graph.time) == 200 * frame
            lx = float(graph.box.x2 - graph.box.x1)
            ly = float(graph.box.y2 - graph.box.y1)
            assert np.isfinite([lx, ly]).all() and min(lx, ly) > 0
            rows.append((network, frame, lx, ly))
        inputs.append({"trajectory_id": network, "path": str(path), "sha256": digest})
    boxes = pd.DataFrame(rows, columns=["trajectory_id", "frame", "Lx", "Ly"])
    assert len(boxes) == 80 * 21
    OUT.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(OUT / "box_lengths.csv", index=False)
    provenance = {
        "definition": "Actual stored simulation box: Lx=x2-x1 and Ly=y2-y1",
        "source": "node_low",
        "trajectory_ids": [40, 119],
        "frames": [0, 20],
        "cadence_md": 200,
        "inputs": inputs,
        "manifest_sha256": sha256(manifest_path),
        "exporter_sha256": sha256(Path(__file__)),
    }
    (OUT / "box_lengths_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(boxes)} rows for {boxes.trajectory_id.nunique()} networks")


if __name__ == "__main__":
    main()
