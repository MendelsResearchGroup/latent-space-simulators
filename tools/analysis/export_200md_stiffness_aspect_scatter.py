"""Export the exact-box stiffness z0/aspect scatter used by notebook 03."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "notebooks/results/mini_temperature200_frames500"
OUTPUT = ROOT / "notebooks/results/narrative03_200md"
LATENT_PATH = RESULTS / "joint_low/test/low_temperature_latents.csv"
MANIFEST_PATH = RESULTS / "data_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


latents = pd.read_csv(LATENT_PATH).query(
    "source == 'stiffness_low' and 40 <= trajectory_id <= 119 and frame <= 20"
)
manifest = json.loads(MANIFEST_PATH.read_text())
rows = []
trajectory_hashes = {}
for network in range(40, 120):
    latent = latents.loc[latents.trajectory_id.eq(network)].sort_values("frame")
    assert latent.frame.tolist() == list(range(21))
    record = manifest["datasets"]["stiffness_low"]["records"][network]
    path = Path(record["trajectory_path"])
    digest = sha256(path)
    assert digest == record["trajectory_sha256"]
    trajectory_hashes[str(network)] = digest
    trajectory = torch.load(path, map_location="cpu", weights_only=False)
    lx = np.array([float(graph.box.x2 - graph.box.x1) for graph in trajectory[:21]])
    ly = np.array([float(graph.box.y2 - graph.box.y1) for graph in trajectory[:21]])
    dz0 = latent.z0.to_numpy() - latent.z0.iloc[0]
    log_aspect = np.log((ly / lx) / (ly[0] / lx[0]))
    for frame in range(21):
        rows.append(
            {
                "source": "stiffness_low",
                "trajectory_id": network,
                "split": "calibration" if network < 80 else "evaluation",
                "frame": frame,
                "delta_z0": dz0[frame],
                "delta_log_aspect": log_aspect[frame],
            }
        )

result = pd.DataFrame(rows)
calibration = result.loc[result.split.eq("calibration")]
coefficient = float(
    (calibration.delta_z0 * calibration.delta_log_aspect).sum()
    / np.square(calibration.delta_z0).sum()
)
result["calibration_readout"] = coefficient * result.delta_z0
evaluation = result.loc[result.split.eq("evaluation")]
sst = np.square(evaluation.delta_log_aspect - evaluation.delta_log_aspect.mean()).sum()
r2 = float(1 - np.square(evaluation.delta_log_aspect - evaluation.calibration_readout).sum() / sst)

OUTPUT.mkdir(parents=True, exist_ok=True)
csv_path = OUTPUT / "stiffness_aspect_scatter.csv"
result.to_csv(csv_path, index=False)
(OUTPUT / "stiffness_aspect_scatter_provenance.json").write_text(
    json.dumps(
        {
            "source": "stiffness_low",
            "frames": [0, 20],
            "calibration_ids": [40, 79],
            "evaluation_ids": [80, 119],
            "fit": "No-intercept pooled least squares on calibration rows only",
            "coefficient": coefficient,
            "evaluation_pooled_r2": r2,
            "valid_evaluation_networks": "40/40",
            "final_test": False,
            "latent_path": str(LATENT_PATH),
            "latent_sha256": sha256(LATENT_PATH),
            "manifest_path": str(MANIFEST_PATH),
            "manifest_sha256": sha256(MANIFEST_PATH),
            "trajectory_sha256": trajectory_hashes,
            "exporter_sha256": sha256(Path(__file__)),
        },
        indent=2,
    )
    + "\n"
)
print(f"rows={len(result)} coefficient={coefficient:.10f} evaluation_R2={r2:.6f}")
