"""Read-only periodic-image correction of the frozen v3 physical replays.

LAMMPS writes wrapped x/y coordinates without image flags. A node crossing a
periodic face can therefore appear to change every incident spring's winding.
The nearest image to its frozen native-network coordinate is unique here; this
script verifies that bound and re-audits the already saved trajectories.
"""
from __future__ import annotations

import concurrent.futures
import json
import platform
import sys
from pathlib import Path

import numpy as np

from hpc.experiments.spatial_jepa_engineering_v1 import verify_v3 as V


OUT = V.OUT
RAW = OUT / "condition_results.json"
CORRECTED = OUT / "condition_results_v4.json"
SUMMARY = OUT / "completed_v4.json"


def reevaluate(row, design):
    directory = OUT / "physics" / f"{row['condition']}_seed_{row['seed']}"
    network = directory / "network.lmp"
    script = directory / "in.compression"
    trajectory = directory / "trajectory.lammpstrj"
    if not trajectory.is_file():
        raise FileNotFoundError(trajectory)
    V.checked(network, row["network_sha256"])
    V.checked(script, row["script_sha256"])
    V.checked(trajectory, row["trajectory_sha256"])
    frames = V.read_lammps_dump(trajectory)
    if [frame["step"] for frame in frames] != list(range(0, 40_001, 200)):
        raise ValueError(f"Unexpected saved cadence: {row['condition']} {row['seed']}")
    positions = np.stack([frame["positions"] for frame in frames])
    boxes = np.array([frame["box"] for frame in frames])
    lengths = boxes[:, [1, 3]] - boxes[:, [0, 2]]
    lines = network.read_text().splitlines(keepends=True)
    reference, _ = V.original_atoms(lines, positions.shape[1])
    shifts = np.rint((positions - reference) / lengths[:, None, :])
    unwrapped = positions - shifts * lengths[:, None, :]
    residual = np.abs(unwrapped - reference) / lengths[:, None, :]
    max_fraction = float(residual.max())
    if not np.isfinite(unwrapped).all() or max_fraction >= 0.25:
        raise ValueError(f"Nearest-image gauge is not unique: {row['condition']} {row['seed']} {max_fraction}")
    wrapped_atom_frames = int(np.count_nonzero(np.any(shifts != 0, axis=2)))
    result = dict(row)
    result.update(v3_valid=row["valid"], v3_reason=row["reason"],
                  wrapped_atom_frames=wrapped_atom_frames,
                  max_reference_displacement_box_fraction=max_fraction)
    if wrapped_atom_frames:
        result.update(V.geometry_audit(unwrapped, boxes, network))
        fit = V.frame_time_ols_p_ratio(unwrapped, design["sides"])
        axial = float(fit["fitted_axial_total_strain"])
        valid = bool(fit["valid"] and axial <= -0.001 and result["geometry_valid"])
        result.update(valid=valid, valid_frames=int(fit["valid_frames"]),
                      reason=None if valid else ("geometry_invalid" if not result["geometry_valid"]
                                                  else "physical_p_invalid"),
                      measured_p=float(fit["p_ratio"]) if fit["valid"] else None,
                      fitted_axial_total_strain=axial if np.isfinite(axial) else None)
    for key in ("paired_valid", "original_p", "delta_p", "predicted_delta_p",
                "direction_hit", "new_negative"):
        result.pop(key, None)
    return result


def main():
    if CORRECTED.exists() or SUMMARY.exists():
        raise FileExistsError("Versioned re-audit output already exists")
    designs = V.freeze_gate()
    design_by_condition = {design["condition"]: design for design in designs}
    rows = json.loads(RAW.read_text())
    if len(rows) != V.P["final_simulations"] or len(design_by_condition) != V.P["final_designs"]:
        raise ValueError("Frozen design or replay count mismatch")
    freeze_sha = V.sha(V.FREEZE)
    if {row["frozen_design_sha256"] for row in rows} != {freeze_sha}:
        raise ValueError("Replay rows do not match the frozen designs")
    if len({(row["condition"], row["seed"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate replay identity")
    with concurrent.futures.ThreadPoolExecutor(max_workers=V.P["physics"]["workers"]) as pool:
        corrected = list(pool.map(lambda row: reevaluate(row, design_by_condition[row["condition"]]), rows))
    corrected.sort(key=lambda row: (row["condition"], row["seed"]))
    if len(corrected) != 150:
        raise ValueError("Incomplete re-audit")
    changed = [row for row in corrected if row["wrapped_atom_frames"]]
    if len(changed) != 10 or {row["v3_reason"] for row in changed} != {"geometry_invalid"}:
        raise ValueError("Unexpected periodic-image correction scope")
    summary = V.summarize(corrected, designs)
    V.dump(CORRECTED, corrected)
    V.dump(SUMMARY, {**summary, "valid": sum(row["valid"] for row in corrected),
                     "total": len(corrected), "corrected_conditions": len(changed),
                     "original_conditions_sha256": V.sha(RAW),
                     "frozen_designs_sha256": freeze_sha,
                     "conditions_sha256": V.sha(CORRECTED),
                     "reaudit_code_sha256": V.sha(Path(__file__)),
                     "host": platform.node(), "environment": sys.executable})
    print(f"Corrected {len(changed)} wrapped replays; valid {sum(row['valid'] for row in corrected)}/150", flush=True)


if __name__ == "__main__":
    main()
