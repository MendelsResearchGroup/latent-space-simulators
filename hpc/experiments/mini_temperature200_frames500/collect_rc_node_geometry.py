"""Audit and collect every predeclared node-geometry design, including failures."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import collect_rc_physical as shared
from prepare_rc_physical import parse_lammps_data
from select_rc_node_geometry import original_atoms
from lss.engineering.planarity import PlanarConstraints

OUT = shared.BASE / "node_geometry_diverse5_mean01"
shared.OUT = OUT


def audit_geometry(design):
    """Check each response frame for periodic physical spring crossings."""
    if not (OUT / "runs" / design["design_id"] / "trajectory_0_499.npz").exists():
        return {"geometry_valid": False, "geometry_failure": "No saved trajectory", "geometry_frames_checked": 0}
    path = OUT / "runs" / design["design_id"] / "trajectory_0_499.npz"
    with np.load(path) as data:
        positions = data["positions"][:200, :, :2]
        boxes = data["boxes"][:200, :4]
    lines = (OUT / design["network_path"]).read_text().splitlines(keepends=True)
    _, bonds = parse_lammps_data(lines)
    reference, _ = original_atoms(lines, positions.shape[1])
    edges = np.asarray(list(bonds), dtype=int).T
    initial_box = np.asarray([boxes[0, 1] - boxes[0, 0], boxes[0, 3] - boxes[0, 2]])
    planar = PlanarConstraints(reference, edges, initial_box, .05)
    for frame, (position, bounds) in enumerate(zip(positions, boxes)):
        physical_box = np.asarray([bounds[1] - bounds[0], bounds[3] - bounds[2]])
        planar.box = physical_box
        planar.shifts = np.asarray(list(product((-1, 0, 1), repeat=2))) * physical_box
        winding = np.round((position[planar.edges[:, 1]] - position[planar.edges[:, 0]]) / physical_box)
        if np.any(winding != planar.images):
            return {"geometry_valid": False, "geometry_failure": "Periodic edge winding changed",
                    "geometry_first_bad_frame": frame, "geometry_frames_checked": frame + 1}
        crossings = planar.violating_pairs(position, enforce_clearance=False)
        if len(crossings):
            return {"geometry_valid": False, "geometry_failure": "Physical spring crossing or overlap",
                    "geometry_first_bad_frame": frame, "geometry_bad_pair_count": len(crossings),
                    "geometry_frames_checked": frame + 1}
    return {"geometry_valid": True, "geometry_failure": None, "geometry_frames_checked": 200}


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    protocol = json.loads((OUT / "physical_protocol.json").read_text())
    if frozen["protocol_sha256"] != shared.sha(OUT / "physical_protocol.json"):
        raise ValueError("Frozen protocol changed")
    if len(frozen["designs"]) != 225 or len(frozen["conditions"]) != 230:
        raise ValueError("Frozen count changed")
    batches = {}
    for index in protocol["selected_ids"]:
        batch = json.loads((OUT / f"run_batch_{index:05d}.json").read_text())
        if batch["frozen_designs_sha256"] != shared.sha(OUT / "frozen_designs.json"):
            raise ValueError(f"Frozen design hash changed for network {index}")
        batches[index] = batch
    designs = {design["design_id"]: design for design in frozen["designs"]}
    results = {}
    for design_id, design in designs.items():
        result_path = OUT / "runs" / design_id / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {
            "design_id": design_id, "status": "failed", "valid": False, "error": "Missing result.json"}
        geometry = audit_geometry(design) if result.get("valid") else {
            "geometry_valid": False, "geometry_failure": "Physical run failed", "geometry_frames_checked": 0}
        result.update(geometry)
        result["physical_valid"] = bool(result.get("valid"))
        result["valid"] = bool(result.get("valid") and geometry["geometry_valid"])
        results[design_id] = result
    metrics = ("p_box_fit_30_199", "p_boundary_fit_30_199", "p_box_endpoint_199",
               "p_boundary_endpoint_199", "box_fit_valid_frames", "box_fit_total_frames",
               "boundary_fit_valid_frames", "boundary_fit_total_frames", "frames_valid", "frames_total",
               "shape_length_rms_0_199", "raw_delta_ly_rms_0_199")
    rows = []
    curves = []
    for condition in frozen["conditions"]:
        design_id = condition["design_id"]
        result = results[design_id]
        row = {**condition, "condition_id": f"node_low_{condition['trajectory_id']:05d}_{condition['objective']}_{condition['kind']}_{condition['trial']}_{condition['polarity']}",
               "node_ids": json.dumps(condition["node_ids"]), "delta_xy": json.dumps(condition["delta_xy"]),
               "network_sha256": designs[design_id]["network_sha256"], "status": result["status"],
               "physical_valid": result["physical_valid"], "geometry_valid": result["geometry_valid"],
               "valid": result["valid"], "error": result.get("error") or result.get("geometry_failure"),
               "geometry_first_bad_frame": result.get("geometry_first_bad_frame"),
               "geometry_frames_checked": result["geometry_frames_checked"],
               "run_dir": result.get("run_dir"), "trajectory_sha256": result.get("trajectory_sha256")}
        row.update({key: result.get(key) for key in metrics})
        rows.append(row)
        if result["physical_valid"]:
            curve = pd.read_csv(OUT / result["curve_path"]).iloc[:200].copy()
            for key in ("condition_id", "trajectory_id", "objective", "kind", "trial", "polarity", "design_id"):
                curve[key] = row[key]
            curve["geometry_valid"] = row["geometry_valid"]
            curves.append(curve)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "physical_results.csv", index=False)
    (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()).to_csv(OUT / "physical_curves_0_199.csv", index=False)
    replay = []
    for index in protocol["selected_ids"]:
        base = table.loc[(table.trajectory_id == index) & (table.kind == "baseline")].iloc[0]
        if base.physical_valid:
            side = {key: np.asarray(value, dtype=int) for key, value in batches[index]["fixed_side_indices"].items()}
            replay.append(shared.baseline_replay("node_low", base.design_id, base, side))
        else:
            replay.append({"trajectory_id": index, "baseline_design_id": base.design_id,
                           "status": "baseline_failed", "error": base.error})
    shared.dump(OUT / "baseline_replay.json", replay)
    effects = []
    for (index, objective, kind, trial), group in table.loc[table.kind != "baseline"].groupby(
            ["trajectory_id", "objective", "kind", "trial"], sort=True):
        base = table.loc[(table.trajectory_id == index) & (table.kind == "baseline")].iloc[0]
        effect = {"trajectory_id": int(index), "objective": objective, "kind": kind, "trial": int(trial),
                  "baseline_design_id": base.design_id, "baseline_valid": bool(base.valid),
                  "paired_total": 2, "paired_valid": int(group.valid.sum()),
                  "valid": bool(len(group) == 2 and base.valid and group.valid.all()),
                  "failure": None}
        if effect["valid"]:
            minus = group.loc[group.polarity == -1].iloc[0]
            plus = group.loc[group.polarity == 1].iloc[0]
            effect.update(minus_design_id=minus.design_id, plus_design_id=plus.design_id)
            for estimator in ("box", "boundary"):
                for suffix in ("fit_30_199", "endpoint_199"):
                    key = f"p_{estimator}_{suffix}"
                    effect[f"odd_{key}"] = float((plus[key] - minus[key]) / 2)
                    effect[f"even_{key}"] = float((plus[key] + minus[key]) / 2 - base[key])
            edited_curves = [pd.read_csv(OUT / results[row.design_id]["curve_path"]).iloc[:200]
                             for row in (minus, plus)]
            baseline_curve = pd.read_csv(OUT / results[base.design_id]["curve_path"]).iloc[:200]
            for column in ("delta_ly", "epsilon_x", "epsilon_y", "shape_residual_length"):
                negative, positive = (curve[column].to_numpy() for curve in edited_curves)
                original = baseline_curve[column].to_numpy()
                effect[f"odd_{column}_rms_0_199"] = float(np.sqrt(np.mean(((positive - negative) / 2) ** 2)))
                effect[f"even_{column}_rms_0_199"] = float(np.sqrt(np.mean(((positive + negative) / 2 - original) ** 2)))
                effect[f"minus_delta_{column}_199"] = float(negative[-1] - original[-1])
                effect[f"plus_delta_{column}_199"] = float(positive[-1] - original[-1])
        else:
            effect["failure"] = "Missing or invalid baseline/paired design"
        effects.append(effect)
    pd.DataFrame(effects).to_csv(OUT / "physical_effects.csv", index=False)
    shared.dump(OUT / "physical_completion.json", {"job_ids": {str(index): batches[index]["job_id"] for index in protocol["selected_ids"]},
        "designs_total": len(designs), "designs_physical_valid": sum(result["physical_valid"] for result in results.values()),
        "designs_geometry_valid": sum(result["geometry_valid"] for result in results.values()),
        "designs_valid": sum(result["valid"] for result in results.values()),
        "conditions_total": len(table), "conditions_valid": int(table.valid.sum()),
        "effects_total": len(effects), "effects_valid": sum(effect["valid"] for effect in effects),
        "failed_design_ids": [key for key, result in results.items() if not result["valid"]],
        "physical_results_sha256": shared.sha(OUT / "physical_results.csv"),
        "physical_curves_sha256": shared.sha(OUT / "physical_curves_0_199.csv"),
        "physical_effects_sha256": shared.sha(OUT / "physical_effects.csv"),
        "baseline_replay_sha256": shared.sha(OUT / "baseline_replay.json"),
        "collector_sha256": shared.sha(Path(__file__))})
    print(json.dumps({"designs_valid": sum(result["valid"] for result in results.values()),
                      "effects_valid": sum(effect["valid"] for effect in effects)}, indent=2))


if __name__ == "__main__":
    main()
