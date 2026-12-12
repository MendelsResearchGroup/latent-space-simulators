"""Collect every frozen between-original condition, including failed runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import OUT, PRIOR, declared_protocol, dump, sha

sys.path.insert(0, str(PRIOR / "code_snapshot/src"))
from lss.engineering.early_path_metrics import (boundary_p, nonaffine_motion,
                                                 paired_projection, projection,
                                                 response_r2)
from lss.engineering.latent_direction import restore_ae
from lss.engineering.local_path_model import (geometry_simulation_from_physical,
                                              teacher_forced_positions)


def load_run(design: dict) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    did = design["physical_run_id"]
    directory = OUT / "runs" / did
    result_path = directory / "result.json"
    if not result_path.is_file():
        return {"design_id": did, "status": "missing", "valid": False,
                "error": "Missing result.json"}, None, None
    result = json.loads(result_path.read_text())
    if result["design_id"] != did:
        raise ValueError(f"Physical result identity changed: {did}")
    if not result["valid"]:
        return result, None, None
    npz = directory / "trajectory.npz"
    raw = directory / "trajectory.lammpstrj"
    if sha(npz) != result["trajectory_npz_sha256"] or \
       sha(raw) != result["trajectory_sha256"]:
        raise ValueError(f"Physical trajectory hash changed: {did}")
    with np.load(npz, allow_pickle=False) as saved:
        pos, box = saved["positions"].copy(), saved["boxes"].copy()
        vel, steps = saved["velocities"], saved["steps"]
        if pos.ndim != 3 or pos.shape[0] != 101 or pos.shape[2] != 2 or \
           vel.shape != pos.shape or box.shape != (101, 4) or \
           not np.array_equal(steps, np.arange(101) * 200):
            raise ValueError(f"Physical trajectory shape/cadence changed: {did}")
    return result, pos, box


def network_rows(index: int, designs: list[dict], protocol: dict,
                 bundle: dict) -> tuple[list[dict], list[dict], dict]:
    local = OUT / "networks" / str(index)
    selection = json.loads((local / "selection.json").read_text())
    manifest = json.loads((OUT / "source_manifest.json").read_text())
    record = next(row for row in json.loads((OUT / "selection.json").read_text())["networks"]
                  if row["trajectory_id"] == index)
    if sha(local / "selection.json") != record["selection_sha256"] or \
       sha(local / "reference.npz") != record["reference_sha256"]:
        raise ValueError(f"Frozen network selection/reference changed: {index}")
    with np.load(local / "reference.npz", allow_pickle=False) as saved:
        original_pos = saved["positions"].copy()
        original_box = saved["boxes"].copy()
        sides = {name: saved[f"side_{name}"].copy()
                 for name in ("left", "right", "top", "bottom")}
    reference_motion = nonaffine_motion(original_pos, original_box, original_pos[0])[1:]
    kmap = {tuple(item["pair"]): item["original_k"]
            for item in selection["original_springs"]}
    source = protocol["inputs"]["selected_original_sources"][str(index)]
    if sha(source["cached_graph"]["path"]) != source["cached_graph"]["sha256"]:
        raise ValueError(f"Cached original graph changed: {index}")
    templates = list(torch.load(source["cached_graph"]["path"], map_location="cpu",
                                weights_only=False))[:101]
    if len(templates) != 101:
        raise ValueError(f"Cached original graph length changed: {index}")
    trajectories = {}
    physical = {}
    for design in designs:
        did = design["design_id"]
        if sha(OUT / design["network_path"]) != design["network_sha256"] or \
           sha(OUT / design["script_path"]) != design["script_sha256"]:
            raise ValueError(f"Frozen design changed: {did}")
        result, pos, box = load_run(design)
        physical[did] = result
        if pos is not None:
            trajectories[did] = (pos, box)
    baseline = next(item for item in designs if item["arm"] == "baseline")
    baseline_data = trajectories.get(baseline["design_id"])
    baseline_motion = (nonaffine_motion(*baseline_data, original_pos[0])
                       if baseline_data is not None else None)
    rows, motions = [], {}
    for design in designs:
        did = design["design_id"]
        result = physical[did]
        row = {"design_id": did, "physical_run_id": design["physical_run_id"],
               "trajectory_id": index, "source": "stiffness_low",
               "arm": design["arm"], "edge_count": design["edge_count"],
               "amplitude_median_k": design["amplitude_median_k"],
               "direction": design["direction"], "physical_valid": bool(result["valid"]),
               "status": result["status"], "failure": result.get("error"),
               "frames_valid": result.get("frames_valid", 0), "frames_total": 101,
               "network_sha256": design["network_sha256"],
               "script_sha256": design["script_sha256"],
               "finite_positive_pc1_shift": design["actual_finite_positive_pc1_shift"],
               "path_metric_valid": False, "ae_diagnostic_valid": False}
        if did in trajectories:
            pos, box = trajectories[did]
            try:
                row.update(boundary_p(pos, sides))
                if baseline_motion is not None:
                    motion = nonaffine_motion(pos, box, original_pos[0])
                    motions[did] = motion
                    row.update(projection(reference_motion, motion[1:] - baseline_motion[1:]))
                    row["path_metric_valid"] = True
            except ValueError as error:
                row["path_metric_error"] = str(error)
            try:
                sim = geometry_simulation_from_physical(
                    templates, original_pos[0], original_box[0], pos, box, kmap,
                    source="stiffness_low", index=index)
                decoded = teacher_forced_positions(bundle, sim, kmap, list(range(101)))
                recpos = decoded["reconstructed_physical_positions"]
                row["ae_reconstructed_p_boundary_fit_80_100"] = \
                    boundary_p(recpos, sides)["p_boundary_fit_80_100"]
                row["ae_diagnostic_valid"] = True
            except ValueError as error:
                row["ae_diagnostic_error"] = str(error)
        rows.append(row)
    by_id = {row["design_id"]: row for row in rows}
    base_p = by_id[baseline["design_id"]].get("p_boundary_fit_80_100")
    pairs = []
    for count in (4, 8):
        for amplitude in (.02, .10):
            high = next(d for d in designs if d["edge_count"] == count and
                        d["amplitude_median_k"] == amplitude and d["direction"] == "high")
            low = next(d for d in designs if d["edge_count"] == count and
                       d["amplitude_median_k"] == amplitude and d["direction"] == "low")
            h, l = by_id[high["design_id"]], by_id[low["design_id"]]
            hp, lp = h.get("p_boundary_fit_80_100"), l.get("p_boundary_fit_80_100")
            dh, dl = ((hp - base_p), (lp - base_p)) if all(
                value is not None for value in (hp, lp, base_p)) else (None, None)
            pair = {"trajectory_id": index, "source": "stiffness_low",
                    "edge_count": count, "amplitude_median_k": amplitude,
                    "high_id": high["design_id"], "low_id": low["design_id"],
                    "physical_pair_valid": dh is not None and dl is not None,
                    "p_baseline": base_p, "p_high": hp, "p_low": lp,
                    "delta_p_high": dh, "delta_p_low": dl,
                    "high_increases": dh > 0 if dh is not None else None,
                    "low_decreases": dl < 0 if dl is not None else None,
                    "both_expected_signs": dh > 0 and dl < 0 if dh is not None else None,
                    "opposite_signs": dh * dl < 0 if dh is not None else None,
                    "finite_high_pc1_shift": h["finite_positive_pc1_shift"],
                    "finite_low_pc1_shift": l["finite_positive_pc1_shift"]}
            if baseline_motion is not None and high["design_id"] in motions and \
               low["design_id"] in motions:
                try:
                    pair.update(paired_projection(reference_motion, motions[high["design_id"]],
                                                  motions[low["design_id"]], baseline_motion))
                except ValueError as error:
                    pair["path_metric_error"] = str(error)
            pairs.append(pair)
    truth = np.asarray([row.get("p_boundary_fit_80_100", np.nan) for row in rows])
    predicted = np.asarray([row.get("ae_reconstructed_p_boundary_fit_80_100", np.nan)
                            for row in rows])
    summary = {"trajectory_id": index, "source": "stiffness_low",
               "physical_valid": sum(row["physical_valid"] for row in rows),
               "physical_total": 9,
               "p_valid": int(np.isfinite(truth).sum()), "p_total": 9,
               "ae_reconstruction_p_r2": response_r2(truth, predicted),
               "paired_valid": sum(pair["physical_pair_valid"] for pair in pairs),
               "paired_total": 4,
               "both_expected_signs": sum(pair["both_expected_signs"] is True for pair in pairs),
               "high_increases": sum(pair["high_increases"] is True for pair in pairs),
               "low_decreases": sum(pair["low_decreases"] is True for pair in pairs),
               "opposite_signs": sum(pair["opposite_signs"] is True for pair in pairs),
               "failures": [{"design_id": row["design_id"], "failure": row.get("failure")}
                            for row in rows if not row["physical_valid"]]}
    return rows, pairs, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    if parser.parse_args().output_root.resolve() != OUT:
        raise ValueError("Unexpected output root")
    protocol = declared_protocol()
    frozen = json.loads((OUT / "frozen_designs.json").read_text())
    complete = json.loads((OUT / "run_complete.json").read_text())
    if complete["status"] != "completed" or complete["logical_conditions_total"] != 54 or \
       complete["physical_runs_recorded"] != frozen["physical_run_count"]:
        raise ValueError("Frozen physical run batch incomplete")
    torch.set_num_threads(1)
    bundle = restore_ae(protocol["model"]["checkpoint"], dtype=torch.float64)
    rows, pairs, networks = [], [], []
    for index in protocol["cohort"]["ordered_ids"]:
        designs = [d for d in frozen["designs"] if d["trajectory_id"] == index]
        r, p, s = network_rows(index, designs, protocol, bundle)
        rows.extend(r); pairs.extend(p); networks.append(s)
    if len(rows) != 54 or len(pairs) != 24 or len(networks) != 6:
        raise ValueError("Frozen logical report count changed")
    pd.DataFrame(rows).to_csv(OUT / "physical_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired_results.csv", index=False)
    truth = np.asarray([row.get("p_boundary_fit_80_100", np.nan) for row in rows])
    predicted = np.asarray([row.get("ae_reconstructed_p_boundary_fit_80_100", np.nan)
                            for row in rows])
    summary = {"study": protocol["study"], "protocol_sha256": sha(OUT / "protocol.json"),
               "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
               "source_manifest_sha256": sha(OUT / "source_manifest.json"),
               "job_id": complete["job_id"], "logical_conditions_total": 54,
               "logical_conditions_physical_valid": sum(row["physical_valid"] for row in rows),
               "physical_runs_total": frozen["physical_run_count"],
               "physical_runs_valid": complete["physical_runs_valid"],
               "pairs_valid": sum(pair["physical_pair_valid"] for pair in pairs),
               "pairs_total": 24,
               "both_expected_signs": sum(pair["both_expected_signs"] is True for pair in pairs),
               "high_increases": sum(pair["high_increases"] is True for pair in pairs),
               "low_decreases": sum(pair["low_decreases"] is True for pair in pairs),
               "opposite_signs": sum(pair["opposite_signs"] is True for pair in pairs),
               "ae_reconstruction_p_r2_source_wise": {
                   "stiffness_low": response_r2(truth, predicted)},
               "networks": networks,
               "physical_results_sha256": sha(OUT / "physical_results.csv"),
               "paired_results_sha256": sha(OUT / "paired_results.csv"),
               "claim_boundary": "Exposed development originals; one frozen AE seed and one thermal seed per original; geometry-only teacher-forced AE reconstruction; no autonomous or held-out engineering claim."}
    dump(OUT / "summary.json", summary)
    print(json.dumps({"logical_valid": summary["logical_conditions_physical_valid"],
                      "logical_total": 54, "pairs_valid": summary["pairs_valid"],
                      "summary_sha256": sha(OUT / "summary.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
