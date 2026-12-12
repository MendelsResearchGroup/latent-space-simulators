"""Collect all AE20 directions, physical responses, and decoded AE positions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import IDS, MODEL, MODEL_SRC, OUT, protocol, read, require, sha, write

sys.path.insert(0, str(MODEL_SRC))
from lss.engineering.early_path_metrics import (boundary_p, nonaffine_motion,
                                                 paired_projection, projection,
                                                 response_r2)
from lss.engineering.latent_direction import restore_ae
from lss.engineering.local_path_model import (geometry_simulation_from_physical,
                                              teacher_forced_positions)


def load_trajectory(path: Path, expected_hash: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    require(sha(path) == expected_hash, f"Physical trajectory hash changed: {path}")
    with np.load(path, allow_pickle=False) as saved:
        positions = saved["positions"].copy()
        velocities = saved["velocities"].copy()
        boxes = saved["boxes"].copy()
        steps = saved["steps"].copy()
    require(positions.ndim == 3 and positions.shape[0] == 101 and positions.shape[2] == 2 and
            velocities.shape == positions.shape and boxes.shape == (101, 4) and
            np.array_equal(steps, np.arange(101) * 200) and
            np.isfinite(positions).all() and np.isfinite(velocities).all() and
            np.isfinite(boxes).all(), f"Physical trajectory invalid: {path}")
    return positions, boxes, velocities


def condition_result(row: dict) -> tuple[dict, tuple | None, dict]:
    reused = row["reused_prior"]
    if reused is not None:
        result_path = Path(reused["result_path"])
        trajectory_path = Path(reused["trajectory_path"])
        require(sha(result_path) == reused["result_sha256"] and
                sha(trajectory_path) == reused["trajectory_sha256"],
                f"Exact reused physical result changed: {row['design_id']}")
    else:
        folder = OUT / "runs" / row["physical_run_id"]
        result_path = folder / "result.json"
        trajectory_path = folder / "trajectory.npz"
    result = read(result_path)
    require(result["network_sha256"] == row["network_sha256"] and
            result["script_sha256"] == row["script_sha256"],
            f"Physical result no longer matches frozen edit: {row['design_id']}")
    provenance = {"result_sha256": sha(result_path),
                  "trajectory_sha256": None,
                  "result_path": str(result_path),
                  "physical_run_id": row["physical_run_id"]}
    if not result["valid"]:
        return result, None, provenance
    require(result["trajectory_npz_sha256"] == sha(trajectory_path),
            f"Physical result trajectory changed: {row['design_id']}")
    provenance["trajectory_sha256"] = sha(trajectory_path)
    return result, load_trajectory(trajectory_path, result["trajectory_npz_sha256"]), provenance


def network_rows(index: int, designs: list[dict], declaration: dict,
                 bundle: dict) -> tuple[list[dict], list[dict], dict]:
    source = declaration["inputs"][str(index)]
    selection_path = OUT / f"networks/{index}/selection.json"
    selection = read(selection_path)
    frozen_selection = next(row for row in read(OUT / "selection.json")["networks"]
                            if row["trajectory_id"] == index)
    require(sha(selection_path) == frozen_selection["selection_sha256"] and
            selection["reference_sha256"] == source["reference"]["sha256"],
            f"Frozen AE20 network selection changed: {index}")
    with np.load(source["reference"]["path"], allow_pickle=False) as saved:
        original_pos, original_box = saved["positions"].copy(), saved["boxes"].copy()
        sides = {name: saved[f"side_{name}"].copy()
                 for name in ("left", "right", "top", "bottom")}
    graph_path = Path(source["original"]["cached_graph"]["path"])
    require(sha(graph_path) == source["original"]["cached_graph"]["sha256"],
            f"Original AE20 graph changed: {index}")
    templates = list(torch.load(graph_path, map_location="cpu", weights_only=False))[:101]
    require(len(templates) == 101, f"Original cached frames incomplete: {index}")
    kmap = {tuple(edge["pair"]): edge["original_k"]
            for edge in selection["directions"]["pc1_positive_p"]["gradient_ranking"]}
    reference_motion = nonaffine_motion(original_pos, original_box,
                                        original_pos[0])[1:]
    baseline = source["baseline"]
    baseline_result = read(baseline["result_path"])
    require(sha(baseline["result_path"]) == baseline["result_sha256"] and
            baseline_result["valid"], f"Reused baseline result changed: {index}")
    base_pos, base_box, base_vel = load_trajectory(Path(baseline["trajectory_path"]),
                                                   baseline["trajectory_sha256"])
    baseline_motion = nonaffine_motion(base_pos, base_box, original_pos[0])
    baseline_p = boundary_p(base_pos, sides)["p_boundary_fit_80_100"]
    physical_cache = {}
    rows = []
    def diagnostics(design_id: str, positions: np.ndarray,
                    boxes: np.ndarray) -> dict:
        """Teacher-force measured geometry with unchanged original K, as declared."""
        sim = geometry_simulation_from_physical(
            templates, original_pos[0], original_box[0], positions, boxes, kmap,
            source="stiffness_low", index=index)
        decoded = teacher_forced_positions(bundle, sim, kmap, list(range(101)))
        rec = decoded["reconstructed_physical_positions"]
        require(rec.shape == positions.shape and np.isfinite(rec).all(),
                f"Invalid AE20 decoded positions: {design_id}")
        return {"positions": rec,
                "latent": np.asarray(decoded["z"])}

    decoded = {baseline["design_id"]: diagnostics(baseline["design_id"], base_pos, base_box)}
    base_ae_p = boundary_p(decoded[baseline["design_id"]]["positions"], sides)["p_boundary_fit_80_100"]
    rows.append({"logical_condition_id": baseline["design_id"], "design_id": baseline["design_id"],
                 "trajectory_id": index, "direction_id": "baseline", "arm": "baseline_reused",
                 "edge_count": 0, "amplitude": "baseline", "orientation": "baseline",
                 "physical_valid": True, "status": "reused", "failure": None,
                 "frames_valid": 101, "frames_total": 101, "p_boundary_fit_80_100": baseline_p,
                 "delta_p_from_baseline": 0.0, "q": 0.0, "path_cosine": None,
                 "p_metric_valid": True, "path_metric_valid": True,
                 "ae_diagnostic_valid": True,
                 "ae_reconstructed_p_boundary_fit_80_100": base_ae_p,
                 "physical_run_id": baseline["design_id"],
                 "result_sha256": baseline["result_sha256"],
                 "trajectory_sha256": baseline["trajectory_sha256"]})
    for design in designs:
        did = design["design_id"]
        physical_id = design["physical_run_id"]
        if physical_id not in physical_cache:
            physical_cache[physical_id] = condition_result(design)
        result, trajectory, provenance = physical_cache[physical_id]
        row = {"logical_condition_id": did, "design_id": did,
               "trajectory_id": index, "direction_id": design["direction_id"],
               "arm": "target", "edge_count": design["edge_count"],
               "amplitude": design["amplitude"], "orientation": design["orientation"],
               "physical_run_id": physical_id, "physical_valid": bool(result["valid"]),
               "status": result["status"], "failure": result.get("error"),
               "frames_valid": result.get("frames_valid", 0), "frames_total": 101,
               "result_sha256": provenance["result_sha256"],
               "trajectory_sha256": provenance["trajectory_sha256"],
               "predicted_finite_latent_projection": design["actual_finite_positive_direction_shift"],
               "p_metric_valid": False, "path_metric_valid": False,
               "ae_diagnostic_valid": False}
        if trajectory is not None:
            pos, box, vel = trajectory
            try:
                require(np.max(np.abs(pos[0] - base_pos[0])) <= 1e-12 and
                        np.max(np.abs(vel[0] - base_vel[0])) <= 1e-12 and
                        np.max(np.abs(box[0] - base_box[0])) <= 1e-12,
                        f"AE20 edited frame0 differs: {did}")
                p = boundary_p(pos, sides)
                motion = nonaffine_motion(pos, box, original_pos[0])
                row.update(p)
                row.update(projection(reference_motion, motion[1:] - baseline_motion[1:]))
                row["delta_p_from_baseline"] = p["p_boundary_fit_80_100"] - baseline_p
                row["p_metric_valid"] = True
                row["path_metric_valid"] = True
            except ValueError as error:
                row["path_metric_error"] = str(error)
            try:
                if physical_id not in decoded:
                    decoded[physical_id] = diagnostics(physical_id, pos, box)
                row["ae_reconstructed_p_boundary_fit_80_100"] = boundary_p(
                    decoded[physical_id]["positions"], sides)["p_boundary_fit_80_100"]
                row["ae_diagnostic_valid"] = True
            except ValueError as error:
                row["ae_diagnostic_error"] = str(error)
        rows.append(row)
    by_id = {row["design_id"]: row for row in rows}
    pairs = []
    for direction_id in declaration["calibration"]["direction_ids"]:
        for count in (4, 8):
            for amplitude in ("0.02", "0.10"):
                high = next(row for row in designs if row["direction_id"] == direction_id and
                            row["edge_count"] == count and row["amplitude"] == amplitude and
                            row["orientation"] == "high")
                low = next(row for row in designs if row["direction_id"] == direction_id and
                           row["edge_count"] == count and row["amplitude"] == amplitude and
                           row["orientation"] == "low")
                h, l = by_id[high["design_id"]], by_id[low["design_id"]]
                hp, lp = h.get("p_boundary_fit_80_100"), l.get("p_boundary_fit_80_100")
                dh, dl = (hp - baseline_p, lp - baseline_p) if hp is not None and lp is not None else (None, None)
                pair = {"trajectory_id": index, "direction_id": direction_id,
                        "edge_count": count, "amplitude": amplitude,
                        "high_id": high["design_id"], "low_id": low["design_id"],
                        "physical_pair_valid": dh is not None and dl is not None,
                        "p_baseline": baseline_p, "p_high": hp, "p_low": lp,
                        "delta_p_high": dh, "delta_p_low": dl,
                        "high_increases": dh > 0 if dh is not None else None,
                        "low_decreases": dl < 0 if dl is not None else None,
                        "both_expected_signs": dh > 0 and dl < 0 if dh is not None else None,
                        "opposite_p_signs": dh * dl < 0 if dh is not None else None}
                if h["path_metric_valid"] and l["path_metric_valid"]:
                    hp_pos, hp_box, _ = physical_cache[high["physical_run_id"]][1]
                    lp_pos, lp_box, _ = physical_cache[low["physical_run_id"]][1]
                    hmotion = nonaffine_motion(hp_pos, hp_box, original_pos[0])
                    lmotion = nonaffine_motion(lp_pos, lp_box, original_pos[0])
                    pair.update(paired_projection(reference_motion, hmotion, lmotion,
                                                  baseline_motion))
                    pair["q_opposite_signs"] = pair["q_forward"] * pair["q_reverse"] < 0
                    pair["q_intended_orientation"] = pair["q_forward"] > 0 > pair["q_reverse"]
                pairs.append(pair)
    decoded_ids = list(decoded)
    model_path = OUT / f"networks/{index}/model_reconstructions.npz"
    np.savez_compressed(model_path,
                        design_ids=np.asarray(decoded_ids),
                        decoded_positions=np.stack([decoded[did]["positions"] for did in decoded_ids]),
                        latent_paths=np.stack([decoded[did]["latent"] for did in decoded_ids]),
                        steps=np.arange(101) * 200)
    valid_rows = [row for row in rows if row["physical_valid"] and
                  row["p_metric_valid"] and row["ae_diagnostic_valid"]]
    truth = np.asarray([row["p_boundary_fit_80_100"] for row in valid_rows])
    predicted = np.asarray([row["ae_reconstructed_p_boundary_fit_80_100"] for row in valid_rows])
    unique_rows = list({row["physical_run_id"]: row for row in valid_rows}.values())
    unique_truth = np.asarray([row["p_boundary_fit_80_100"] for row in unique_rows])
    unique_predicted = np.asarray([row["ae_reconstructed_p_boundary_fit_80_100"]
                                   for row in unique_rows])
    logical_score = response_r2(truth, predicted)
    logical_score["total"] = 25
    unique_score = response_r2(unique_truth, unique_predicted)
    unique_score["total"] = 1 + len({design["physical_run_id"] for design in designs})
    return rows, pairs, {"trajectory_id": index, "physical_valid": sum(row["physical_valid"] for row in rows),
                         "physical_total": 25, "p_metric_valid": sum(row["p_metric_valid"] for row in rows),
                         "p_metric_total": 25,
                         "ae_diagnostic_valid": sum(row["ae_diagnostic_valid"] for row in rows),
                         "ae_diagnostic_total": 25,
                         "paired_valid": sum(row["physical_pair_valid"] for row in pairs),
                         "paired_total": 12,
                         "ae_reconstruction_p_r2_logical": logical_score,
                         "ae_reconstruction_p_r2_unique": unique_score,
                         "decoded_unique_conditions": len(decoded_ids),
                         "decoded_positions_artifact": str(model_path.relative_to(OUT)),
                         "decoded_positions_sha256": sha(model_path)}


def main() -> None:
    argument = argparse.ArgumentParser()
    argument.add_argument("output_root", type=Path)
    require(argument.parse_args().output_root.resolve() == OUT,
            "Unexpected AE20 collector output root")
    declaration = protocol()
    frozen = read(OUT / "frozen_designs.json")
    complete = read(OUT / "run_complete.json")
    require(complete["status"] == "completed" and
            complete["logical_interventions_total"] == 144 and
            complete["new_physical_runs_recorded"] == frozen["new_physical_run_count"] and
            frozen["protocol_sha256"] == sha(OUT / "protocol.json") and
            frozen["calibration_sha256"] == sha(OUT / "calibration.json"),
            "Frozen AE20 batch incomplete or changed")
    torch.set_num_threads(1)
    bundle = restore_ae(MODEL, dtype=torch.float64)
    rows, pairs, networks = [], [], []
    for index in IDS:
        designs = [row for row in frozen["designs"] if row["trajectory_id"] == index]
        r, p, n = network_rows(index, designs, declaration, bundle)
        rows.extend(r); pairs.extend(p); networks.append(n)
    require(len(rows) == 150 and len(pairs) == 72 and len(networks) == 6,
            "AE20 logical result matrix incomplete")
    pd.DataFrame(rows).to_csv(OUT / "physical_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired_results.csv", index=False)
    complete_rows = [row for row in rows if row["physical_valid"] and
                     row["p_metric_valid"] and row["ae_diagnostic_valid"]]
    unique_rows = list({(row["trajectory_id"], row["physical_run_id"]): row
                        for row in complete_rows}.values())
    def score(group: list[dict], total: int) -> dict:
        truth = np.asarray([row["p_boundary_fit_80_100"] for row in group])
        predicted = np.asarray([row["ae_reconstructed_p_boundary_fit_80_100"] for row in group])
        result = response_r2(truth, predicted)
        result["total"] = total
        return result
    direction_counts = {}
    for direction_id in declaration["calibration"]["direction_ids"]:
        direction_counts[direction_id] = {}
        for count in (4, 8):
            for amplitude in ("0.02", "0.10"):
                group = [row for row in pairs if row["direction_id"] == direction_id and
                         row["edge_count"] == count and row["amplitude"] == amplitude]
                direction_counts[direction_id][f"top{count}_{amplitude}"] = {
                    "pairs_valid": sum(row["physical_pair_valid"] for row in group),
                    "pairs_total": 6,
                    "high_increases": sum(row["high_increases"] is True for row in group),
                    "low_decreases": sum(row["low_decreases"] is True for row in group),
                    "both_expected_signs": sum(row["both_expected_signs"] is True for row in group),
                    "opposite_p_signs": sum(row["opposite_p_signs"] is True for row in group),
                    "q_opposite_signs": sum(row.get("q_opposite_signs") is True for row in group),
                    "q_intended_orientation": sum(row.get("q_intended_orientation") is True
                                                  for row in group)}
    summary = {"study": declaration["study"],
               "protocol_sha256": sha(OUT / "protocol.json"),
               "calibration_sha256": sha(OUT / "calibration.json"),
               "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
               "source_manifest_sha256": sha(OUT / "source_manifest.json"),
               "job_id": complete["job_id"],
               "logical_conditions_total": 150,
               "logical_conditions_physical_valid": sum(row["physical_valid"] for row in rows),
               "logical_conditions_p_metric_valid": sum(row["p_metric_valid"] for row in rows),
               "logical_conditions_ae_diagnostic_valid": sum(row["ae_diagnostic_valid"] for row in rows),
               "new_physical_runs_total": complete["new_physical_runs_total"],
               "new_physical_runs_valid": complete["new_physical_runs_valid"],
               "pairs_total": 72, "pairs_valid": sum(row["physical_pair_valid"] for row in pairs),
               "direction_counts": direction_counts,
               "ae_reconstruction_p_r2_source_wise_unique": {
                   "stiffness_low": score(unique_rows,
                                          6 + len({row["physical_run_id"] for row in frozen["designs"]}))},
               "ae_reconstruction_p_r2_source_wise_logical": {"stiffness_low": score(complete_rows, 150)},
               "networks": networks,
               "physical_results_sha256": sha(OUT / "physical_results.csv"),
               "paired_results_sha256": sha(OUT / "paired_results.csv"),
               "ae_diagnostic": "teacher-forced observed geometry with original K; decoded physical positions saved per original; no autonomous rollout",
               "claim_boundary": declaration["claim_boundary"]}
    write(OUT / "summary.json", summary)
    print(json.dumps({"logical_valid": summary["logical_conditions_physical_valid"],
                      "logical_total": 150, "pairs_valid": summary["pairs_valid"],
                      "summary_sha256": sha(OUT / "summary.json")}))


if __name__ == "__main__":
    main()
