"""Collect the frozen stage-200 local-path intervention matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_inputs(out: Path) -> tuple[dict, dict, dict, dict, dict, dict]:
    protocol_path, frozen_path, manifest_path = (out / name for name in
        ("protocol.json", "frozen_designs.json", "source_manifest.json"))
    protocol, frozen, manifest = (json.loads(path.read_text()) for path in
                                  (protocol_path, frozen_path, manifest_path))
    selection = json.loads((out / "selection.json").read_text())
    declaration_path = out / "correlation_declaration.json"
    declaration = json.loads(declaration_path.read_text())
    if protocol["status"] != "declared_before_design_preparation_or_new_physics" or \
       frozen["status"] != "frozen_before_lammps" or \
       frozen["protocol_sha256"] != sha(protocol_path) or \
       frozen["selection_sha256"] != sha(out / "selection.json") or \
       frozen["source_manifest_sha256"] != sha(manifest_path) or \
       manifest["protocol_sha256"] != sha(protocol_path) or \
       selection["reference_sha256"] != sha(out / "reference.npz") or \
       manifest["reference_sha256"] != sha(out / "reference.npz") or \
       manifest["counterfactual_stage_sha256"] != sha(out / "counterfactual_stage.npz") or \
       declaration["protocol_sha256"] != sha(protocol_path) or \
       declaration["status"] != "declared_before_design_preparation_and_physics":
        raise ValueError("Local-path protocol, source, reference or analysis declaration changed")
    for entry in manifest["files"]:
        if sha(out / manifest["snapshot_root"] / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen local source changed: {entry['path']}")
    for name, entry in protocol["inputs"].items():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Declared original input changed: {name}")
    if len(frozen["designs"]) != protocol["physics"]["unique_conditions_total"] or \
       len(frozen["designs"]) != 85:
        raise ValueError("Expected all 85 frozen local designs")
    batch = json.loads((out / "run_batch.json").read_text())
    completed = json.loads((out / "run_complete.json").read_text())
    if batch["protocol_sha256"] != sha(protocol_path) or \
       batch["frozen_designs_sha256"] != sha(frozen_path) or \
       batch["source_manifest_sha256"] != sha(manifest_path) or \
       batch["planned_design_ids"] != [row["design_id"] for row in frozen["designs"]] or \
       completed["status"] != "completed" or \
       completed["designs_run"] != 85 or completed["designs_planned"] != 85:
        raise ValueError("Local-path physical batch not complete or identity changed")
    return protocol, frozen, manifest, selection, batch, completed


def load_trajectory(out: Path, design: dict, result: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = out / "runs" / design["design_id"] / "trajectory.npz"
    if sha(path) != result["trajectory_npz_sha256"] or \
       sha(out / "runs" / design["design_id"] / "trajectory.lammpstrj") != result["trajectory_sha256"]:
        raise ValueError(f"Physical trajectory hash changed: {design['design_id']}")
    with np.load(path) as source:
        positions, boxes, steps = (source[key].copy() for key in
                                   ("positions", "boxes", "steps"))
        velocities = source["velocities"]
    if positions.shape != (251, 140, 2) or boxes.shape != (251, 4) or \
       velocities.shape != positions.shape or \
       not np.array_equal(steps, np.arange(251) * 200):
        raise ValueError(f"Physical trajectory shape/cadence changed: {design['design_id']}")
    return positions, boxes, steps


def correlation(pairs: list[dict], subset: str) -> dict:
    rows = [row for row in pairs if row["pair_valid"] and
            (row["arm"] == "random" if subset == "random20" else True)]
    values = np.asarray([row["predicted_finite_latent_pair_effect"] for row in rows], dtype=float)
    response = np.asarray([row["D"] for row in rows], dtype=float)
    if len(values) >= 3 and np.ptp(values) > 0 and np.ptp(response) > 0:
        pearson = float(pearsonr(values, response).statistic)
        spearman = float(spearmanr(values, response).statistic)
    else:
        pearson = spearman = None
    return {"subset": subset, "valid": len(rows),
            "total": 20 if subset == "random20" else 21,
            "pearson_r": pearson, "spearman_rho": spearman,
            "scope": "descriptive_within_one_original"}


def model_paths(out: Path, protocol: dict, selection: dict, trajectories: dict,
                reference: dict, physical_valid: list[str]) -> tuple[dict, dict]:
    from lss.engineering.latent_direction import restore_ae
    from lss.engineering.local_path_model import (
        geometry_simulation_from_physical, teacher_forced_positions)
    from lss.engineering.local_path_metrics import (
        nonaffine_motion, projection, local_boundary_p, PATH)

    springs = selection["original_springs"]
    k_by_pair = {tuple(row["pair"]): float(row["old_k"]) for row in springs}
    if len(springs) != 403 or len(k_by_pair) != 403:
        raise ValueError("Original 403-spring stiffness map incomplete")
    source = torch.load(protocol["inputs"]["trajectory"]["path"],
                        map_location="cpu", weights_only=False)
    templates = [source[0], *source[200:251]]
    if len(templates) != 52:
        raise ValueError("Original model template frame set incomplete")
    bundle = restore_ae(protocol["inputs"]["model"]["path"], dtype=torch.float64)
    sides = {name: reference[f"side_{name}"] for name in
             ("left", "right", "bottom", "top")}
    base_id = next(row["design_id"] for row in json.loads((out / "frozen_designs.json").read_text())["designs"]
                   if row["arm"] == "baseline")
    reconstructions = {}
    for did in physical_valid:
        positions, boxes, _ = trajectories[did]
        supplied_positions = np.concatenate((reference["positions"][:1], positions[200:251]), axis=0)
        supplied_boxes = np.concatenate((reference["boxes"][:1], boxes[200:251]), axis=0)
        sim = geometry_simulation_from_physical(templates,
            reference["positions"][0], reference["boxes"][0],
            supplied_positions, supplied_boxes, k_by_pair,
            source=protocol["source"], index=protocol["trajectory_id"])
        reconstructed = teacher_forced_positions(bundle, sim, k_by_pair, list(range(1, 52)))
        reconstructed_positions = reconstructed["reconstructed_physical_positions"]
        if reconstructed_positions.shape != (51, 140, 2) or not np.isfinite(reconstructed_positions).all():
            raise ValueError(f"AE reconstructed physical positions invalid: {did}")
        # The same physical stage input and unchanged original K make the
        # reconstructed stage common to all conditions; geometry-only teacher forcing.
        full = np.concatenate((np.repeat(reconstructed_positions[:1], 200, axis=0),
                               reconstructed_positions), axis=0)
        reconstructions[did] = {"positions": full, "latent": reconstructed["z"]}
    if base_id not in reconstructions:
        raise ValueError("AE baseline reconstruction absent")
    np.savez_compressed(out / "model_reconstructions.npz",
        design_ids=np.asarray(physical_valid),
        decoded_positions=np.stack([reconstructions[did]["positions"][200:251]
                                    for did in physical_valid]),
        latent_paths=np.stack([reconstructions[did]["latent"] for did in physical_valid]),
        steps=np.arange(200, 251, dtype=np.int64) * 200)
    baseline = reconstructions[base_id]["positions"]
    common_stage = baseline[200]
    try:
        model_baseline_u = nonaffine_motion(baseline, trajectories[base_id][1], common_stage)
        baseline_motion_error = None
    except ValueError as error:
        model_baseline_u = None
        baseline_motion_error = str(error)
    original_r = nonaffine_motion(reference["positions"], reference["boxes"],
                                 reference["positions"][200])[PATH]
    tangent = np.asarray(selection["unit_tangent"], dtype=float)
    if tangent.shape != (2,) or not np.isfinite(tangent).all() or \
       not np.isclose(np.linalg.norm(tangent), 1, rtol=1e-5, atol=1e-7):
        raise ValueError("Frozen original latent tangent invalid")
    metrics = {}
    for did, item in reconstructions.items():
        full = item["positions"]
        boxes = trajectories[did][1]
        baseline_z = reconstructions[base_id]["latent"]
        encoded_effect = float(np.mean((item["latent"][1:] - baseline_z[1:]) @ tangent))
        diagnostic = {"ae_diagnostic_valid": False, "ae_diagnostic_error": None,
            "ae_encoded_path_progress_mean": encoded_effect,
            "ae_latent_stage": item["latent"][0].tolist(),
            "ae_latent_end": item["latent"][-1].tolist()}
        try:
            if baseline_motion_error is not None:
                raise ValueError(f"AE baseline decoded path invalid: {baseline_motion_error}")
            u = nonaffine_motion(full, boxes, common_stage)
            projected = projection(original_r, u[PATH] - model_baseline_u[PATH])
            p = local_boundary_p(full, sides)
            diagnostic.update(ae_geometry_q=projected["q"],
                ae_geometry_rms_motion_difference=projected["rms_motion_difference"],
                ae_geometry_path_cosine=projected["path_cosine"],
                ae_reconstructed_p_boundary_fit_205_250=p["p_boundary_fit_205_250"],
                ae_diagnostic_valid=True)
        except ValueError as error:
            diagnostic["ae_diagnostic_error"] = str(error)
        metrics[did] = diagnostic
    return metrics, {"reconstructed_baseline_stage_max_abs_vs_reference": float(np.max(
        np.abs(baseline[200:251] - reference["ae_reconstruction_positions"]))),
        "baseline_decoded_motion_error": baseline_motion_error}


def collect(out: Path) -> None:
    root = out.parents[2]
    sys.path.insert(0, str(out / "code_snapshot/src"))
    from lss.engineering.local_path_metrics import (
        nonaffine_motion, projection, paired_projection, local_boundary_p,
        response_r2, PATH)

    torch.set_num_threads(1)
    protocol, frozen, manifest, selection, batch, completed = load_inputs(out)
    with np.load(out / "reference.npz") as saved:
        reference = {key: saved[key].copy() for key in saved.files}
    if reference["positions"].shape != (251, 140, 2) or \
       reference["boxes"].shape != (251, 4) or \
       not np.array_equal(reference["steps"], np.arange(251) * 200):
        raise ValueError("Frozen original path reference differs from 251 physical frames")
    sides = {name: reference[f"side_{name}"] for name in
             ("left", "right", "bottom", "top")}
    stage_positions = reference["positions"][200]
    original_u = nonaffine_motion(reference["positions"], reference["boxes"], stage_positions)
    original_r = original_u[PATH]
    designs = frozen["designs"]
    by_id = {row["design_id"]: row for row in designs}
    if len(by_id) != 85:
        raise ValueError("Duplicate local design ID")
    results, trajectories = {}, {}
    for design in designs:
        did = design["design_id"]
        for kind in ("network", "script"):
            if sha(out / design[f"{kind}_path"]) != design[f"{kind}_sha256"]:
                raise ValueError(f"Frozen local physical input changed: {did}/{kind}")
        path = out / "runs" / did / "result.json"
        result = json.loads(path.read_text()) if path.exists() else dict(
            design_id=did, status="failed", valid=False, error="Missing result.json")
        if result["design_id"] != did:
            raise ValueError(f"Local physical result identity changed: {did}")
        results[did] = result
        if result.get("valid"):
            trajectories[did] = load_trajectory(out, design, result)
    baseline = next(row for row in designs if row["arm"] == "baseline")
    baseline_id = baseline["design_id"]
    if baseline_id not in trajectories:
        raise ValueError("Baseline physical run invalid; no paired path score")
    baseline_positions, baseline_boxes, _ = trajectories[baseline_id]
    baseline_u = nonaffine_motion(baseline_positions, baseline_boxes, stage_positions)
    rows, scored_u = [], {}
    for design in designs:
        did = design["design_id"]
        result = results[did]
        row = {"design_id": did, "source": protocol["source"],
               "trajectory_id": protocol["trajectory_id"],
               "arm": design["arm"], "amplitude": design["amplitude"],
               "orientation": design["orientation"], "trial": design["trial"],
               "physical_valid": bool(result.get("valid")),
               "status": result["status"], "failure": result.get("error"),
               "frames_valid": result.get("frames_valid", 0),
               "frames_total": result.get("frames_total", 251),
               "prefix_valid": result.get("prefix_valid", False),
               "prefix_position_max_abs": result.get("prefix_position_max_abs"),
               "prefix_velocity_max_abs": result.get("prefix_velocity_max_abs"),
               "prefix_box_max_abs": result.get("prefix_box_max_abs"),
               "geometry_valid": result.get("geometry_valid", False),
               "geometry_frames_checked": result.get("geometry_frames_checked", 0),
               "geometry_evaluation_frames": result.get("geometry_evaluation_frames"),
               "geometry_first_failure": result.get("geometry_first_failure"),
               "axial_box_parity_valid": result.get("axial_box_parity_valid", False),
               "axial_box_max_abs": result.get("axial_box_max_abs"),
               "network_sha256": design["network_sha256"],
               "script_sha256": design["script_sha256"],
               "result_path": str(out / "runs" / did / "result.json"),
               "result_sha256": sha(out / "runs" / did / "result.json") if
                    (out / "runs" / did / "result.json").exists() else None,
               "trajectory_npz_sha256": result.get("trajectory_npz_sha256"),
               "predicted_signed_latent_projection": design.get("predicted_signed_latent_projection"),
               "path_metric_valid": False, "path_metric_error": None}
        if did in trajectories:
            positions, boxes, _ = trajectories[did]
            try:
                u = nonaffine_motion(positions, boxes, stage_positions)
                scored_u[did] = u
                row.update(projection(original_r, u[PATH] - baseline_u[PATH]))
                row.update(local_boundary_p(positions, sides))
                row["path_metric_valid"] = True
            except ValueError as error:
                row["path_metric_error"] = str(error)
        rows.append(row)
    by_row = {row["design_id"]: row for row in rows}
    pairs = []
    for amplitude in ("small", "large"):
        for arm in ("target", "random"):
            trials = [-1] if arm == "target" else list(range(20))
            for trial in trials:
                designs_pair = [row for row in designs if row["amplitude"] == amplitude
                                and row["arm"] == arm and row["trial"] == trial]
                if len(designs_pair) != 2 or {row["orientation"] for row in designs_pair} != \
                   {"forward", "reverse"}:
                    raise ValueError(f"Incomplete frozen orientation pair: {amplitude}/{arm}/{trial}")
                forward = next(row for row in designs_pair if row["orientation"] == "forward")
                reverse = next(row for row in designs_pair if row["orientation"] == "reverse")
                frow, rrow = by_row[forward["design_id"]], by_row[reverse["design_id"]]
                valid = bool(frow["path_metric_valid"] and rrow["path_metric_valid"])
                pair = {"amplitude": amplitude, "arm": arm, "trial": trial,
                        "forward_design_id": forward["design_id"],
                        "reverse_design_id": reverse["design_id"],
                        "pair_valid": valid,
                        "failure": None if valid else (frow["path_metric_error"] or
                            rrow["path_metric_error"] or frow["failure"] or rrow["failure"]),
                        "predicted_finite_latent_pair_effect": (
                            float(forward["predicted_signed_latent_projection"] -
                                  reverse["predicted_signed_latent_projection"]) / 2)}
                if valid:
                    pair.update(paired_projection(original_r,
                        scored_u[forward["design_id"]], scored_u[reverse["design_id"]], baseline_u))
                    pair["forward_p_boundary_fit_205_250"] = frow["p_boundary_fit_205_250"]
                    pair["reverse_p_boundary_fit_205_250"] = rrow["p_boundary_fit_205_250"]
                pairs.append(pair)
    if len(pairs) != 42:
        raise ValueError("Expected 42 frozen signed edit pairs")
    # Publish the complete physical record before any optional AE decoding.
    pd.DataFrame(rows).to_csv(out / "physical_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_results.csv", index=False)
    model_metrics, model_meta = model_paths(out, protocol, selection, trajectories,
        reference, [design["design_id"] for design in designs if design["design_id"] in trajectories])
    for row in rows:
        if row["design_id"] in model_metrics:
            row.update(model_metrics[row["design_id"]])
    actual_p = np.asarray([row.get("p_boundary_fit_205_250", np.nan) for row in rows], dtype=float)
    reconstructed_p = np.asarray([
        row.get("ae_reconstructed_p_boundary_fit_205_250", np.nan) for row in rows], dtype=float)
    ae_reconstruction = response_r2(actual_p, reconstructed_p)
    ae_diagnostics_valid = sum(bool(row.get("ae_diagnostic_valid")) for row in rows)
    amplitude_summary = []
    for amplitude in ("small", "large"):
        relevant = [row for row in pairs if row["amplitude"] == amplitude]
        target = next(row for row in relevant if row["arm"] == "target")
        random = [row for row in relevant if row["arm"] == "random"]
        good = [row for row in random if row["pair_valid"]]
        all_valid = bool(target["pair_valid"] and len(good) == 20)
        target_d = target.get("D")
        rank = (1 + sum(abs(row["D"]) >= target_d for row in good)) / 21 if all_valid else None
        amplitude_summary.append({"amplitude": amplitude,
            "target_pair_valid": target["pair_valid"],
            "random_pairs_valid": len(good), "random_pairs_total": 20,
            "target_D": target_d,
            "target_q_forward": target.get("q_forward"),
            "target_q_reverse": target.get("q_reverse"),
            "random_D_mean": float(np.mean([row["D"] for row in good])) if good else None,
            "random_D_sample_sd": float(np.std([row["D"] for row in good], ddof=1)) if len(good)>1 else None,
            "random_abs_D_max": max((abs(row["D"]) for row in good), default=None),
            "random_rank_tail_p": rank,
            "target_signed_ordering": bool(all_valid and target["q_forward"] > 0 > target["q_reverse"]),
            "correlations": [correlation(relevant, subset) for subset in ("random20", "all21")]})
    all_physical_valid = all(row["physical_valid"] for row in rows)
    all_path_valid = all(row["path_metric_valid"] for row in rows)
    small = next(row for row in amplitude_summary if row["amplitude"] == "small")
    primary_success = bool(all_physical_valid and all_path_valid and
        small["target_signed_ordering"] and small["target_D"] > small["random_abs_D_max"])
    pd.DataFrame(rows).to_csv(out / "physical_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_results.csv", index=False)
    summary = {"study": protocol["study"], "status": "collected",
        "job_id": batch["job_id"], "source": protocol["source"],
        "trajectory_id": protocol["trajectory_id"],
        "protocol_sha256": sha(out / "protocol.json"),
        "frozen_designs_sha256": sha(out / "frozen_designs.json"),
        "source_manifest_sha256": sha(out / "source_manifest.json"),
        "selection_sha256": sha(out / "selection.json"),
        "reference_sha256": sha(out / "reference.npz"),
        "counterfactual_stage_sha256": sha(out / "counterfactual_stage.npz"),
        "model_reconstructions_sha256": sha(out / "model_reconstructions.npz"),
        "correlation_declaration_sha256": sha(out / "correlation_declaration.json"),
        "run_batch_sha256": sha(out / "run_batch.json"),
        "run_complete_sha256": sha(out / "run_complete.json"),
        "physical_results_sha256": sha(out / "physical_results.csv"),
        "paired_results_sha256": sha(out / "paired_results.csv"),
        "collector_sha256": sha(Path(__file__)),
        "conditions_valid": sum(row["physical_valid"] for row in rows),
        "conditions_total": len(rows),
        "path_metrics_valid": sum(row["path_metric_valid"] for row in rows),
        "path_metrics_total": len(rows),
        "ae_diagnostics_valid": ae_diagnostics_valid,
        "ae_diagnostics_total": len(rows),
        "ae_diagnostic_failures": [{"design_id": row["design_id"],
            "error": row.get("ae_diagnostic_error") or "physical_run_invalid"}
            for row in rows if not row.get("ae_diagnostic_valid")],
        "pairs_valid": sum(row["pair_valid"] for row in pairs),
        "pairs_total": len(pairs),
        "failures": [{"design_id": row["design_id"],
                      "physical_failure": row["failure"],
                      "path_metric_error": row["path_metric_error"]}
                     for row in rows if not row["physical_valid"] or not row["path_metric_valid"]],
        "amplitudes": amplitude_summary,
        "primary_small_success": primary_success,
        "ae_reconstruction_post_fit_p": ae_reconstruction,
        "ae_model_diagnostic": model_meta,
        "interpretation": "One exposed development original, one frozen AE and thermal seed; correlations and reconstructed paths are descriptive teacher-forced diagnostics, not autonomous prediction."}
    dump(out / "summary.json", summary)
    print(json.dumps({"conditions_valid": summary["conditions_valid"],
                      "conditions_total": summary["conditions_total"],
                      "primary_small_success": primary_success,
                      "amplitudes": amplitude_summary}, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    out = parser.parse_args().output_root.resolve()
    collect(out)


if __name__ == "__main__":
    main()
