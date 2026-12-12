"""Verify the globally frozen thermal designs on the PC."""
from __future__ import annotations

import concurrent.futures
import json
from itertools import product
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from hpc.experiments.spatial_jepa_engineering_v1.run_v3 import (
    CODE, HORIZON, OUT, P, ROOT, checked, dump, original_atoms, parse_lammps_data, sha,
)
from auxetic.thermal import read_lammps_dump
from hpc.experiments.ml_only_engineering.thermal_metric import frame_time_ols_p_ratio
from lss.engineering.planarity import PlanarConstraints

FREEZE = OUT / "global_freeze.json"
OPT_JOB = ROOT / "notebooks/results/remote_jobs/spatial_jepa_engineering_v1_optimize_v3"
LMP = Path(P["physics"]["lammps"])


def freeze_gate():
    print("Waiting for the complete global design freeze", flush=True)
    while not FREEZE.exists():
        completed = OPT_JOB / "completed.json"
        if completed.exists():
            raise RuntimeError(f"Optimizer exited without a global freeze: {completed.read_text()}")
        time.sleep(300)
    frozen = json.loads(FREEZE.read_text())
    checked(OUT / "frozen_protocol.json", frozen["frozen_protocol_sha256"])
    for name, digest in frozen["code_sha256"].items():
        checked(CODE / name, digest)
    checked(LMP, P["physics"]["lammps_sha256"])
    designs = frozen["designs"]
    keys = {(d["source"], d["id"], d["arm"], d.get("direction")) for d in designs}
    expected = {(source, ident, "original", None)
                for source, ident in product(P["sources"], P["ids"])}
    expected.update(product(P["sources"], P["ids"], P["models"], P["optimizer"]["directions"]))
    if len(designs) != P["final_designs"] or keys != expected:
        raise ValueError("Unexpected globally frozen design identities")
    for design in designs:
        if design["status"] == "frozen":
            checked(OUT / design["network"], design["network_sha256"])
            if [entry["seed"] for entry in design["scripts"]] != [
                    base + 1 + design["id"] for base in P["physics"]["thermal_seed_bases"]]:
                raise ValueError(f"Seed matrix differs for {design['condition']}")
            for entry in design["scripts"]:
                checked(OUT / entry["path"], entry["sha256"])
    return designs


def geometry_audit(positions, boxes, network):
    lines = network.read_text().splitlines(keepends=True)
    _, bonds = parse_lammps_data(lines)
    atoms, _ = original_atoms(lines, positions.shape[1])
    lengths = boxes[:, [1, 3]] - boxes[:, [0, 2]]
    planar = PlanarConstraints(atoms, np.array(list(bonds), dtype=int).T, lengths[0], .05)
    shifts = np.asarray(list(product((-1, 0, 1), repeat=2)))
    first_bad = None
    bad_frames = 0
    for index, (position, box) in enumerate(zip(positions, lengths)):
        planar.box = box
        planar.shifts = shifts * box
        winding = np.round((position[planar.edges[:, 1]] - position[planar.edges[:, 0]]) / box)
        if np.any(winding != planar.images):
            reason = "Periodic edge winding changed"
        elif len(planar.violating_pairs(position, enforce_clearance=False)):
            reason = "Physical spring crossing or overlap"
        else:
            continue
        bad_frames += 1
        if first_bad is None:
            first_bad = {"frame": index, "reason": reason}
    return {"geometry_valid": first_bad is None, "geometry_first_bad": first_bad,
            "geometry_bad_frames": bad_frames, "geometry_frames_checked": len(positions)}


def replay(design, seed, entry, freeze_sha):
    result = {key: design[key] for key in ("source", "id", "condition", "temperature_K", "arm")}
    result.update(direction=design.get("direction"), seed=seed, valid=False,
                  frozen_design_sha256=freeze_sha, valid_frames=0, total_frames=HORIZON+1,
                  predicted_p=design.get("predicted_p"),
                  predicted_original_p=design.get("predicted_original_p"),
                  max_displacement=design.get("max_displacement"))
    if design["status"] != "frozen":
        return {**result, "status": "design_failed", "reason": design["reason"]}
    directory = OUT / "physics" / f"{design['condition']}_seed_{seed}"
    directory.mkdir(exist_ok=False)
    network = directory / "network.lmp"
    script = directory / "in.compression"
    shutil.copyfile(OUT / design["network"], network)
    shutil.copyfile(OUT / entry["path"], script)
    checked(network, design["network_sha256"])
    checked(script, entry["sha256"])
    result.update(network_sha256=design["network_sha256"], script_sha256=entry["sha256"])
    started = time.monotonic()
    try:
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            process = subprocess.run([str(LMP), "-screen", "none", "-in", "in.compression"],
                                     cwd=directory, stdout=stdout, stderr=stderr, timeout=600,
                                     env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                          "MKL_NUM_THREADS": "1", "LSS_LAMMPS_THREADS": "1"})
        if process.returncode:
            raise RuntimeError(f"LAMMPS exit {process.returncode}")
        path = directory / "trajectory.lammpstrj"
        frames = read_lammps_dump(path)
        if [frame["step"] for frame in frames] != list(range(0, 40_001, 200)):
            raise ValueError("Unexpected LAMMPS frame count or cadence")
        positions = np.stack([frame["positions"] for frame in frames])
        boxes = np.array([frame["box"] for frame in frames])
        if not np.isfinite(positions).all() or not np.isfinite(boxes).all():
            raise ValueError("Nonfinite physical positions or boxes")
        result.update(geometry_audit(positions, boxes, network))
        fit = frame_time_ols_p_ratio(positions, design["sides"])
        axial = float(fit["fitted_axial_total_strain"])
        valid = fit["valid"] and axial <= -.001 and result["geometry_valid"]
        result.update(status="completed", valid=bool(valid), valid_frames=int(fit["valid_frames"]),
                      reason=None if valid else ("geometry_invalid" if not result["geometry_valid"]
                                                  else "physical_p_invalid"),
                      measured_p=float(fit["p_ratio"]) if fit["valid"] else None,
                      fitted_axial_total_strain=axial if np.isfinite(axial) else None,
                      trajectory_sha256=sha(path))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result.update(status="physics_failed", reason=f"{type(error).__name__}: {error}")
    result["seconds"] = time.monotonic() - started
    dump(directory / "result.json", result)
    return result


def mean_sd(values):
    return {"mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def summarize(rows, designs):
    baseline = {(r["source"], r["id"], r["seed"]): r for r in rows if r["arm"] == "original"}
    paired = []
    for row in rows:
        if row["arm"] == "original":
            continue
        original = baseline[row["source"], row["id"], row["seed"]]
        sign = 1 if row["direction"] == "raise" else -1
        row["paired_valid"] = row["valid"] and original["valid"]
        row["original_p"] = original.get("measured_p")
        row["delta_p"] = row["measured_p"] - original["measured_p"] if row["paired_valid"] else None
        row["predicted_delta_p"] = (row["predicted_p"] - row["predicted_original_p"]
                                    if row["predicted_p"] is not None else None)
        row["direction_hit"] = bool(row["paired_valid"] and sign * row["delta_p"] > 0)
        row["new_negative"] = bool(row["paired_valid"] and original["measured_p"] >= 0 and row["measured_p"] < 0)
        paired.append(row)
    per_design = []
    for design in designs:
        matches = [r for r in rows if r["condition"] == design["condition"]]
        valid = [r for r in matches if r["valid"]]
        pairs = [r for r in matches if r.get("paired_valid")]
        per_design.append({"source": design["source"], "id": design["id"], "arm": design["arm"],
                           "direction": design.get("direction"), "temperature_K": design["temperature_K"],
                           "predicted_p": design.get("predicted_p"),
                           "predicted_original_p": design.get("predicted_original_p"),
                           "physical_p_thermal": mean_sd([r["measured_p"] for r in valid]),
                           "delta_p_thermal": mean_sd([r["delta_p"] for r in pairs]),
                           "direction_hits": sum(r["direction_hit"] for r in pairs),
                           "new_negative_realizations": sum(r["new_negative"] for r in pairs),
                           "valid": len(valid), "paired_valid": len(pairs), "total": len(matches)})
    source_summary = []
    for source, arm, direction in product(P["sources"], P["models"], P["optimizer"]["directions"]):
        matches = [r for r in paired if (r["source"], r["arm"], r["direction"]) == (source, arm, direction)]
        valid = [r for r in matches if r["paired_valid"]]
        network_means = [r["delta_p_thermal"]["mean"] for r in per_design
                         if (r["source"], r["arm"], r["direction"]) == (source, arm, direction)
                         and r["paired_valid"] == 3]
        source_summary.append({"source": source, "arm": arm, "direction": direction,
                               "valid_pairs": len(valid), "total_pairs": len(matches),
                               "direction_hits": sum(r["direction_hit"] for r in valid),
                               "new_negative_realizations": sum(r["new_negative"] for r in valid),
                               "complete_thermal_networks": len(network_means),
                               "total_networks": len(P["ids"]),
                               "network_direction_hits": sum(
                                   (1 if direction == "raise" else -1) * value > 0 for value in network_means),
                               "network_mean_delta_p": mean_sd(network_means),
                               "predicted_vs_measured_delta_mae": float(np.mean(
                                   [abs(r["delta_p"] - r["predicted_delta_p"]) for r in valid])) if valid else None})
    comparison = []
    for source, direction in product(P["sources"], P["optimizer"]["directions"]):
        matches = {(r["id"], r["seed"], r["arm"]): r for r in paired
                   if r["source"] == source and r["direction"] == direction}
        differences = []
        by_network = {ident: [] for ident in P["ids"]}
        orientation = 1 if direction == "raise" else -1
        for ident, base in product(P["ids"], P["physics"]["thermal_seed_bases"]):
            seed = base + 1 + ident
            warm, jepa = (matches[ident, seed, arm] for arm in ("warm_ae", "spatial_jepa"))
            if warm["paired_valid"] and jepa["paired_valid"]:
                value = orientation * (jepa["delta_p"] - warm["delta_p"])
                differences.append(value)
                by_network[ident].append(value)
        network_differences = [float(np.mean(values)) for values in by_network.values()
                               if len(values) == len(P["physics"]["thermal_seed_bases"])]
        comparison.append({"network_valid": len(network_differences), "network_total": len(P["ids"]),
                           "jepa_more_effective_networks": sum(value > 0 for value in network_differences),
                           "jepa_minus_warm_network_signed_effect": mean_sd(network_differences),
                           "source": source, "direction": direction, "valid": len(differences),
                           "total": len(P["ids"]) * len(P["physics"]["thermal_seed_bases"]),
                           "jepa_more_effective": sum(value > 0 for value in differences),
                           "jepa_minus_warm_signed_effect": mean_sd(differences)})
    return {"per_design": per_design, "source_summary": source_summary, "comparison": comparison}


def main():
    designs = freeze_gate()
    started = time.monotonic()
    freeze_sha = sha(FREEZE)
    physics = OUT / "physics"
    physics.mkdir(exist_ok=False)
    rows = []
    jobs = [(design, base+1+design["id"], entry)
            for design in designs
            for base, entry in zip(P["physics"]["thermal_seed_bases"], design.get("scripts", [None]*3))]
    if len(jobs) != P["final_simulations"]:
        raise ValueError("Wrong condition count")
    with concurrent.futures.ThreadPoolExecutor(max_workers=P["physics"]["workers"]) as pool:
        futures = [pool.submit(replay, design, seed, entry, freeze_sha) for design, seed, entry in jobs]
        for task in concurrent.futures.as_completed(futures):
            row = task.result()
            rows.append(row)
            print(row["condition"], row["seed"], row["valid"], row.get("reason"), flush=True)
    rows.sort(key=lambda row: (row["condition"], row["seed"]))
    summary = summarize(rows, designs)
    dump(OUT / "condition_results.json", rows)
    dump(OUT / "completed.json", {**summary, "valid": sum(row["valid"] for row in rows), "total": len(rows),
                                 "frozen_designs_sha256": freeze_sha,
                                 "conditions_sha256": sha(OUT / "condition_results.json"),
                                 "host": platform.node(), "environment": sys.executable, "pid": os.getpid(),
                                 "elapsed_seconds": time.monotonic() - started,
                                 "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20})


if __name__ == "__main__":
    main()
