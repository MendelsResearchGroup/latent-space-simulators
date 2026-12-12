"""Freeze and verify every declared lower-p dose after the main JEPA freeze."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np

from .common import ROOT, CODE, IDS, sha, dump, read_network
from . import run as MAIN

OUT = ROOT / "notebooks/results/paper_jepa_lowt_engineering_dose_v1"
DOSES = (.5, 1., 2., 3., 4., 6., 8., 10.)
PARENT_JOB = ROOT / "notebooks/results/remote_jobs/paper_jepa_lowt_engineering_v1_main"
WAIT_TIMEOUT_SECONDS = 48 * 60 * 60


def wait_for_parent(marker: Path, phase: str) -> None:
    started = time.monotonic()
    while not marker.is_file():
        completed = PARENT_JOB / "completed.json"
        if completed.is_file():
            state = json.loads(completed.read_text())
            if state.get("exit_code") != 0:
                raise RuntimeError(f"Parent main job failed during {phase}: {state}")
            raise RuntimeError(f"Parent main job exited without {marker.name} during {phase}")
        if time.monotonic() - started > WAIT_TIMEOUT_SECONDS:
            raise TimeoutError(f"Timed out after 48 hours waiting for parent {phase}")
        time.sleep(30)


def prepare():
    if OUT.exists():
        raise FileExistsError(OUT)
    parent = MAIN.verify_freeze()
    OUT.mkdir(parents=True)
    snapshot = OUT / "source_snapshot"; snapshot.mkdir()
    shutil.copy2(Path(__file__), snapshot / "dose.py")
    shutil.copy2(CODE / "dose_protocol.json", snapshot / "dose_protocol.json")
    ranking_snapshot = snapshot / "rankings"; ranking_snapshot.mkdir()
    inputs = OUT / "frozen_inputs"; inputs.mkdir()
    conditions = []
    for index in IDS:
        info = read_network(index)
        ranking_path = MAIN.OUT / "rankings" / f"network_{index:05d}.json"
        shutil.copy2(ranking_path, ranking_snapshot / ranking_path.name)
        ranking = json.loads(ranking_path.read_text())
        radius = float(ranking["radius"])
        vector = np.asarray(ranking["vectors"]["between"], dtype=float)
        parent_network = parent["networks"][str(index)]
        if ranking["selected"]["between"] != parent_network["selected"]["between"] or \
           ranking["uniform_controls"]["between"] != parent_network["uniform_controls"]["between"] or \
           radius != parent_network["radius"] or \
           ranking["geometry_factors"]["between"] != parent_network["geometry_factors"]["between"]:
            raise ValueError(f"Ranking does not match parent freeze {index}")
        baseline = next(d for d in parent["designs"] if d["trajectory_id"] == index and d["kind"] == "baseline")
        conditions.append({"condition_id": f"node_low_{index:05d}_baseline", "trajectory_id": index,
            "dose": 0., "kind": "baseline", "trial": -1, "status": "reuse_parent",
            "parent_design_id": baseline["design_id"]})
        one_x = [d for d in parent["designs"] if d["trajectory_id"] == index and
                 d["objective"] == "between" and d["polarity"] == -1 and d["kind"] in ("top", "random")]
        if len(one_x) != 11:
            raise ValueError(f"Parent lower-p matrix incomplete {index}")
        parent_factor = ranking["geometry_factors"]["between"]
        if parent_factor is not None and parent_factor >= .2:
            for source in one_x:
                nodes = (ranking["selected"]["between"] if source["kind"] == "top" else
                         ranking["uniform_controls"]["between"][source["trial"]])
                parent_moves = [(int(node), -radius * parent_factor * vector[slot])
                                for slot, node in enumerate(nodes)]
                parent_lines, _, parent_springs = MAIN.EXPORT.edited_file(info, parent_moves, [])
                if any(abs(change["edited_k"] - change["original_k"]) > 1e-10 or
                       change.get("explicit_stiffness_edit", False) for change in parent_springs) or \
                   source["status"] != "frozen" or \
                   hashlib.sha256("".join(parent_lines).encode()).hexdigest() != source["network_sha256"]:
                    raise ValueError(f"Ranking vector does not replay parent design {source['design_id']}")
        for dose in DOSES:
            for source in one_x:
                condition_id = f"node_low_{index:05d}_{source['kind']}_{source['trial']:02d}_dose_{str(dose).replace('.', 'p')}"
                common = {"condition_id": condition_id, "design_id": condition_id, "trajectory_id": index,
                    "objective": "between_lower_dose", "kind": source["kind"], "trial": source["trial"],
                    "polarity": -1, "dose": dose, "nominal_radius": radius * dose,
                    "parent_design_id": source["design_id"]}
                nodes = (ranking["selected"]["between"] if source["kind"] == "top" else
                         ranking["uniform_controls"]["between"][source["trial"]])
                moves = [(int(node), -radius * dose * vector[slot]) for slot, node in enumerate(nodes)]
                common["requested_node_changes"] = [
                    {"node_id": node, "requested_delta_xy": move.tolist()} for node, move in moves]
                feasible, reason = MAIN.GEOMETRY.feasible_fixed_sides(info, moves)
                if not feasible:
                    conditions.append({**common, "status": "geometry_failed_requested", "failure": reason})
                    continue
                lines, node_changes, spring_changes = MAIN.EXPORT.edited_file(info, moves, [])
                if any(abs(change["edited_k"] - change["original_k"]) > 1e-10 or
                       change.get("explicit_stiffness_edit", False) for change in spring_changes):
                    raise ValueError(f"Dose unexpectedly changed K {condition_id}")
                actual_moves = [(int(change["node_id"]), np.asarray(change["actual_delta_xy"], float))
                                for change in node_changes]
                actual_feasible, actual_reason = MAIN.GEOMETRY.feasible_fixed_sides(info, actual_moves)
                if not actual_feasible:
                    conditions.append({**common, "status": "geometry_failed_rounded", "failure": actual_reason,
                                       "node_changes": node_changes, "spring_changes": spring_changes})
                    continue
                # Parent 1x is reusable only when it used the same nominal
                # amplitude.  Otherwise this study freezes an independent 1x.
                if dose == 1. and ranking["geometry_factors"]["between"] == 1. and source["status"] == "frozen":
                    expected = "".join(lines).encode()
                    if hashlib.sha256(expected).hexdigest() != source["network_sha256"]:
                        raise ValueError(f"Nominal 1x does not match parent export {source['design_id']}")
                    conditions.append({**common, "status": "reuse_parent"})
                    continue
                directory = inputs / condition_id; directory.mkdir()
                network = directory / "network.lmp"; network.write_text("".join(lines))
                full_script = info["script"].read_text()
                if full_script.count("run 299800") != 1 or full_script.count("run 20000") != 1:
                    raise ValueError(f"Unexpected exact full script {index}")
                script = directory / "in.compression"
                script.write_text(full_script.replace("run 299800", "run 10000"))
                conditions.append({**common, "status": "frozen", "node_changes": node_changes,
                    "spring_changes": spring_changes, "network_path": str(network.relative_to(OUT)),
                    "network_sha256": sha(network), "script_path": str(script.relative_to(OUT)),
                    "script_sha256": sha(script)})
    if len(conditions) != 3560:
        raise ValueError(f"Dose denominator changed: {len(conditions)}")
    dump(snapshot / "manifest.json", {
        "dose.py": sha(snapshot / "dose.py"),
        "dose_protocol.json": sha(snapshot / "dose_protocol.json"),
        "rankings": {str(index): sha(ranking_snapshot / f"network_{index:05d}.json") for index in IDS}})
    dump(OUT / "frozen_conditions.json", {"dose_protocol_sha256": sha(CODE / "dose_protocol.json"),
        "parent_frozen_designs_sha256": sha(MAIN.OUT / "frozen_designs.json"), "conditions": conditions,
        "dose_source_snapshot_manifest_sha256": sha(snapshot / "manifest.json"),
        "ranking_sha256": {str(index): sha(MAIN.OUT / "rankings" / f"network_{index:05d}.json") for index in IDS},
        "ranking_snapshots": {str(index): json.loads((MAIN.OUT / "rankings" / f"network_{index:05d}.json").read_text())
                              for index in IDS},
        "code_sha256": {"dose.py": sha(Path(__file__)), "run.py": sha(CODE / "run.py"),
                        "common.py": sha(CODE / "common.py")}})
    dump(OUT / "global_freeze.json", {"status": "globally_frozen_before_new_lammps",
        "conditions_total": len(conditions), "frozen_conditions_sha256": sha(OUT / "frozen_conditions.json"),
        "feasible_new": sum(row["status"] == "frozen" for row in conditions),
        "reused": sum(row["status"] == "reuse_parent" for row in conditions),
        "geometry_failed": sum(row["status"].startswith("geometry_failed") for row in conditions),
        "host": platform.node()})


def verify_freeze():
    receipt = json.loads((OUT / "global_freeze.json").read_text())
    frozen = json.loads((OUT / "frozen_conditions.json").read_text())
    if receipt["status"] != "globally_frozen_before_new_lammps" or \
       receipt["frozen_conditions_sha256"] != sha(OUT / "frozen_conditions.json") or \
       len(frozen["conditions"]) != 3560:
        raise ValueError("Dose global freeze changed")
    expected_code = {"dose.py": sha(Path(__file__)), "run.py": sha(CODE / "run.py"),
                     "common.py": sha(CODE / "common.py")}
    if frozen["dose_protocol_sha256"] != sha(CODE / "dose_protocol.json") or \
       frozen["parent_frozen_designs_sha256"] != sha(MAIN.OUT / "frozen_designs.json") or \
       frozen["code_sha256"] != expected_code:
        raise ValueError("Dose protocol, code, or parent freeze changed")
    snapshot = OUT / "source_snapshot"
    snapshot_manifest = json.loads((snapshot / "manifest.json").read_text())
    expected_snapshot = {"dose.py": sha(snapshot / "dose.py"),
        "dose_protocol.json": sha(snapshot / "dose_protocol.json"),
        "rankings": {str(index): sha(snapshot / "rankings" / f"network_{index:05d}.json") for index in IDS}}
    if frozen["dose_source_snapshot_manifest_sha256"] != sha(snapshot / "manifest.json") or \
       snapshot_manifest != expected_snapshot:
        raise ValueError("Dose source snapshot changed")
    for index in IDS:
        if frozen["ranking_sha256"][str(index)] != sha(MAIN.OUT / "rankings" / f"network_{index:05d}.json"):
            raise ValueError(f"Dose parent ranking changed {index}")
        if frozen["ranking_snapshots"][str(index)] != json.loads(
                (MAIN.OUT / "rankings" / f"network_{index:05d}.json").read_text()):
            raise ValueError(f"Dose parent ranking snapshot changed {index}")
    for row in frozen["conditions"]:
        if row["status"] == "frozen" and (sha(OUT / row["network_path"]) != row["network_sha256"] or
                                           sha(OUT / row["script_path"]) != row["script_sha256"]):
            raise ValueError(f"Dose frozen input changed {row['condition_id']}")
    return frozen


def verify():
    started = time.monotonic(); frozen = verify_freeze()
    parent_completion = json.loads((MAIN.OUT / "physical_completion.json").read_text())
    if parent_completion.get("status") != "completed" or \
       parent_completion.get("frozen_designs_sha256") != frozen["parent_frozen_designs_sha256"] or \
       parent_completion.get("results_sha256") != sha(MAIN.OUT / "physical_results.json"):
        raise ValueError("Parent physical results are absent or unauthenticated")
    parent_rows = {row["design_id"]: row for row in json.loads((MAIN.OUT / "physical_results.json").read_text())}
    (OUT / "physics").mkdir(exist_ok=False); results = []
    freeze_sha = sha(OUT / "frozen_conditions.json")
    for index in IDS:
        network_rows = [row for row in frozen["conditions"] if row["trajectory_id"] == index]
        for row in network_rows:
            if row["status"] == "reuse_parent":
                source = parent_rows[row["parent_design_id"]]
                results.append({**row, "valid": source["valid"],
                                "geometry_valid": source.get("geometry_valid", source["valid"]),
                                "p_boundary_fit_10_50": source.get("p_boundary_fit_10_50"),
                                "trajectory_sha256": source.get("trajectory_sha256"),
                                "reused_parent_result": True})
            elif row["status"] != "frozen":
                results.append({**row, "valid": False, "reused_parent_result": False})
        new = [row for row in network_rows if row["status"] == "frozen"]
        sides = {key: np.asarray(value, dtype=int) for key, value in
                 json.loads((MAIN.OUT / "frozen_designs.json").read_text())["networks"][str(index)]["fixed_side_indices"].items()}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(MAIN.run_one, row, sides, freeze_sha, OUT): row for row in new}
            for future in concurrent.futures.as_completed(futures):
                source = futures[future]; result = {**source, **future.result()}
                results.append(result); print(result["design_id"], result["status"], flush=True)
        dump(OUT / f"progress_{index:05d}.json", results)
    if len(results) != 3560:
        raise ValueError(f"Dose result denominator changed: {len(results)}")
    originals = {row["trajectory_id"]: row for row in results if row["kind"] == "baseline" and row["valid"]}
    for row in results:
        original = originals.get(row["trajectory_id"])
        row["delta_p"] = row.get("p_boundary_fit_10_50") - original["p_boundary_fit_10_50"] \
            if row["valid"] and original else None
    summary = []
    one_x = {(row["trajectory_id"], row["kind"], row["trial"]): row for row in results
             if row.get("dose") == 1. and row["kind"] in ("top", "random")}
    for dose in DOSES:
        guided_rows = [row for row in results if row.get("dose") == dose and row["kind"] == "top"]
        guided = [row for row in guided_rows if row["valid"] and row["delta_p"] is not None]
        controls = [row for row in results if row.get("dose") == dose and row["kind"] == "random"]
        valid_controls = [row for row in controls if row["valid"] and row["delta_p"] is not None]
        paired = [(row, one_x.get((row["trajectory_id"], row["kind"], row["trial"]))) for row in guided]
        paired = [(row, base) for row, base in paired if base and base["valid"] and base["delta_p"] is not None]
        previous_dose = DOSES[DOSES.index(dose) - 1] if DOSES.index(dose) else None
        previous = {(row["trajectory_id"], row["kind"], row["trial"]): row for row in results
                    if previous_dose is not None and row.get("dose") == previous_dose and row["kind"] == "top"}
        adjacent = [(row, previous.get((row["trajectory_id"], row["kind"], row["trial"]))) for row in guided]
        adjacent = [(row, base) for row, base in adjacent if base and base["valid"] and base["delta_p"] is not None]
        complete_control_sets = 0; beats_control = 0; beats_control_abs = 0
        for row in guided:
            cohort = [control for control in valid_controls if control["trajectory_id"] == row["trajectory_id"]]
            if len(cohort) == 10:
                complete_control_sets += 1
                beats_control += row["delta_p"] < float(np.median([control["delta_p"] for control in cohort]))
                beats_control_abs += abs(row["delta_p"]) > float(np.median([abs(control["delta_p"]) for control in cohort]))
        positive_ids = {index for index, row in originals.items() if row["p_boundary_fit_10_50"] > 0}
        positive_guided = [row for row in guided if row["trajectory_id"] in positive_ids]
        summary.append({"dose": dose, "nominal_amplitude_fraction_mean_rest": .05 * dose,
            "guided_lowered_p": sum(row["delta_p"] < 0 for row in guided),
            "guided_valid": len(guided), "guided_total": len(guided_rows),
            "controls_valid": len(valid_controls), "controls_total": len(controls),
            "complete_10_control_sets": complete_control_sets,
            "guided_lower_than_control_median": int(beats_control),
            "guided_larger_abs_than_control_median": int(beats_control_abs),
            "median_guided_delta_p": float(np.median([row["delta_p"] for row in guided])) if guided else None,
            "original_positive_total": len(positive_ids),
            "positive_original_guided_valid": len(positive_guided),
            "positive_to_negative": sum(row["p_boundary_fit_10_50"] < 0 for row in positive_guided),
            "paired_further_than_1x_success": sum(row["delta_p"] < base["delta_p"] for row, base in paired),
            "paired_further_than_1x_valid": len(paired),
            "paired_delta_minus_1x_median": float(np.median([row["delta_p"] - base["delta_p"]
                                                               for row, base in paired])) if paired else None,
            "adjacent_lower_dose": previous_dose,
            "adjacent_decreased_p": sum(row["delta_p"] < base["delta_p"] for row, base in adjacent),
            "adjacent_pair_valid": len(adjacent),
            "adjacent_delta_median": float(np.median([row["delta_p"] - base["delta_p"]
                                                        for row, base in adjacent])) if adjacent else None,
            "geometry_failed": sum(row["status"].startswith("geometry_failed") for row in guided_rows)})
    dump(OUT / "physical_results.json", sorted(results, key=lambda row: row["condition_id"]))
    dump(OUT / "physical_completion.json", {"status": "completed", "valid": sum(r["valid"] for r in results),
        "total": len(results), "geometry_valid": sum(r.get("geometry_valid", False) for r in results),
        "status_counts": {status: sum(r.get("status") == status for r in results)
                          for status in sorted({r.get("status") for r in results})},
        "summary": summary, "results_sha256": sha(OUT / "physical_results.json"),
        "frozen_conditions_sha256": freeze_sha, "elapsed_seconds": time.monotonic() - started})


def all_phases():
    # Freeze the full nominal dose matrix as soon as the parent rankings are
    # globally frozen, independently of every physical response.
    wait_for_parent(MAIN.OUT / "global_freeze.json", "global freeze")
    prepare()
    wait_for_parent(MAIN.OUT / "physical_completion.json", "physical completion")
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("action", choices=("prepare", "verify", "all")); args = parser.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "verify": verify()
    else: all_phases()
