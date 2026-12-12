"""Stage five-network batches of the fixed lower-p dose matrix without physics."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import ROOT, CODE, OUT, MANIFEST, MODEL, IDS, DOSES, sha, dump, load_module, parent_for, check_inputs, verify_snapshot

OLD = ROOT / "hpc/experiments/ae40_matched_inter_direction_v1"
EXPANDED = ROOT / "hpc/experiments/ae40_matched_inter_direction_expand30_v1"
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"), str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_fixedk40"), str(OLD)]
old_rank = load_module("dose_prior_rank", OLD / "rank.py")
expanded_rank = load_module("dose_expanded_rank", EXPANDED / "rank.py")
exporter = load_module("dose_fixed_k_export", ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/export_design.py")
fixed = load_module("dose_fixed_side_geometry", ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/prepare.py")


def parents_for(index: int, cache: dict):
    name, path = parent_for(index)
    if name not in cache:
        frozen = json.loads((path / "frozen_designs.json").read_text())
        effects = pd.read_csv(path / "physical_effects.csv")
        replay = json.loads((path / "baseline_replay.json").read_text())
        if not all(bool(row["valid"]) for row in replay.values()):
            raise ValueError(f"Parent baseline replay invalid: {name}")
        cache[name] = (frozen, effects, replay)
    return name, path, *cache[name]


def parent_condition(index, kind, trial, parent_path, parent_design, dose):
    result_path = parent_path / "runs" / parent_design["design_id"] / "result.json"
    result = json.loads(result_path.read_text())
    curve_path = parent_path / "runs" / parent_design["design_id"] / "curve_0_50.csv"
    if not result["valid"] or result["status"] != "completed" or \
       result["design_id"] != parent_design["design_id"] or \
       result["curve_sha256"] != sha(curve_path):
        raise ValueError(f"Invalid reused parent physical result {parent_design['design_id']}")
    return {"condition_id": f"node_low_{index:05d}_d{int(dose * 100):03d}_{kind}{'' if trial < 0 else trial}",
            "trajectory_id": index, "dose": dose, "kind": kind, "trial": trial,
            "polarity": 0 if kind == "baseline" else -1,
            "status": "reused_baseline" if kind == "baseline" else "reused_lambda1",
            "feasible": True, "infeasible_reason": None,
            "parent_design_id": parent_design["design_id"],
            "parent_result_path": str(result_path.relative_to(ROOT)),
            "parent_result_sha256": sha(result_path),
            "parent_curve_path": str(curve_path.relative_to(ROOT)),
            "parent_curve_sha256": sha(curve_path),
            "network_path": str((parent_path / parent_design["network_path"]).relative_to(ROOT)),
            "network_sha256": parent_design["network_sha256"],
            "script_path": str((parent_path / parent_design["script_path"]).relative_to(ROOT)),
            "script_sha256": parent_design["script_sha256"],
            "p_boundary_fit_10_50": result["p_boundary_fit_10_50"],
            "conditional_ae_delta_q": parent_design["conditional_ae_delta_q"] if kind == "top" else None}


def stage_one(index: int, cache: dict, manifest: dict):
    name, parent_path, parent_frozen, effects, replay = parents_for(index, cache)
    if index not in manifest["split"]["heldout_development"] or index >= 120:
        raise ValueError(f"Evaluation original outside declared development cohort: {index}")
    parent_network = parent_frozen["networks"][str(index)]
    if parent_network["status"] != "frozen" or parent_network["geometry_factor"] != 1.0 or \
       parent_network["source_trajectory_sha256"] != manifest["datasets"]["node_low"]["records"][index]["trajectory_sha256"]:
        raise ValueError(f"Parent source or λ=1 amplitude changed: {index}")
    rank = old_rank if index < 90 else expanded_rank
    info, bundle, sim = rank.load_rank_inputs(index)
    selection_path = parent_path / "stage1" / f"network_{index:05d}" / "selection.json"
    selection = json.loads(selection_path.read_text())
    if sha(selection_path) != parent_network["rank_selection_sha256"] or \
       selection["model_sha256"] != sha(MODEL) or \
       selection["network_sha256"] != sha(info["network"]) or \
       selection["calibration_sha256"] != sha(ROOT / "notebooks/results/ae40_matched_inter_direction_v1/calibration.json") or \
       set(map(int, selection["directions"])) != {1, 5, 10, 20, 50}:
        raise ValueError(f"Parent frozen selection/calibration mismatch {index}")
    parent_designs = {(d["kind"], d["trial"], d["polarity"]): d for d in parent_frozen["designs"]
                      if d["trajectory_id"] == index}
    if len(parent_designs) != 23:
        raise ValueError(f"Parent design matrix incomplete {index}")
    base = parent_designs[("baseline", -1, 0)]
    if sha(parent_path / base["network_path"]) != sha(info["network"]) or \
       not replay[str(index)]["valid"]:
        raise ValueError(f"Pristine parent baseline changed {index}")
    top = parent_designs[("top", -1, -1)]
    if top["node_ids"] != selection["selected_item_ids"]["node"] or \
       top["node_ids"] != parent_network["top_node_ids"]:
        raise ValueError(f"Parent guided nodes changed {index}")
    top_vectors = np.asarray(top["requested_delta_xy"], dtype=float)
    if len(top_vectors) == 0 or not np.isfinite(top_vectors).all():
        raise ValueError(f"Parent guided vectors invalid {index}")
    # Bounded λ=1 export parity: reuse the prior bytes, do not regenerate physical work.
    original_lines, _, _ = exporter.edited_file(info, list(zip(top["node_ids"], top_vectors)), [])
    if __import__("hashlib").sha256("".join(original_lines).encode()).hexdigest() != top["network_sha256"]:
        raise ValueError(f"Parent λ=1 guided export parity failed {index}")
    groups = [("top", -1, top)] + [("random", trial, parent_designs[("random", trial, -1)])
                                      for trial in range(10)]
    for kind, trial, design in groups:
        expected_nodes = parent_network["top_node_ids"] if kind == "top" else parent_network["random_node_groups"][trial]
        if design["node_ids"] != expected_nodes or \
           not np.array_equal(np.asarray(design["requested_delta_xy"], dtype=float), top_vectors):
            raise ValueError(f"Parent ordered control vectors/groups changed {index}:{kind}:{trial}")
        if sha(parent_path / design["network_path"]) != design["network_sha256"] or \
           sha(parent_path / design["script_path"]) != design["script_sha256"]:
            raise ValueError(f"Parent frozen export changed {index}:{kind}:{trial}")
    prior_effects = effects.loc[effects.trajectory_id.eq(index) & effects.polarity.eq(-1)]
    if len(prior_effects) != 11 or not prior_effects.valid.all():
        raise ValueError(f"Parent λ=1 effects incomplete {index}")

    conditions = [parent_condition(index, "baseline", -1, parent_path, base, 0)]
    source_script = info["script"].read_text()
    if source_script.count("run 299800") != 1 or source_script.count("run 20000") != 1 or \
       f'velocity all create 1e-07 {info["record"]["thermal_seed"]}' not in source_script:
        raise ValueError(f"Original thermal script changed {index}")
    modified_script = source_script.replace("run 299800", "run 10000")
    if sha(parent_path / top["script_path"]) != __import__("hashlib").sha256(modified_script.encode()).hexdigest():
        raise ValueError(f"Parent verification script parity failed {index}")
    mean_rest = float(np.mean([row[2] for row in info["coeff"].values()]))
    base_radius = .05 * mean_rest
    for dose in DOSES:
        for kind, trial, parent_design in groups:
            if dose == 1:
                condition = parent_condition(index, kind, trial, parent_path, parent_design, dose)
                condition.update(requested_max_fraction_mean_rest=.05,
                                 requested_max_displacement=base_radius,
                                 parent_study=name)
                conditions.append(condition)
                continue
            condition_id = f"node_low_{index:05d}_d{int(dose * 100):03d}_{kind}{'' if trial < 0 else trial}"
            vectors = np.asarray(parent_design["requested_delta_xy"], dtype=float) * dose
            moves = list(zip(parent_design["node_ids"], vectors))
            condition = {"condition_id": condition_id, "trajectory_id": index,
                         "dose": dose, "kind": kind, "trial": trial, "polarity": -1,
                         "parent_study": name, "parent_design_id": parent_design["design_id"],
                         "parent_design_network_sha256": parent_design["network_sha256"],
                         "node_ids": parent_design["node_ids"],
                         "requested_delta_xy": vectors.tolist(),
                         "requested_max_fraction_mean_rest": .05 * dose,
                         "requested_max_displacement": base_radius * dose}
            okay, reason = fixed.feasible_fixed_sides(info, moves)
            if not okay:
                condition.update(status="new_infeasible", feasible=False,
                                 infeasible_reason=reason, conditional_ae_delta_q=None)
                conditions.append(condition)
                continue
            lines, node_changes, spring_changes = exporter.edited_file(info, moves, [])
            rounded_moves = [(change["node_id"], np.asarray(change["actual_delta_xy"], dtype=float))
                             for change in node_changes]
            rounded_ok, rounded_reason = fixed.feasible_fixed_sides(info, rounded_moves)
            if not rounded_ok:
                condition.update(status="new_infeasible", feasible=False,
                                 infeasible_reason=f"rounded_export_{rounded_reason}",
                                 conditional_ae_delta_q=None)
                conditions.append(condition)
                continue
            directory = OUT / "frozen_inputs" / condition_id
            directory.mkdir(parents=True, exist_ok=False)
            network = directory / "network.lmp"
            script = directory / "in.compression"
            network.write_text("".join(lines))
            script.write_text(modified_script)
            if any(abs(change["edited_k"] - change["original_k"]) > 1e-10 for change in spring_changes):
                raise ValueError(f"Physical spring K changed {condition_id}")
            condition.update(status="new_feasible", feasible=True, infeasible_reason=None,
                             node_changes=node_changes, spring_changes=spring_changes,
                             network_path=str(network.relative_to(OUT)), network_sha256=sha(network),
                             script_path=str(script.relative_to(OUT)), script_sha256=sha(script))
            if kind == "top":
                actual = np.zeros_like(info["atoms"])
                for change in node_changes:
                    actual[change["node_id"]] = change["actual_delta_xy"]
                q = float(rank.score_edit(bundle, sim, info["atoms"],
                                          torch.as_tensor(actual, dtype=torch.float64),
                                          selection["directions"]).detach())
                condition["conditional_ae_delta_q"] = q - float(base["conditional_ae_q"])
            else:
                condition["conditional_ae_delta_q"] = None
            conditions.append(condition)
    if len(conditions) != 89:
        raise ValueError(f"Incomplete staged conditions for {index}")
    staged = OUT / "stage" / f"network_{index:05d}.json"
    dump(staged, {"trajectory_id": index, "parent_study": name,
                  "rank_selection_sha256": sha(selection_path),
                  "source_network_sha256": sha(info["network"]),
                  "source_trajectory_sha256": info["record"]["trajectory_sha256"],
                  "thermal_seed": info["record"]["thermal_seed"],
                  "fixed_side_indices": parent_network["original_fixed_side_indices"],
                  "top_node_ids": parent_network["top_node_ids"],
                  "random_node_groups": parent_network["random_node_groups"],
                  "conditions": conditions})
    receipt = {"trajectory_id": index, "status": "staged_no_physics",
               "job_id": os.environ.get("PBS_JOBID"),
               "protocol_sha256": sha(CODE / "protocol.json"),
               "stage_sha256": sha(staged),
               "conditions_total": 89,
               "new_feasible": sum(c["status"] == "new_feasible" for c in conditions),
               "new_infeasible": sum(c["status"] == "new_infeasible" for c in conditions)}
    dump(OUT / "stage" / f"network_{index:05d}_receipt.json", receipt)
    del info, bundle, sim
    return receipt


def main(batch: list[int]):
    check_inputs()
    verify_snapshot()
    if len(batch) != 5 or batch != list(range(batch[0], batch[0] + 5)) or \
       batch[0] not in range(80, 120, 5):
        raise ValueError(f"Unexpected five-network stage batch: {batch}")
    if (OUT / "global_freeze.json").exists():
        raise FileExistsError("Global freeze already completed")
    torch.set_num_threads(4)
    manifest = json.loads(MANIFEST.read_text())
    cache = {}
    for index in batch:
        receipt_path = OUT / "stage" / f"network_{index:05d}_receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["stage_sha256"] != sha(OUT / "stage" / f"network_{index:05d}.json"):
                raise ValueError(f"Preexisting stage receipt changed {index}")
        else:
            receipt = stage_one(index, cache, manifest)
        print(index, receipt["new_feasible"], receipt["new_infeasible"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    options = parser.parse_args()
    main([int(value) for value in options.batch.split(":")])
