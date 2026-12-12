"""Collect all declared early-response edits, failures and replay checks."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"hpc/experiments/mini_temperature200_frames500")]
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_physical import dump, parse_lammps_data, sha
from select_rc_node_geometry import original_atoms

OUT = ROOT/"notebooks/results/mini_temperature200_rc40_early"
MANIFEST = ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json"


def geometry(design):
    path = OUT/"runs"/design["design_id"]/"trajectory_0_50.npz"
    if not path.exists():
        return {"geometry_valid":False,"geometry_failure":"No saved trajectory","geometry_frames_checked":0}
    with np.load(path) as data:
        positions,boxes = data["positions"][:,:,:2],data["boxes"][:,:4]
    lines = (OUT/design["network_path"]).read_text().splitlines(keepends=True)
    _,bonds = parse_lammps_data(lines)
    reference,_ = original_atoms(lines,positions.shape[1])
    edges = np.asarray(list(bonds),dtype=int).T
    initial_box = np.array([boxes[0,1]-boxes[0,0],boxes[0,3]-boxes[0,2]])
    planar = PlanarConstraints(reference,edges,initial_box,.05)
    for frame,(position,bounds) in enumerate(zip(positions,boxes)):
        box = np.array([bounds[1]-bounds[0],bounds[3]-bounds[2]])
        planar.box = box
        planar.shifts = np.asarray(list(product((-1,0,1),repeat=2)))*box
        winding = np.round((position[planar.edges[:,1]]-position[planar.edges[:,0]])/box)
        if np.any(winding!=planar.images):
            return {"geometry_valid":False,"geometry_failure":"Periodic edge winding changed",
                    "geometry_first_bad_frame":frame,"geometry_frames_checked":frame+1}
        bad = planar.violating_pairs(position,enforce_clearance=False)
        if len(bad):
            return {"geometry_valid":False,"geometry_failure":"Physical spring crossing or overlap",
                    "geometry_first_bad_frame":frame,"geometry_bad_pair_count":len(bad),
                    "geometry_frames_checked":frame+1}
    return {"geometry_valid":True,"geometry_failure":None,"geometry_frames_checked":51}


def baseline_check(design_id):
    manifest = json.loads(MANIFEST.read_text())
    source = manifest["datasets"]["stiffness_low"]["records"][119]
    original = torch.load(source["trajectory_path"],map_location="cpu",weights_only=False)[:51]
    original_pos = np.stack([graph.x[:,:2].detach().cpu().numpy() for graph in original])
    original_box = np.asarray([[graph.box.x1,graph.box.x2,graph.box.y1,graph.box.y2] for graph in original])
    with np.load(OUT/"runs"/design_id/"trajectory_0_50.npz") as replay:
        pos,box = replay["positions"][:,:,:2],replay["boxes"][:,:4]
        steps = replay["steps"].tolist()
    if pos.shape!=original_pos.shape or box.shape!=original_box.shape or steps!=list(range(0,10001,200)):
        raise ValueError("Baseline trajectory shape or saved steps differ")
    position_error = float(np.max(np.abs(pos-original_pos)))
    box_error = float(np.max(np.abs(box-original_box)))
    valid = position_error<=1e-5 and box_error<=1e-10
    return {"source":"stiffness_low","trajectory_id":119,"baseline_design_id":design_id,
            "frames_checked":51,"position_max_abs":position_error,"box_bound_max_abs":box_error,
            "valid":valid,"position_tolerance":1e-5,"box_tolerance":1e-10,
            "original_trajectory_sha256":source["trajectory_sha256"]}


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT/"frozen_designs.json").read_text())
    protocol = json.loads((OUT/"physical_protocol.json").read_text())
    batch = json.loads((OUT/"run_batch.json").read_text())
    if frozen["protocol_sha256"]!=sha(OUT/"physical_protocol.json") or batch["frozen_designs_sha256"]!=sha(OUT/"frozen_designs.json"):
        raise ValueError("Frozen provenance mismatch")
    if protocol["selection_sha256"]!=sha(OUT/"selection.json"):
        raise ValueError("Frozen selection changed")
    designs = {design["design_id"]:design for design in frozen["designs"]}
    by_design,curves = {},[]
    for design_id,design in designs.items():
        path = OUT/"runs"/design_id/"result.json"
        result = json.loads(path.read_text()) if path.exists() else {
            "design_id":design_id,"status":"failed","valid":False,"error":"Missing result.json"}
        result["physical_valid"] = bool(result.get("valid"))
        audit = geometry(design) if result["physical_valid"] else {
            "geometry_valid":False,"geometry_failure":"Physical run failed","geometry_frames_checked":0}
        result.update(audit)
        result["valid"] = bool(result["physical_valid"] and audit["geometry_valid"])
        by_design[design_id] = result
    baseline_id = next(row["design_id"] for row in frozen["conditions"] if row["kind"]=="baseline")
    baseline = by_design[baseline_id]
    parity = baseline_check(baseline_id) if baseline["physical_valid"] else {
        "valid":False,"error":baseline.get("error"),"baseline_design_id":baseline_id}
    dump(OUT/"baseline_replay.json",parity)
    base_curve = pd.read_csv(OUT/baseline["curve_path"]) if baseline["physical_valid"] else None
    rows,effects,effect_curves = [],[],[]
    selection = json.loads((OUT/"selection.json").read_text())
    for condition in frozen["conditions"]:
        design_id = condition["design_id"]
        result = by_design[design_id]
        cid = f"stiffness_low_{condition['objective']}_{condition['kind']}_{condition['trial']}_{condition['polarity']}"
        valid = bool(result["valid"] and parity["valid"])
        row = {"condition_id":cid,**condition,"network_sha256":designs[design_id]["network_sha256"],
               "status":result["status"],"physical_valid":result["physical_valid"],
               "geometry_valid":result["geometry_valid"],"baseline_replay_valid":parity["valid"],
               "valid":valid,"error":result.get("error") or result.get("geometry_failure") or
               (None if parity["valid"] else "Baseline replay mismatch"),
               "geometry_first_bad_frame":result.get("geometry_first_bad_frame"),
               "geometry_frames_checked":result["geometry_frames_checked"],
               "trajectory_sha256":result.get("trajectory_sha256")}
        row.update({key:value for key,value in result.items() if key.startswith("p_") or
                    key in ("frames_valid","frames_total","box_fit_valid_frames","box_fit_total_frames",
                            "boundary_fit_valid_frames","boundary_fit_total_frames")})
        rows.append(row)
        if result["physical_valid"]:
            curve = pd.read_csv(OUT/result["curve_path"])
            if curve.frame.tolist()!=list(range(51)):
                raise ValueError(f"Incomplete physical curve {design_id}")
            for key in ("condition_id","objective","kind","trial","polarity","design_id"):
                curve[key] = row[key]
            curve["valid"] = valid
            curves.append(curve)
        if condition["kind"]=="baseline":
            continue
        changes = designs[design_id]["changes"]
        delta = np.asarray([change["actual_delta_k"] for change in changes])
        target = np.asarray([item["actual_delta_k"][str(condition["polarity"])]
                             for item in selection["top"][condition["objective"]]])
        mismatch = float(np.max(np.abs(delta-target)))
        if mismatch>1e-9:
            raise ValueError(f"Random/target actual edit vector mismatch {cid}: {mismatch}")
        effect = {"condition_id":cid,"objective":condition["objective"],"kind":condition["kind"],
                  "trial":condition["trial"],"polarity":condition["polarity"],"design_id":design_id,
                  "valid":valid,"error":row["error"],"actual_edit_l1":float(np.abs(delta).sum()),
                  "actual_edit_l2":float(np.linalg.norm(delta)),"max_edit_vector_mismatch_vs_top":mismatch}
        if valid:
            edited = pd.read_csv(OUT/result["curve_path"])
            for key in ("p_box_fit_10_50","p_boundary_fit_10_50"):
                effect["delta_"+key] = result[key]-baseline[key]
            for frame in (5,10,20,30,40,50):
                for mode in ("box","boundary"):
                    key = f"p_{mode}_endpoint_{frame}"
                    effect["delta_"+key] = result[key]-baseline[key]
            differences = {}
            for field in ("delta_ly","epsilon_y","boundary_epsilon_y"):
                values = edited[field].to_numpy()-base_curve[field].to_numpy()
                effect[f"effect_{field}_rms_0_50"] = float(np.sqrt(np.mean(values**2)))
                differences["effect_"+field] = values
            displacement = (edited["delta_ly"].to_numpy()-edited["delta_ly"].iloc[0])-(
                base_curve["delta_ly"].to_numpy()-base_curve["delta_ly"].iloc[0])
            effect["delta_ly_motion_shift_rms_0_50"] = float(np.sqrt(np.mean(displacement**2)))
            effect_curves.append(pd.DataFrame({"condition_id":cid,"frame":edited.frame,
                "design_id":design_id,**differences}))
        effects.append(effect)
    pd.DataFrame(rows).to_csv(OUT/"physical_results.csv",index=False)
    (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()).to_csv(OUT/"physical_curves.csv",index=False)
    pd.DataFrame(effects).to_csv(OUT/"physical_effects.csv",index=False)
    (pd.concat(effect_curves,ignore_index=True) if effect_curves else pd.DataFrame()).to_csv(OUT/"effect_curves.csv",index=False)
    dump(OUT/"physical_completion.json",{"job_id":batch["job_id"],"designs_total":len(designs),
        "designs_physical_valid":sum(row["physical_valid"] for row in by_design.values()),
        "designs_geometry_valid":sum(row["geometry_valid"] for row in by_design.values()),
        "conditions_total":len(rows),"conditions_valid":sum(row["valid"] for row in rows),
        "arms_total":len(effects),"arms_valid":sum(row["valid"] for row in effects),
        "baseline_replay_valid":parity["valid"],
        "failed_design_ids":[key for key,value in by_design.items() if not value["valid"]],
        "results_sha256":sha(OUT/"physical_results.csv"),"effects_sha256":sha(OUT/"physical_effects.csv"),
        "collector_sha256":sha(Path(__file__))})


if __name__ == "__main__":
    main()
