#!/usr/bin/env python3
"""Recover measurements from two completed planar dumps; never run LAMMPS."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(os.environ["LSS_PROJECT_ROOT"])
FROZEN_SRC=Path(os.environ["LSS_FROZEN_SRC"])
sys.path.insert(0,str(FROZEN_SRC))
from auxetic.thermal import read_lammps_dump
from graph_utils import calc_p_ratio_rollout_sides,directional_side_indices_from_box

STUDY=ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network"
PHYSICAL=STUDY/"physical_v1"
MANIFEST=ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):h.update(block)
    return h.hexdigest()


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")


def load_frozen_module():
    path=PHYSICAL/"code_snapshot/run_physical.py"
    spec=importlib.util.spec_from_file_location("frozen_physical_evaluator",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("input_root",type=Path)
    parser.add_argument("output_root",type=Path)
    args=parser.parse_args()
    input_root=args.input_root.resolve()
    out=args.output_root.resolve()
    if not input_root.is_dir() or out.exists():
        raise ValueError("Concrete existing input root and new output root required")
    out.mkdir(parents=True)
    start=time.monotonic()
    torch.set_num_threads(1)
    protocol=json.loads((PHYSICAL/"protocol.json").read_text())
    frozen=json.loads((PHYSICAL/"frozen_designs.json").read_text())
    batch=json.loads((PHYSICAL/"run_batch.json").read_text())
    if frozen["protocol_sha256"]!=sha(PHYSICAL/"protocol.json") or batch["frozen_designs_sha256"]!=sha(PHYSICAL/"frozen_designs.json"):
        raise ValueError("Frozen physical inputs changed")
    if [d["design_id"] for d in frozen["designs"]]!=["original","top4_delta_w_001"]:
        raise ValueError("Frozen design identity changed")
    module=load_frozen_module()
    manifest=json.loads(MANIFEST.read_text())
    record=manifest["datasets"]["stiffness_low"]["records"][81]
    source_path=Path(record["trajectory_path"])
    if sha(source_path)!=record["trajectory_sha256"]:
        raise ValueError("Cached original trajectory changed")
    source=torch.load(source_path,map_location="cpu",weights_only=False)[:500]
    source0,source499=source[0].clone(),source[499].clone()
    source0.x=source0.x.double();source499.x=source499.x.double()
    sides=directional_side_indices_from_box(source0,quantile=.10)
    if {k:v.tolist() for k,v in sides.items()}!=batch["fixed_side_indices"]:
        raise ValueError("Common fixed-side memberships changed")
    source_p=float(calc_p_ratio_rollout_sides([source0,source499],side_idx=sides))
    source_pos=np.stack([g.x[:,:2].detach().cpu().double().numpy() for g in source])
    source_box=np.asarray([[g.box.x1,g.box.x2,g.box.y1,g.box.y2] for g in source])
    z_bounds=(float(source0.box.z1),float(source0.box.z2))
    original_network=PHYSICAL/frozen["designs"][0]["network_path"]
    initial_xy,edges=module.original_edges_and_positions(original_network)
    results=[]
    for design in frozen["designs"]:
        name=design["design_id"]
        previous_path=input_root/name/"result.json"
        previous=json.loads(previous_path.read_text())
        dump_path=input_root/name/"trajectory.lammpstrj"
        row={"design_id":name,"lammps_returncode":previous.get("lammps_returncode"),
             "original_evaluation_failure":previous.get("error"),"valid":False,"error":None}
        try:
            if previous.get("lammps_returncode")!=0 or not dump_path.is_file():
                raise ValueError("Physical simulation did not complete")
            frames=read_lammps_dump(dump_path)
            if len(frames)!=500 or [int(f["step"]) for f in frames]!=list(range(0,100000,200)):
                raise ValueError("Unexpected physical frame count or cadence")
            pos=np.stack([f["positions"] for f in frames])
            planar_box=np.asarray([f["box"] for f in frames],float)
            if pos.shape!=(500,180,2) or planar_box.shape!=(500,4):
                raise ValueError("Unexpected planar parser shapes")
            box=np.column_stack([planar_box,np.full(500,z_bounds[0]),np.full(500,z_bounds[1])])
            metric,curve=module.physical_metrics(pos,box,sides)
            geometry=module.audit_geometry(pos,box,initial_xy,edges)
            curve_path=out/f"{name}_curve_0_499.csv"
            curve.to_csv(curve_path,index=False)
            trajectory_path=out/f"{name}_trajectory_0_499.npz"
            np.savez_compressed(trajectory_path,positions=pos,boxes=planar_box,steps=np.arange(500)*200)
            row.update(metric);row.update(geometry)
            row.update(frames_valid=500,frames_total=500,trajectory_sha256=sha(dump_path),
                       curve_sha256=sha(curve_path),planar_box_columns="xlo,xhi,ylo,yhi",
                       z_bounds_from_cached_original=z_bounds)
            if input_root!=(PHYSICAL/"runs").resolve():
                raw_path=PHYSICAL/"runs"/name/"trajectory.lammpstrj"
                raw_frames=read_lammps_dump(raw_path)
                if len(raw_frames)!=500:
                    raise ValueError("Raw precision-comparison dump lacks500 frames")
                raw_pos=np.stack([f["positions"] for f in raw_frames])
                raw_box=np.asarray([f["box"] for f in raw_frames],float)
                xy_error=float(np.max(np.abs(raw_pos-pos)))
                box_error=float(np.max(np.abs(raw_box-planar_box)))
                row.update(raw_vs_precise_xy_max_abs=xy_error,raw_vs_precise_box_max_abs=box_error,
                           raw_vs_precise_valid=bool(xy_error<=1e-5 and box_error<=1e-10))
            if name=="original":
                pos_error=float(np.max(np.abs(pos-source_pos)))
                box_error=float(np.max(np.abs(planar_box-source_box)))
                tolerance=protocol["checks"]
                parity=bool(pos_error<=tolerance["baseline_position_max_abs_tolerance"]
                    and box_error<=tolerance["baseline_box_bound_max_abs_tolerance"])
                row.update(baseline_position_max_abs=pos_error,baseline_box_bound_max_abs=box_error,
                           baseline_parity_valid=parity,
                           baseline_cached_raw_p499=source_p,
                           baseline_cached_reference_p499=protocol["primary_metric"]["known_original_cached_p499"],
                           baseline_p499_difference_vs_cached_raw=float(metric["p_boundary_endpoint_499"]-source_p),
                           baseline_p499_difference_vs_cached_reference=float(metric["p_boundary_endpoint_499"]-protocol["primary_metric"]["known_original_cached_p499"]))
            row["valid"]=bool(row["geometry_valid"] and row.get("baseline_parity_valid",True)
                              and row.get("raw_vs_precise_valid",True))
        except Exception as error:
            row["error"]=f"{type(error).__name__}: {error}"
        dump(out/f"{name}_result.json",row)
        results.append(row)
        print(name,"valid",row["valid"],"p",row.get("p_boundary_endpoint_499"),flush=True)
    original,edited=results
    comparison_valid=bool(original["valid"] and edited["valid"])
    summary={"status":"completed","recovery":"evaluation-only from completed physical dumps; collector invokes no LAMMPS",
      "job_id":os.environ.get("PBS_JOBID"),"source":"stiffness_low","target_id":81,
      "designs_total":2,"designs_valid":int(original["valid"])+int(edited["valid"]),
      "primary_estimator":"graph_utils.calc_p_ratio_rollout_sides; common original quantile0.10 sides; frame499",
      "original":{k:original.get(k) for k in ("valid","error","p_boundary_endpoint_499","primary_branch",
          "p_boundary_fit_30_499","p_box_fit_30_499","frames_valid","frames_total","geometry_valid",
          "geometry_frames_checked","geometry_first_failure","baseline_position_max_abs","baseline_box_bound_max_abs",
          "baseline_parity_valid","baseline_cached_raw_p499","baseline_cached_reference_p499",
          "baseline_p499_difference_vs_cached_reference")},
      "edited":{k:edited.get(k) for k in ("valid","error","p_boundary_endpoint_499","primary_branch",
          "p_boundary_fit_30_499","p_box_fit_30_499","frames_valid","frames_total","geometry_valid",
          "geometry_frames_checked","geometry_first_failure")},
      "comparison_valid":comparison_valid,
      "delta_p_boundary_endpoint_499":float(edited["p_boundary_endpoint_499"]-original["p_boundary_endpoint_499"])
          if comparison_valid else None,
      "model_only_proxy_change_at_001":float(pd.read_csv(STUDY/"edited_latents.csv").query("budget==0.01").proxy_change.iloc[0]),
      "input_root":str(input_root),"planar_dump_z_bounds_from_cached_original":z_bounds,
      "protocol_sha256":sha(PHYSICAL/"protocol.json"),"frozen_designs_sha256":sha(PHYSICAL/"frozen_designs.json"),
      "original_failure_summary_sha256":sha(PHYSICAL/"summary.json"),
      "original_dump_sha256":original.get("trajectory_sha256"),"edited_dump_sha256":edited.get("trajectory_sha256"),
      "collector_sha256":sha(Path(__file__)),"frozen_evaluator_sha256":sha(PHYSICAL/"code_snapshot/run_physical.py"),
      "seconds":time.monotonic()-start,"max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(out/"summary.json",summary)
    pd.DataFrame(results).to_csv(out/"physical_results.csv",index=False)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
