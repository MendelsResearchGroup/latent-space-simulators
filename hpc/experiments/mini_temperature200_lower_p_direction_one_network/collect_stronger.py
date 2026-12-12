#!/usr/bin/env python3
"""Score the separately frozen larger step against the precise original replay."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(os.environ["LSS_PROJECT_ROOT"])
FROZEN_SRC=Path(os.environ["LSS_FROZEN_SRC"])
sys.path.insert(0,str(FROZEN_SRC))
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box

PHYSICAL=ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network/physical_v1"
PREC=PHYSICAL/"precision_replay"
STRONG=PHYSICAL/"stronger_step_v1"


def load_evaluator():
    spec=importlib.util.spec_from_file_location("frozen_physical_evaluator",PHYSICAL/"code_snapshot/run_physical.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    module=load_evaluator()
    target=STRONG/"runs/top4_delta_w_005"
    sim=json.loads((target/"result.json").read_text())
    frozen=json.loads((STRONG/"frozen_inputs.json").read_text())
    if sim.get("lammps_returncode")!=0 or len(frozen["designs"])!=1:
        raise ValueError("Declared stronger physical design did not complete")
    source_record=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())["datasets"]["stiffness_low"]["records"][81]
    source=torch.load(source_record["trajectory_path"],map_location="cpu",weights_only=False)[0]
    source.x=source.x.double()
    sides=directional_side_indices_from_box(source,quantile=.10)
    parent_batch=json.loads((PHYSICAL/"run_batch.json").read_text())
    if {k:v.tolist() for k,v in sides.items()}!=parent_batch["fixed_side_indices"]:
        raise ValueError("Frozen original side memberships changed")
    frames=read_lammps_dump(target/"trajectory.lammpstrj")
    if len(frames)!=500 or [int(f["step"]) for f in frames]!=list(range(0,100000,200)):
        raise ValueError("Stronger trajectory has wrong cadence/horizon")
    pos=np.stack([f["positions"] for f in frames])
    planar_box=np.asarray([f["box"] for f in frames],float)
    if pos.shape!=(500,180,2) or planar_box.shape!=(500,4):
        raise ValueError("Stronger trajectory parser dimensions changed")
    box=np.column_stack([planar_box,np.full(500,float(source.box.z1)),np.full(500,float(source.box.z2))])
    metric,curve=module.physical_metrics(pos,box,sides)
    initial_xy,edges=module.original_edges_and_positions(PHYSICAL/"inputs/original/network.lmp")
    geometry=module.audit_geometry(pos,box,initial_xy,edges)
    curve.to_csv(STRONG/"curve_0_499.csv",index=False)
    np.savez_compressed(STRONG/"trajectory_0_499.npz",positions=pos,boxes=planar_box,steps=np.arange(500)*200)
    row={"design_id":"top4_delta_w_005",**metric,**geometry,"valid":bool(geometry["geometry_valid"]),
         "frames_valid":500,"frames_total":500,"lammps_returncode":0}
    module.dump(STRONG/"physical_result.json",row)
    precise=json.loads((PREC/"evaluation/summary.json").read_text())
    original=precise["original"]
    small=precise["edited"]
    all_valid=bool(original["valid"] and small["valid"] and row["valid"])
    summary={"status":"completed","scope":"one-network adaptive stronger-step follow-up, same frozen edge set",
      "job_id":os.environ.get("PBS_JOBID"),"source":"stiffness_low","target_id":81,
      "designs_total":3,"designs_valid":int(original["valid"])+int(small["valid"])+int(row["valid"]),
      "original":original,"small_delta_w_001":small,
      "strong_delta_w_005":{k:row.get(k) for k in ("valid","p_boundary_endpoint_499","primary_branch",
          "p_boundary_fit_30_499","p_box_fit_30_499","geometry_valid","geometry_frames_checked",
          "geometry_first_failure","frames_valid","frames_total")},
      "all_valid":all_valid,
      "delta_small_vs_original":float(small["p_boundary_endpoint_499"]-original["p_boundary_endpoint_499"])
          if original["valid"] and small["valid"] else None,
      "delta_strong_vs_original":float(row["p_boundary_endpoint_499"]-original["p_boundary_endpoint_499"])
          if original["valid"] and row["valid"] else None,
      "model_proxy_change_small":float(pd.read_csv(ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network/edited_latents.csv").query("budget==0.01").proxy_change.iloc[0]),
      "model_proxy_change_strong":float(pd.read_csv(ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network/edited_latents.csv").query("budget==0.05").proxy_change.iloc[0])}
    module.dump(STRONG/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
