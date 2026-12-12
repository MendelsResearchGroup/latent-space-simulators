#!/usr/bin/env python3
"""Verify both frozen stiffness81 graphs under the original low-T protocol."""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
FROZEN_SRC = Path(os.environ["LSS_FROZEN_SRC"])
sys.path.insert(0, str(FROZEN_SRC))
from auxetic.thermal import read_lammps_dump
from graph_utils import calc_p_ratio_rollout_sides, directional_side_indices_from_box
from graph_utils.box import Box
from lss.engineering.planarity import PlanarConstraints

STUDY = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network"
OUT = STUDY / "physical_v1"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def graph(pos, bounds):
    return SimpleNamespace(x=torch.as_tensor(pos, dtype=torch.float64),
                           box=Box(*map(float, bounds[:4]), -0.1, 0.1))


def original_edges_and_positions(path):
    lines = Path(path).read_text().splitlines()
    def rows(section):
        at = next(i for i, line in enumerate(lines) if line.strip().split(" #")[0] == section)
        result = []
        for line in lines[at+1:]:
            tokens = line.split("#")[0].split()
            if not tokens:
                if result:
                    break
                continue
            result.append(tokens)
        return result
    atoms = rows("Atoms")
    xy = np.full((len(atoms), 2), np.nan)
    for row in atoms:
        xy[int(row[0])-1] = [float(row[4]), float(row[5])]
    edges = np.array([(int(row[2])-1, int(row[3])-1) for row in rows("Bonds")], dtype=int).T
    if not np.isfinite(xy).all() or xy.shape != (180,2) or edges.shape != (2,517):
        raise ValueError("Unexpected original planar graph geometry")
    return xy, edges


def audit_geometry(positions, boxes, initial_xy, edges):
    original_box = np.asarray([boxes[0,1]-boxes[0,0], boxes[0,3]-boxes[0,2]])
    planar = PlanarConstraints(initial_xy, edges, original_box, .05)
    failures = []
    for t, (position, bounds) in enumerate(zip(positions, boxes)):
        box = np.asarray([bounds[1]-bounds[0], bounds[3]-bounds[2]])
        planar.box = box
        planar.shifts = np.asarray(list(product((-1,0,1), repeat=2))) * box
        winding = np.round((position[planar.edges[:,1],:2]-position[planar.edges[:,0],:2])/box)
        if np.any(winding != planar.images):
            failures.append({"frame": t, "kind": "periodic_edge_winding_changed", "count": int(np.any(winding != planar.images, axis=1).sum())})
        crossings = planar.violating_pairs(position[:,:2], enforce_clearance=False)
        if len(crossings):
            failures.append({"frame": t, "kind": "spring_crossing_or_overlap", "count": int(len(crossings))})
    return {"geometry_valid": not failures, "geometry_frames_checked": len(positions),
            "geometry_failure_count": len(failures), "geometry_first_failure": failures[0] if failures else None}


def physical_metrics(positions, boxes, sides):
    n = len(positions)
    if n != 500 or boxes.shape != (500,6):
        raise ValueError("Expected 500 physical frames and six box bounds")
    if not np.isfinite(positions).all() or not np.isfinite(boxes).all():
        raise ValueError("Nonfinite physical positions or boxes")
    left = positions[:,sides["left"],0].mean(1)
    right = positions[:,sides["right"],0].mean(1)
    bottom = positions[:,sides["bottom"],1].mean(1)
    top = positions[:,sides["top"],1].mean(1)
    width, height = right-left, top-bottom
    lx, ly = boxes[:,1]-boxes[:,0], boxes[:,3]-boxes[:,2]
    if min(abs(width[0]),abs(height[0]),abs(lx[0]),abs(ly[0])) <= 1e-12:
        raise ValueError("Degenerate physical reference dimensions")
    g0, g499 = graph(positions[0], boxes[0]), graph(positions[499], boxes[499])
    endpoint = float(calc_p_ratio_rollout_sides([g0,g499], side_idx=sides))
    dx,dy = float(width[-1]-width[0]),float(height[-1]-height[0])
    branch = "minus_dy_over_dx" if abs(dy/dx)<abs(dx/dy) else "minus_dx_over_dy"
    b_ex,b_ey = (width-width[0])/width[0],(height-height[0])/height[0]
    box_ex,box_ey = (lx-lx[0])/lx[0],(ly-ly[0])/ly[0]
    fit_frames = np.arange(30,500)
    def fit(x,y):
        bx=float(np.polyfit(fit_frames,x[fit_frames],1)[0])
        by=float(np.polyfit(fit_frames,y[fit_frames],1)[0])
        if abs(bx)<=1e-12:
            raise ValueError("Undefined fitted physical response")
        return float(-by/bx),bx,by
    boundary_fit,bx,by=fit(b_ex,b_ey)
    box_fit,bbx,bby=fit(box_ex,box_ey)
    curve = pd.DataFrame({"frame":np.arange(500),"md_step":np.arange(500)*200,
        "boundary_width":width,"boundary_height":height,"boundary_delta_width":width-width[0],
        "boundary_delta_height":height-height[0],"boundary_epsilon_x":b_ex,"boundary_epsilon_y":b_ey,
        "box_lx":lx,"box_ly":ly,"box_epsilon_x":box_ex,"box_epsilon_y":box_ey})
    metric = {"p_boundary_endpoint_499":endpoint,"primary_branch":branch,
        "endpoint_delta_width":dx,"endpoint_delta_height":dy,
        "p_boundary_fit_30_499":boundary_fit,"p_box_fit_30_499":box_fit,
        "boundary_fit_slope_x":bx,"boundary_fit_slope_y":by,
        "box_fit_slope_x":bbx,"box_fit_slope_y":bby,
        "boundary_fit_valid_frames":470,"boundary_fit_total_frames":470,
        "box_fit_valid_frames":470,"box_fit_total_frames":470,
        "frames_valid":500,"frames_total":500}
    if not all(math.isfinite(v) for v in (endpoint,boundary_fit,box_fit)):
        raise ValueError("Nonfinite physical response")
    return metric,curve


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    frozen_path = OUT / "frozen_designs.json"
    frozen = json.loads(frozen_path.read_text())
    if frozen["protocol_sha256"] != sha(protocol_path) or frozen["status"] != "frozen_before_lammps":
        raise ValueError("Physical designs/protocol not frozen")
    if [d["design_id"] for d in frozen["designs"]] != protocol["designs"]:
        raise ValueError("Physical design list changed")
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    if sha(LMP) != ledger["sha256"]["lammps_wrapper"] or sha(BINARY) != ledger["sha256"]["lammps_binary"]:
        raise ValueError("LAMMPS executable changed")
    for d in frozen["designs"]:
        if sha(OUT/d["network_path"]) != d["network_sha256"] or sha(OUT/d["script_path"]) != d["script_sha256"]:
            raise ValueError("Frozen physical input changed")
    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"]["stiffness_low"]["records"][81]
    source_path = Path(record["trajectory_path"])
    if sha(source_path) != record["trajectory_sha256"] or sha(source_path) != ledger["sha256"]["cached_source_trajectory"]:
        raise ValueError("Cached physical source changed")
    source = torch.load(source_path,map_location="cpu",weights_only=False)[:500]
    if len(source)!=500:
        raise ValueError("Cached physical source lacks 500 frames")
    source0=source[0].clone()
    source499=source[499].clone()
    source0.x=source0.x.double()
    source499.x=source499.x.double()
    sides = directional_side_indices_from_box(source0,quantile=.10)
    source_pos = np.stack([g.x[:,:2].detach().cpu().double().numpy() for g in source])
    source_box = np.asarray([[g.box.x1,g.box.x2,g.box.y1,g.box.y2,g.box.z1,g.box.z2] for g in source])
    source_p = float(calc_p_ratio_rollout_sides([source0,source499],side_idx=sides))
    initial_xy, edges = original_edges_and_positions(OUT/frozen["designs"][0]["network_path"])
    run_root = OUT/"runs"
    run_root.mkdir(exist_ok=False)
    dump(OUT/"run_batch.json",{"job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time(),
        "protocol_sha256":sha(protocol_path),"frozen_designs_sha256":sha(frozen_path),
        "planned_designs":[d["design_id"] for d in frozen["designs"]],
        "source_endpoint_raw_cache":source_p,
        "fixed_side_indices":{k:v.tolist() for k,v in sides.items()}})
    results=[]
    for design in frozen["designs"]:
        name=design["design_id"]
        run=run_root/name
        run.mkdir()
        result={"design_id":name,"status":"failed","valid":False,"error":None,
                "job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time()}
        try:
            for basename,key in (("network.lmp","network_sha256"),("in.compression","script_sha256")):
                src=OUT/design["network_path" if basename=="network.lmp" else "script_path"]
                dst=run/basename
                dst.write_bytes(src.read_bytes())
                if sha(dst)!=design[key]:
                    raise ValueError("Copied simulation input hash mismatch")
            with (run/"stdout.log").open("w") as stdout,(run/"stderr.log").open("w") as stderr:
                completed=subprocess.run([str(LMP),"-screen","none","-in","in.compression"],
                    cwd=run,stdout=stdout,stderr=stderr,check=False,timeout=900)
            result["lammps_returncode"]=completed.returncode
            if completed.returncode:
                raise RuntimeError(f"LAMMPS exit {completed.returncode}")
            frames=read_lammps_dump(run/"trajectory.lammpstrj")
            if len(frames)!=500 or [int(f["step"]) for f in frames]!=list(range(0,100000,200)):
                raise ValueError("LAMMPS did not produce frames0..499 at200 MD cadence")
            pos=np.stack([f["positions"] for f in frames])
            boxes=np.asarray([f["box"] for f in frames],float)
            metric,curve=physical_metrics(pos,boxes,sides)
            curve.to_csv(run/"curve_0_499.csv",index=False)
            np.savez_compressed(run/"trajectory_0_499.npz",positions=pos,boxes=boxes,steps=np.arange(500)*200)
            result.update(metric)
            result.update(audit_geometry(pos,boxes,initial_xy,edges))
            if name=="original":
                if source_pos.shape!=pos[:,:,:2].shape or source_box.shape!=boxes.shape:
                    raise ValueError("Baseline cache/replay shape mismatch")
                pos_error=float(np.max(np.abs(pos[:,:,:2]-source_pos)))
                box_error=float(np.max(np.abs(boxes-source_box)))
                result.update(baseline_position_max_abs=pos_error,baseline_box_bound_max_abs=box_error,
                              baseline_cached_raw_p499=source_p,
                              baseline_cached_reference_p499=protocol["primary_metric"]["known_original_cached_p499"],
                              baseline_p499_difference_vs_cached_raw=float(metric["p_boundary_endpoint_499"]-source_p),
                              baseline_p499_difference_vs_cached_reference=float(metric["p_boundary_endpoint_499"]-protocol["primary_metric"]["known_original_cached_p499"]))
                tol=protocol["checks"]
                result["baseline_parity_valid"]=(pos_error<=tol["baseline_position_max_abs_tolerance"]
                    and box_error<=tol["baseline_box_bound_max_abs_tolerance"])
            result.update(status="completed",valid=bool(result["geometry_valid"] and result.get("baseline_parity_valid",True)),
                          trajectory_sha256=sha(run/"trajectory.lammpstrj"),
                          curve_sha256=sha(run/"curve_0_499.csv"))
        except Exception as error:
            result["error"]=f"{type(error).__name__}: {error}"
            log=run/"log.lammps"
            result["log_tail"]=log.read_text(errors="replace")[-2400:] if log.exists() else ""
        result["finished_at_unix"]=time.time()
        dump(run/"result.json",result)
        results.append(result)
        print(name,result["status"],result["valid"],result.get("p_boundary_endpoint_499"),flush=True)
    original,edited=results
    comparison_valid=bool(original["valid"] and edited["valid"])
    summary={"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "designs_total":2,"designs_valid":sum(bool(r["valid"]) for r in results),
        "source":"stiffness_low","target_id":81,"model_seed":456,
        "estimator":"physical_endpoint_fixed_frame0_sides_quantile_0.10; graph_utils.calc_p_ratio_rollout_sides",
        "original":{k:original.get(k) for k in ("valid","status","error","p_boundary_endpoint_499","primary_branch",
            "p_boundary_fit_30_499","p_box_fit_30_499","frames_valid","frames_total","geometry_valid",
            "geometry_frames_checked","geometry_first_failure","baseline_position_max_abs","baseline_box_bound_max_abs",
            "baseline_p499_difference_vs_cached_reference")},
        "edited":{k:edited.get(k) for k in ("valid","status","error","p_boundary_endpoint_499","primary_branch",
            "p_boundary_fit_30_499","p_box_fit_30_499","frames_valid","frames_total","geometry_valid",
            "geometry_frames_checked","geometry_first_failure")},
        "comparison_valid":comparison_valid,
        "delta_p_boundary_endpoint_499":float(edited["p_boundary_endpoint_499"]-original["p_boundary_endpoint_499"])
            if comparison_valid else None,
        "model_only_proxy_change_at_001":float(pd.read_csv(STUDY/"edited_latents.csv").query("budget==0.01").proxy_change.iloc[0]),
        "protocol_sha256":sha(protocol_path),"frozen_designs_sha256":sha(frozen_path),
        "seconds":time.monotonic()-started,"max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(OUT/"summary.json",summary)
    pd.DataFrame(results).to_csv(OUT/"physical_results.csv",index=False)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
