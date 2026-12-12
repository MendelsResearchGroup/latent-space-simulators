"""Verify the already-frozen 51-frame stiffness-119 matrix; never select designs."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500")]
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box
from prepare_rc_physical import dump, sha

OUT = ROOT / "notebooks/results/mini_temperature200_rc40_early"
AE = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
RUNS = OUT / "runs"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
FIT = np.arange(10,51)
ENDPOINTS = (5,10,20,30,40,50)


def measure(frames, sides):
    if len(frames) != 51 or [int(frame["step"]) for frame in frames] != list(range(0,10001,200)):
        raise ValueError("Expected exactly 51 actual frames at steps0..10000/200")
    pos = np.stack([frame["positions"] for frame in frames])
    boxes = np.asarray([frame["box"] for frame in frames],float)
    if not np.isfinite(pos).all() or not np.isfinite(boxes).all():
        raise ValueError("Nonfinite physical positions or boxes")
    lx,ly = boxes[:,1]-boxes[:,0],boxes[:,3]-boxes[:,2]
    width = pos[:,sides["right"],0].mean(1)-pos[:,sides["left"],0].mean(1)
    height = pos[:,sides["top"],1].mean(1)-pos[:,sides["bottom"],1].mean(1)
    if min(abs(lx[0]),abs(ly[0]),abs(width[0]),abs(height[0])) <= 1e-12:
        raise ValueError("Degenerate baseline dimensions")
    ex,ey = (lx-lx[0])/lx[0],(ly-ly[0])/ly[0]
    sx,sy = (width-width[0])/width[0],(height-height[0])/height[0]
    result = {"frames_valid":51,"frames_total":51}
    for name,x,y in (("box",ex,ey),("boundary",sx,sy)):
        xf,yf = x[FIT],y[FIT]
        bx,by = float(np.polyfit(FIT,xf,1)[0]),float(np.polyfit(FIT,yf,1)[0])
        fitted = -by/bx if abs(bx)>1e-12 else float("nan")
        if not math.isfinite(fitted):
            raise ValueError(f"Undefined {name} fitted p")
        result[f"p_{name}_fit_10_50"] = fitted
        result[f"{name}_fit_valid_frames"] = len(FIT)
        result[f"{name}_fit_total_frames"] = len(FIT)
        for frame in ENDPOINTS:
            endpoint = -float(y[frame]/x[frame]) if abs(x[frame])>1e-12 else float("nan")
            if not math.isfinite(endpoint):
                raise ValueError(f"Undefined {name} endpoint p at {frame}")
            result[f"p_{name}_endpoint_{frame}"] = endpoint
    curve = pd.DataFrame({"frame":np.arange(51),"md_step":np.arange(51)*200,
        "box_lx":lx,"box_ly":ly,"delta_lx":lx-lx[0],"delta_ly":ly-ly[0],
        "epsilon_x":ex,"epsilon_y":ey,"boundary_width":width,"boundary_height":height,
        "boundary_epsilon_x":sx,"boundary_epsilon_y":sy})
    return result,curve,pos,boxes


def run_one(design, sides):
    design_id = design["design_id"]
    directory = RUNS / design_id
    directory.mkdir()
    result = {"design_id":design_id,"status":"failed","valid":False,
              "source":design["source"],"trajectory_id":design["trajectory_id"],
              "run_dir":str(directory.relative_to(OUT)),"error":None,
              "job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time()}
    try:
        network,script = OUT/design["network_path"],OUT/design["script_path"]
        if sha(network)!=design["network_sha256"] or sha(script)!=design["script_sha256"]:
            raise ValueError("Frozen input hash mismatch")
        shutil.copyfile(network,directory/"network.lmp")
        shutil.copyfile(script,directory/"in.compression")
        if sha(directory/"network.lmp")!=design["network_sha256"] or sha(directory/"in.compression")!=design["script_sha256"]:
            raise ValueError("Copied physical input hash mismatch")
        with (directory/"stdout.log").open("w") as stdout,(directory/"stderr.log").open("w") as stderr:
            completed = subprocess.run([str(LMP),"-screen","none","-in","in.compression"],
                                       cwd=directory,stdout=stdout,stderr=stderr,check=False,timeout=600)
        result["lammps_returncode"] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f"LAMMPS exited {completed.returncode}")
        physical,curve,pos,boxes = measure(read_lammps_dump(directory/"trajectory.lammpstrj"),sides)
        curve.to_csv(directory/"curve_0_50.csv",index=False)
        np.savez_compressed(directory/"trajectory_0_50.npz",positions=pos,boxes=boxes,
                            steps=np.arange(51)*200)
        result.update(physical)
        result.update(status="completed",valid=True,
            curve_path=str((directory/"curve_0_50.csv").relative_to(OUT)),
            trajectory_sha256=sha(directory/"trajectory.lammpstrj"),
            curve_sha256=sha(directory/"curve_0_50.csv"))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log = directory/"log.lammps"
        result["log_tail"] = log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"] = time.time()
    dump(directory/"result.json",result)
    return result


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT/"frozen_designs.json").read_text())
    protocol = json.loads((OUT/"physical_protocol.json").read_text())
    if frozen["protocol_sha256"]!=sha(OUT/"physical_protocol.json") or protocol["selection_sha256"]!=sha(OUT/"selection.json"):
        raise ValueError("Frozen design/selection hashes changed")
    amendment = json.loads((OUT/"ae_only_amendment.json").read_text())
    if amendment["status"]!="frozen_before_lammps" or amendment["historical_protocol_sha256"]!=sha(OUT/"physical_protocol.json"):
        raise ValueError("AE-only amendment or historical protocol changed")
    if amendment["frozen_designs_sha256"]!=sha(OUT/"frozen_designs.json") or amendment["selection_sha256"]!=sha(OUT/"selection.json"):
        raise ValueError("Frozen AE-only design/selection changed")
    if amendment["ae_sha256"]!=sha(AE):
        raise ValueError("Frozen ranking AE changed")
    if sha(LMP)!=protocol["lammps_wrapper_sha256"] or sha(BINARY)!=protocol["lammps_binary_sha256"]:
        raise ValueError("Pinned LAMMPS runtime changed")
    if len(frozen["designs"])!=45 or len(frozen["conditions"])!=46:
        raise ValueError("Frozen condition matrix changed")
    if RUNS.exists():
        raise FileExistsError(f"Physical runs already exist: {RUNS}")
    for design in frozen["designs"]:
        if sha(OUT/design["network_path"])!=design["network_sha256"] or sha(OUT/design["script_path"])!=design["script_sha256"]:
            raise ValueError(f"Frozen graph/script changed: {design['design_id']}")
    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"]["stiffness_low"]["records"][119]
    path = Path(record["trajectory_path"])
    if sha(path)!=protocol["original_trajectory_sha256"]:
        raise ValueError("Cached original trajectory changed")
    graph = torch.load(path,map_location="cpu",weights_only=False)[0]
    sides = directional_side_indices_from_box(graph,quantile=.10)
    RUNS.mkdir()
    dump(OUT/"run_batch.json",{"job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time(),
        "frozen_designs_sha256":sha(OUT/"frozen_designs.json"),"protocol_sha256":sha(OUT/"physical_protocol.json"),
        "ae_only_amendment_sha256":sha(OUT/"ae_only_amendment.json"),
        "runner_sha256":sha(Path(__file__)),"planned_design_ids":[row["design_id"] for row in frozen["designs"]],
        "fixed_side_indices":{key:value.tolist() for key,value in sides.items()},"max_workers":8})
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run_one,design,sides):design["design_id"] for design in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {"design_id":futures[future],"status":"failed","valid":False,
                       "error":f"Uncaught {type(error).__name__}: {error}"}
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/"design_progress.csv",index=False)
            print(row["design_id"],row["status"],flush=True)
    dump(OUT/"run_complete.json",{"job_id":os.environ.get("PBS_JOBID"),"finished_at_unix":time.time(),
        "designs_total":len(rows),"designs_valid":sum(bool(row.get("valid")) for row in rows),
        "designs_failed":sum(not row.get("valid") for row in rows)})


if __name__ == "__main__":
    main()
