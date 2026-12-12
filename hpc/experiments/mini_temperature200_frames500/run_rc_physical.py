"""Run every frozen RC edge design under the original low-T compression protocol."""
from __future__ import annotations

import concurrent.futures
import hashlib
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
META = ROOT.parent / "MetaForge"
sys.path.insert(0, str(META / "src"))
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box

BASE = ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity"
OUT = BASE / "physical_v2"
RUNS = OUT / "runs"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
LMP_BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
MAX_WORKERS = 8
FIRST_FRAMES = 500
FIT = np.arange(30,200)


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def fit_p(ex,ey):
    x=np.asarray(ex)[FIT];y=np.asarray(ey)[FIT]
    good=np.isfinite(x)&np.isfinite(y)
    if int(good.sum())!=len(FIT):
        return dict(p=float("nan"),valid=False,valid_frames=int(good.sum()),total_frames=len(FIT),slope_x=float("nan"),slope_y=float("nan"))
    time=FIT.astype(float)
    bx=float(np.polyfit(time,x,1)[0]);by=float(np.polyfit(time,y,1)[0])
    p=float(-by/bx) if abs(bx)>1e-12 else float("nan")
    return dict(p=p,valid=math.isfinite(p),valid_frames=len(FIT),total_frames=len(FIT),slope_x=bx,slope_y=by)


def metrics(frames, sides):
    if len(frames)!=1500 or [int(f["step"]) for f in frames] != list(range(0,300000,200)):
        raise ValueError("Expected original 1500 consecutive saved frames and 200-MD cadence")
    frames=frames[:FIRST_FRAMES]
    pos=np.stack([f["positions"] for f in frames])
    boxes=np.asarray([f["box"] for f in frames],dtype=float)
    lx=boxes[:,1]-boxes[:,0];ly=boxes[:,3]-boxes[:,2]
    width=pos[:,sides["right"],0].mean(1)-pos[:,sides["left"],0].mean(1)
    height=pos[:,sides["top"],1].mean(1)-pos[:,sides["bottom"],1].mean(1)
    if min(abs(lx[0]),abs(ly[0]),abs(width[0]),abs(height[0]))<=1e-12:
        raise ValueError("Degenerate initial box or side width")
    dx=lx-lx[0];dy=ly-ly[0];ex=dx/lx[0];ey=dy/ly[0]
    dw=width-width[0];dh=height-height[0];bex=dw/width[0];bey=dh/height[0]
    boxfit=fit_p(ex,ey);sidefit=fit_p(bex,bey)
    if not boxfit["valid"] or not sidefit["valid"]:
        raise ValueError("Undefined fitted physical box or fixed-side response")
    shape_length=dy+boxfit["p"]*ex*ly[0]
    shape_length-=shape_length[0]
    shape_strain=ey+boxfit["p"]*ex
    shape_strain-=shape_strain[0]
    curve=pd.DataFrame({"frame":np.arange(FIRST_FRAMES),"md_step":np.arange(FIRST_FRAMES)*200,
                        "box_lx":lx,"box_ly":ly,"delta_lx":dx,"delta_ly":dy,
                        "epsilon_x":ex,"epsilon_y":ey,
                        "boundary_width":width,"boundary_height":height,
                        "delta_boundary_width":dw,"delta_boundary_height":dh,
                        "boundary_epsilon_x":bex,"boundary_epsilon_y":bey,
                        "shape_residual_length":shape_length,
                        "shape_residual_strain":shape_strain})
    curve["box_endpoint_p"]=-ey/ex
    curve["boundary_endpoint_p"]=-bey/bex
    curve.loc[0,["box_endpoint_p","boundary_endpoint_p"]]=np.nan
    out={"p_box_fit_30_199":boxfit["p"],"p_boundary_fit_30_199":sidefit["p"],
         "p_box_endpoint_199":float(-ey[199]/ex[199]),
         "p_boundary_endpoint_199":float(-bey[199]/bex[199]),
         "box_fit_slope_x":boxfit["slope_x"],"box_fit_slope_y":boxfit["slope_y"],
         "boundary_fit_slope_x":sidefit["slope_x"],"boundary_fit_slope_y":sidefit["slope_y"],
         "box_fit_valid_frames":boxfit["valid_frames"],"box_fit_total_frames":boxfit["total_frames"],
         "boundary_fit_valid_frames":sidefit["valid_frames"],"boundary_fit_total_frames":sidefit["total_frames"],
         "frames_valid":int(np.isfinite(pos).all(axis=(1,2)).sum()),"frames_total":FIRST_FRAMES,
         "shape_length_rms_0_199":float(np.sqrt(np.mean(shape_length[:200]**2))),
         "raw_delta_ly_rms_0_199":float(np.sqrt(np.mean(dy[:200]**2)))}
    return out,curve,pos,boxes


def run_one(design, sides):
    design_id=design["design_id"]
    run=RUNS/design_id
    run.mkdir(parents=True,exist_ok=False)
    result={"design_id":design_id,"source":design["source"],"trajectory_id":design["trajectory_id"],
            "status":"failed","valid":False,"run_dir":str(run.relative_to(OUT)),
            "error":None,"started_at_unix":time.time(),"job_id":os.environ.get("PBS_JOBID")}
    try:
        network=OUT/design["network_path"]
        script=OUT/design["script_path"]
        if sha(network)!=design["network_sha256"] or sha(script)!=design["script_sha256"]:
            raise ValueError("Frozen input hash mismatch")
        shutil.copyfile(network,run/"network.lmp")
        shutil.copyfile(script,run/"in.compression")
        if sha(run/"network.lmp")!=design["network_sha256"] or sha(run/"in.compression")!=design["script_sha256"]:
            raise ValueError("Run input copy hash mismatch")
        with (run/"stdout.log").open("w") as stdout,(run/"stderr.log").open("w") as stderr:
            completed=subprocess.run([str(LMP),"-screen","none","-in","in.compression"],
                                     cwd=run,stdout=stdout,stderr=stderr,check=False,timeout=1800)
        result["lammps_returncode"]=completed.returncode
        if completed.returncode!=0:
            raise RuntimeError(f"LAMMPS exited {completed.returncode}")
        frames=read_lammps_dump(run/"trajectory.lammpstrj")
        output,curve,pos,boxes=metrics(frames,sides)
        curve.to_csv(run/"curve_0_499.csv",index=False)
        np.savez_compressed(run/"trajectory_0_499.npz",positions=pos,boxes=boxes,
                            steps=np.arange(FIRST_FRAMES)*200)
        result.update(output)
        result.update(status="completed",valid=True,curve_path=str((run/"curve_0_499.csv").relative_to(OUT)),
                      trajectory_sha256=sha(run/"trajectory.lammpstrj"),
                      curve_sha256=sha(run/"curve_0_499.csv"))
    except Exception as error:
        result["error"]=f"{type(error).__name__}: {error}"
        log=run/"log.lammps"
        result["log_tail"]=log.read_text(errors="replace")[-2400:] if log.exists() else ""
    result["finished_at_unix"]=time.time()
    dump(run/"result.json",result)
    return result


def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/"frozen_designs.json").read_text())
    protocol=json.loads((OUT/"physical_protocol.json").read_text())
    if frozen["protocol_sha256"]!=sha(OUT/"physical_protocol.json"):
        raise ValueError("Frozen protocol changed")
    if sha(LMP)!=protocol["lammps_wrapper_sha256"]:
        raise ValueError("LAMMPS wrapper changed")
    if sha(LMP_BINARY)!=protocol["lammps_binary_sha256"]:
        raise ValueError("LAMMPS binary changed")
    if len(frozen["designs"])!=90 or len(frozen["conditions"])!=92:
        raise ValueError("Frozen batch size changed")
    for design in frozen["designs"]:
        if sha(OUT/design["network_path"])!=design["network_sha256"] or sha(OUT/design["script_path"])!=design["script_sha256"]:
            raise ValueError(f"Frozen design hash mismatch: {design['design_id']}")
    if RUNS.exists():
        raise FileExistsError("Refusing to overwrite physical runs")
    RUNS.mkdir()
    sides={}
    manifest=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    for source,metadata in protocol["sources"].items():
        source_record=manifest["datasets"][source]["records"][metadata["index"]]
        if sha(Path(source_record["trajectory_path"]))!=metadata["original_trajectory_sha256"]:
            raise ValueError(f"Original stored trajectory changed: {source}")
        graph=torch.load(source_record["trajectory_path"],
                         weights_only=False,map_location="cpu")[0]
        side=directional_side_indices_from_box(graph,quantile=0.10)
        sides[source]=side
    dump(OUT/"run_batch.json",{"job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time(),
                               "frozen_designs_sha256":sha(OUT/"frozen_designs.json"),
                               "protocol_sha256":sha(OUT/"physical_protocol.json"),
                               "runner_sha256":sha(Path(__file__)),"max_workers":MAX_WORKERS,
                               "planned_design_ids":[d["design_id"] for d in frozen["designs"]],
                               "fixed_side_indices":{s:{k:v.tolist() for k,v in side.items()} for s,side in sides.items()}})
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(run_one,d,sides[d["source"]]):d["design_id"] for d in frozen["designs"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                row=future.result()
            except Exception as error:
                row={"design_id":futures[future],"status":"failed","valid":False,
                     "error":f"Uncaught worker {type(error).__name__}: {error}"}
            results.append(row)
            pd.DataFrame(results).to_csv(OUT/"design_progress.csv",index=False)
            print(row["design_id"],row["status"],row.get("p_box_fit_30_199"),flush=True)
    dump(OUT/"run_complete.json",{"job_id":os.environ.get("PBS_JOBID"),"designs_total":len(results),
                                  "designs_valid":sum(bool(r.get("valid")) for r in results),
                                  "designs_failed":sum(not r.get("valid") for r in results),
                                  "result_files":{r["design_id"]:str((RUNS/r["design_id"]/"result.json").relative_to(OUT))
                                                  for r in results if (RUNS/r["design_id"]/"result.json").exists()},
                                  "finished_at_unix":time.time()})


if __name__=="__main__":
    main()
