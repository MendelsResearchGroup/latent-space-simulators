"""Freeze conditional AE and autonomous AE40/prop40 responses to all saved edits."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"src"),str(ROOT.parent/"MetaForge/src"),str(ROOT/"tools/analysis"),
                str(ROOT/"hpc/experiments/mini_temperature200_frames500")]
from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.position_evaluation import _pref
from lss.dynamics.training import (decode_latent_positions,encode_frame_latent,
                                   encode_reference_context,latent_step)
from run_200md_rc_edge_sensitivity import grouped_springs,load_one
from fast_rc_model_edits import edited_reference
from prepare_rc_physical import dump,sha

OUT = ROOT/"notebooks/results/mini_temperature200_rc40_early"
MODEL = ROOT/"notebooks/results/mini_temperature200_bend_scaling/count40_propagator_seed123"
AE = ROOT/"notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
MANIFEST = ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json"
ENDPOINTS = (5,10,20,30,40,50)
FIT = np.arange(10,51)


def strain(xy,sides,half,center,width,height):
    pos = xy.detach().cpu().double().numpy()*half+center
    w = pos[sides["right"],0].mean()-pos[sides["left"],0].mean()
    h = pos[sides["top"],1].mean()-pos[sides["bottom"],1].mean()
    return float(w/width-1),float(h/height-1)


def metrics(curve):
    x,y = curve[:,0],curve[:,1]
    if curve.shape!=(51,2) or not np.isfinite(curve).all():
        raise ValueError("Incomplete or nonfinite predicted strain curve")
    bx,by = float(np.polyfit(FIT,x[FIT],1)[0]),float(np.polyfit(FIT,y[FIT],1)[0])
    fit = -by/bx if abs(bx)>1e-12 else float("nan")
    result = {"p_fit_10_50":fit,"fit_valid_frames":41,"fit_total_frames":41}
    for frame in ENDPOINTS:
        result[f"p_endpoint_{frame}"] = -float(y[frame]/x[frame]) if abs(x[frame])>1e-12 else float("nan")
    if not all(math.isfinite(value) for key,value in result.items() if key.startswith("p_")):
        raise ValueError("Undefined predicted p-ratio")
    return result


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","8")))
    if (OUT/"prediction_freeze.json").exists():
        raise FileExistsError("Prediction freeze exists")
    frozen = json.loads((OUT/"frozen_designs.json").read_text())
    selection = json.loads((OUT/"selection.json").read_text())
    protocol = json.loads((OUT/"physical_protocol.json").read_text())
    if frozen["protocol_sha256"]!=sha(OUT/"physical_protocol.json") or protocol["selection_sha256"]!=sha(OUT/"selection.json"):
        raise ValueError("Frozen edit provenance changed")
    if len(frozen["conditions"])!=46 or len(frozen["designs"])!=45:
        raise ValueError("Wrong frozen edit count")
    if sha(AE)!=selection["model_sha256"]:
        raise ValueError("Ranking AE changed")
    recipe = json.loads((MODEL/"propagator_recipe.json").read_text())
    if recipe["ae_sha256"]!=sha(AE):
        raise ValueError("Matching propagator did not pin ranking AE")
    checkpoint = MODEL/"propagator.pt"
    bundle = load_experiment_bundle(checkpoint,cfg=recipe["config"],device="cpu")
    if bundle["params"]["edge_mode"]!="compact_stored":
        raise ValueError("Unexpected edge mode")
    bundle["ae"].eval();bundle["dyn"].eval()
    for model in (bundle["ae"],bundle["dyn"]):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    manifest = json.loads(MANIFEST.read_text())
    sim = load_one(bundle,manifest,"stiffness_low",119)
    pairs,group_index,k = grouped_springs(sim)
    pref,inversion_error = _pref(sim[0])
    sides = directional_side_indices_from_box(pref,quantile=.10)
    half = sim[0].reference_box_half_extent.detach().cpu().double().numpy()[:2]
    center = sim[0].reference_box_center.detach().cpu().double().numpy()[:2]
    original = pref.x[:,:2].numpy()
    width = original[sides["right"],0].mean()-original[sides["left"],0].mean()
    height = original[sides["top"],1].mean()-original[sides["bottom"],1].mean()
    if min(abs(width),abs(height))<=1e-12:
        raise ValueError("Degenerate original side span")
    truth = np.asarray([strain(graph.x[:,:2],sides,half,center,width,height) for graph in sim[:51]])
    truth_summary = metrics(truth)
    designs = {row["design_id"]:row for row in frozen["designs"]}
    predictions,curves = {},[]
    with torch.no_grad():
        for design_id,design in designs.items():
            if sha(OUT/design["network_path"])!=design["network_sha256"] or sha(OUT/design["script_path"])!=design["script_sha256"]:
                raise ValueError(f"Frozen design input changed: {design_id}")
            edited,actual_delta = edited_reference(sim,pairs,group_index,k,design["changes"])
            contexts = encode_reference_context(bundle["ae"],edited,pos_dim=2,
                normalizers=bundle["normalizers"],device="cpu",include_temperature=False,
                include_source_id=False,pool_mode="mean")
            z = encode_frame_latent(bundle["ae"],edited,0,pos_dim=2,
                node_feature_mode=bundle["params"]["node_feature_mode"],
                normalizers=bundle["normalizers"],device="cpu")
            per_mode = {"conditional_ae":[],"autonomous_rollout":[]}
            for frame in range(51):
                if frame:
                    z = latent_step(bundle["dyn"],z,bundle["latent_stats"],context=contexts,loss_mode="delta")
                observed = encode_frame_latent(bundle["ae"],edited,frame,pos_dim=2,
                    node_feature_mode=bundle["params"]["node_feature_mode"],
                    normalizers=bundle["normalizers"],device="cpu")
                for mode,latent in (("conditional_ae",observed),("autonomous_rollout",z)):
                    xy = decode_latent_positions(bundle["ae"],edited,latent,frame,pos_dim=2,
                        ae_target_mode=bundle["params"]["ae_target_mode"],
                        normalizers=bundle["normalizers"],device="cpu")
                    ex,ey = strain(xy,sides,half,center,width,height)
                    per_mode[mode].append((ex,ey))
                    curves.append({"design_id":design_id,"mode":mode,"frame":frame,
                        "epsilon_x":ex,"epsilon_y":ey,"delta_ly":ey*height,
                        "z0":float(latent[0]),"z1":float(latent[1])})
            for mode,values in per_mode.items():
                predictions[design_id,mode] = {**metrics(np.asarray(values)),
                    "edit_l2_k":float(torch.linalg.vector_norm(actual_delta)),
                    "physical_inversion_error":float(inversion_error)}
            print(design_id,"predicted",flush=True)
    if len(predictions)!=90 or len(curves)!=45*2*51:
        raise ValueError("Missing model predictions")
    baseline = next(row["design_id"] for row in frozen["conditions"] if row["kind"]=="baseline")
    route = pd.DataFrame(curves)
    baseline_curves = {mode:route[(route.design_id==baseline)&(route["mode"]==mode)].sort_values("frame")
                       for mode in ("conditional_ae","autonomous_rollout")}
    rows = []
    for condition in frozen["conditions"]:
        for mode in baseline_curves:
            design_id = condition["design_id"]
            result = predictions[design_id,mode]
            base = predictions[baseline,mode]
            row = {key:condition[key] for key in ("design_id","objective","kind","trial","polarity")}
            row.update(mode=mode,**result)
            for key in ("p_fit_10_50",*(f"p_endpoint_{frame}" for frame in ENDPOINTS)):
                row["delta_"+key] = result[key]-base[key]
            edited_curve = route[(route.design_id==design_id)&(route["mode"]==mode)].sort_values("frame")
            baseline_curve = baseline_curves[mode]
            diff = edited_curve.delta_ly.to_numpy()-baseline_curve.delta_ly.to_numpy()
            row["effect_delta_ly_rms_0_50"] = float(np.sqrt(np.mean(diff**2)))
            row["motion_shift_delta_ly_rms_0_50"] = float(np.sqrt(np.mean((diff-diff[0])**2)))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"model_predictions.csv",index=False)
    route.to_csv(OUT/"model_curves.csv",index=False)
    dump(OUT/"prediction_freeze.json",{"status":"model_only_complete_before_lammps",
        "job_id":os.environ.get("PBS_JOBID"),"source":"stiffness_low","trajectory_id":119,
        "conditions":46,"unique_designs":45,"frames":[0,50],"fit_frames":[10,50],
        "modes":["conditional_ae","autonomous_rollout"],"truth_baseline":truth_summary,
        "frozen_designs_sha256":sha(OUT/"frozen_designs.json"),
        "selection_sha256":sha(OUT/"selection.json"),"ae_sha256":sha(AE),
        "propagator_sha256":sha(checkpoint),"propagator_recipe_sha256":sha(MODEL/"propagator_recipe.json"),
        "model_predictions_sha256":sha(OUT/"model_predictions.csv"),
        "model_curves_sha256":sha(OUT/"model_curves.csv"),"predictor_sha256":sha(Path(__file__))})


if __name__ == "__main__":
    main()
