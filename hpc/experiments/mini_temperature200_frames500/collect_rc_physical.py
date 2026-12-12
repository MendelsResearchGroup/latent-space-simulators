"""Collect all frozen physical edits, including failures, without selection."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"notebooks/results/mini_temperature200_rc_edge_sensitivity"
OUT=BASE/"physical_v2"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):
            h.update(block)
    return h.hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def side_measures(pos,sides):
    x=pos[:,sides["right"],0].mean(1)-pos[:,sides["left"],0].mean(1)
    y=pos[:,sides["top"],1].mean(1)-pos[:,sides["bottom"],1].mean(1)
    return x,y


def baseline_replay(source,design_id,record,sides):
    manifest=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    source_index=int(record["trajectory_id"])
    original=torch.load(manifest["datasets"][source]["records"][source_index]["trajectory_path"],
                        weights_only=False,map_location="cpu")[:200]
    original_pos=np.stack([g.x[:,:2].detach().cpu().numpy() for g in original])
    original_box=np.asarray([[g.box.x1,g.box.x2,g.box.y1,g.box.y2] for g in original],dtype=float)
    replay=np.load(OUT/"runs"/design_id/"trajectory_0_499.npz")
    replay_pos=replay["positions"][:200];replay_box=replay["boxes"][:200,:4]
    if original_pos.shape!=replay_pos.shape or original_box.shape!=replay_box.shape:
        raise ValueError("Baseline replay dimensions differ from original")
    original_width,original_height=side_measures(original_pos,sides)
    replay_width,replay_height=side_measures(replay_pos,sides)
    return {"source":source,"trajectory_id":source_index,"baseline_design_id":str(design_id),
            "frame_count":200,"nodes":original_pos.shape[1],
            "position_max_abs":float(np.abs(original_pos-replay_pos).max()),
            "position_rms":float(np.sqrt(np.mean((original_pos-replay_pos)**2))),
            "box_bound_max_abs":float(np.abs(original_box-replay_box).max()),
            "boundary_width_max_abs":float(np.abs(original_width-replay_width).max()),
            "boundary_height_max_abs":float(np.abs(original_height-replay_height).max()),
            "original_source_trajectory_sha256":manifest["datasets"][source]["records"][source_index]["trajectory_sha256"]}


def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/"frozen_designs.json").read_text())
    protocol=json.loads((OUT/"physical_protocol.json").read_text())
    batch=json.loads((OUT/"run_batch.json").read_text())
    if frozen["protocol_sha256"]!=sha(OUT/"physical_protocol.json") or batch["frozen_designs_sha256"]!=sha(OUT/"frozen_designs.json"):
        raise ValueError("Frozen provenance mismatch")
    designs={d["design_id"]:d for d in frozen["designs"]}
    rows=[];curves=[];by_design={}
    for design_id,design in designs.items():
        path=OUT/"runs"/design_id/"result.json"
        if path.exists():
            row=json.loads(path.read_text())
        else:
            row={"design_id":design_id,"source":design["source"],"trajectory_id":design["trajectory_id"],
                 "status":"failed","valid":False,"error":"Missing result.json"}
        by_design[design_id]=row
    for condition in frozen["conditions"]:
        design_id=condition["design_id"]
        result=by_design[design_id]
        cid=f"{condition['source']}_{condition['objective']}_{condition['kind']}_{condition['trial']}_{condition['polarity']}"
        row={"condition_id":cid,"source":condition["source"],"trajectory_id":condition["trajectory_id"],
             "objective":condition["objective"],"kind":condition["kind"],"trial":condition["trial"],
             "polarity":condition["polarity"],"design_id":design_id,"pairs_json":json.dumps(condition["pairs"]),
             "signed_logk_json":json.dumps(condition["signed_logk"]),
             "network_sha256":designs[design_id]["network_sha256"],
             "status":result["status"],"valid":bool(result.get("valid",False)),
             "error":result.get("error"),"run_dir":result.get("run_dir"),
             "trajectory_sha256":result.get("trajectory_sha256")}
        for key in ("p_box_fit_30_199","p_boundary_fit_30_199","p_box_endpoint_199","p_boundary_endpoint_199",
                    "box_fit_slope_x","box_fit_slope_y","boundary_fit_slope_x","boundary_fit_slope_y",
                    "box_fit_valid_frames","box_fit_total_frames","boundary_fit_valid_frames","boundary_fit_total_frames",
                    "frames_valid","frames_total","shape_length_rms_0_199","raw_delta_ly_rms_0_199"):
            row[key]=result.get(key)
        rows.append(row)
        if row["valid"]:
            curve=pd.read_csv(OUT/result["curve_path"])
            for key in ("condition_id","source","trajectory_id","objective","kind","trial","polarity","design_id"):
                curve[key]=row[key]
            curves.append(curve)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"physical_results.csv",index=False)
    allcurves=pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()
    allcurves.to_csv(OUT/"physical_curves.csv",index=False)
    side={s:{k:np.asarray(v,dtype=int) for k,v in groups.items()} for s,groups in batch["fixed_side_indices"].items()}
    parity=[]
    for source in sorted(side):
        baseline=table.loc[(table.source==source)&(table.kind=="baseline")].iloc[0]
        if baseline.valid:
            parity.append(baseline_replay(source,baseline.design_id,baseline,side[source]))
        else:
            parity.append({"source":source,"baseline_design_id":baseline.design_id,
                           "status":"baseline_failed","error":baseline.error})
    dump(OUT/"baseline_replay.json",parity)
    model=pd.read_csv(BASE/"symmetric_effects.csv")
    comparison=[]
    for (source,objective,kind,trial),group in table.loc[table.kind!="baseline"].groupby(["source","objective","kind","trial"],sort=True):
        baseline=table.loc[(table.source==source)&(table.kind=="baseline")].iloc[0]
        record={"source":source,"objective":objective,"kind":kind,"trial":trial,
                "baseline_design_id":baseline.design_id,"baseline_valid":bool(baseline.valid),
                "valid":False,"failure":None,"paired_count":2,"paired_valid":int(group.valid.sum()),
                "random_group_count":10}
        if len(group)!=2 or set(group.polarity)!={-1,1} or not baseline.valid or not group.valid.all():
            record["failure"]="Missing or invalid baseline/± design"
            comparison.append(record)
            continue
        minus=group.loc[group.polarity==-1].iloc[0]
        plus=group.loc[group.polarity==1].iloc[0]
        record.update(minus_design_id=minus.design_id,plus_design_id=plus.design_id)
        for estimator in ("box","boundary"):
            key=f"p_{estimator}_fit_30_199"
            record[f"odd_{key}"]=float((plus[key]-minus[key])/2)
            record[f"even_{key}"]=float((plus[key]+minus[key])/2-baseline[key])
            key2=f"p_{estimator}_endpoint_199"
            record[f"odd_{key2}"]=float((plus[key2]-minus[key2])/2)
            record[f"even_{key2}"]=float((plus[key2]+minus[key2])/2-baseline[key2])
        cplus=pd.read_csv(OUT/by_design[plus.design_id]["curve_path"]).iloc[:200]
        cminus=pd.read_csv(OUT/by_design[minus.design_id]["curve_path"]).iloc[:200]
        cbase=pd.read_csv(OUT/by_design[baseline.design_id]["curve_path"]).iloc[:200]
        for column,label in (("delta_ly","raw_delta_ly"),("shape_residual_length","shape_length"),
                             ("epsilon_y","raw_epsilon_y")):
            odd=(cplus[column].to_numpy()-cminus[column].to_numpy())/2
            even=(cplus[column].to_numpy()+cminus[column].to_numpy())/2-cbase[column].to_numpy()
            record[f"odd_{label}_curve_rms_0_199"]=float(np.sqrt(np.mean(odd**2)))
            record[f"even_{label}_curve_rms_0_199"]=float(np.sqrt(np.mean(even**2)))
        for mode,field in (("autonomous_rollout","model_rollout_odd_p_fit_30_199"),
                           ("conditional_ae","model_ae_odd_p_fit_30_199")):
            match=model.loc[(model.source==source)&(model.objective==objective)&
                            (model.kind==kind)&(model.trial==trial)&(model["mode"]==mode)]
            if len(match)!=1:
                raise ValueError("Frozen model comparison key mismatch")
            record[field]=float(match.iloc[0].odd_fit_p)
        record["valid"]=True
        comparison.append(record)
    pd.DataFrame(comparison).to_csv(OUT/"physical_comparison.csv",index=False)
    dump(OUT/"physical_completion.json",{"job_id":batch["job_id"],"conditions_total":len(table),
         "conditions_valid":int(table.valid.sum()),"conditions_failed":int((~table.valid).sum()),
         "designs_total":len(designs),"designs_valid":sum(bool(r.get("valid")) for r in by_design.values()),
         "comparisons_total":len(comparison),"comparisons_valid":sum(bool(r["valid"]) for r in comparison),
         "physical_results_sha256":sha(OUT/"physical_results.csv"),
         "physical_curves_sha256":sha(OUT/"physical_curves.csv"),
         "physical_comparison_sha256":sha(OUT/"physical_comparison.csv"),
         "baseline_replay_sha256":sha(OUT/"baseline_replay.json"),
         "collector_sha256":sha(Path(__file__)),
         "failed_design_ids":[key for key,val in by_design.items() if not val.get("valid")]})
    print(json.dumps({"conditions":len(table),"valid":int(table.valid.sum()),
                      "comparisons":len(comparison),"comparisons_valid":sum(bool(r["valid"]) for r in comparison)},indent=2))


if __name__=="__main__":
    main()
