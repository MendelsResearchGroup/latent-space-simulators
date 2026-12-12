"""Collect every additive-K condition and per-arm effect, retaining failures."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import collect_rc_physical as core

OUT = core.BASE / "additive_mean05"
core.OUT = OUT


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/"frozen_designs.json").read_text())
    protocol=json.loads((OUT/"physical_protocol.json").read_text())
    batch=json.loads((OUT/"run_batch.json").read_text())
    selection=json.loads((OUT/"frozen_selection.json").read_text())
    if frozen["protocol_sha256"]!=core.sha(OUT/"physical_protocol.json") or batch["frozen_designs_sha256"]!=core.sha(OUT/"frozen_designs.json"):
        raise ValueError("Frozen additive-K provenance mismatch")
    if protocol["selection_sha256"]!=core.sha(OUT/"frozen_selection.json"):
        raise ValueError("Frozen additive-K selection changed")
    designs={row["design_id"]:row for row in frozen["designs"]}
    by_design={}
    for design_id,design in designs.items():
        path=OUT/"runs"/design_id/"result.json"
        if path.exists():
            by_design[design_id]=json.loads(path.read_text())
        else:
            by_design[design_id]={"design_id":design_id,"source":"stiffness_low","trajectory_id":119,
                                  "status":"failed","valid":False,"error":"Missing result.json"}
    rows=[];curves=[]
    metric_keys=("p_box_fit_30_199","p_boundary_fit_30_199","p_box_endpoint_199","p_boundary_endpoint_199",
                 "box_fit_slope_x","box_fit_slope_y","boundary_fit_slope_x","boundary_fit_slope_y",
                 "box_fit_valid_frames","box_fit_total_frames","boundary_fit_valid_frames","boundary_fit_total_frames",
                 "frames_valid","frames_total")
    for condition in frozen["conditions"]:
        result=by_design[condition["design_id"]]
        cid=f"stiffness_low_{condition['objective']}_{condition['kind']}_{condition['trial']}_{condition['polarity']}"
        row={"condition_id":cid,"source":"stiffness_low","trajectory_id":119,
             "objective":condition["objective"],"kind":condition["kind"],"trial":condition["trial"],
             "polarity":condition["polarity"],"design_id":condition["design_id"],
             "pairs_json":json.dumps(condition["pairs"]),
             "signed_delta_k_json":json.dumps(condition["signed_delta_k"]),
             "network_sha256":designs[condition["design_id"]]["network_sha256"],
             "status":result["status"],"valid":bool(result.get("valid",False)),
             "error":result.get("error"),"run_dir":result.get("run_dir"),
             "trajectory_sha256":result.get("trajectory_sha256")}
        row.update({key:result.get(key) for key in metric_keys})
        rows.append(row)
        if row["valid"]:
            curve=pd.read_csv(OUT/result["curve_path"])
            for key in ("condition_id","source","trajectory_id","objective","kind","trial","polarity","design_id"):
                curve[key]=row[key]
            curves.append(curve)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"physical_results.csv",index=False)
    pd.concat(curves,ignore_index=True).to_csv(OUT/"physical_curves.csv",index=False) if curves else pd.DataFrame().to_csv(OUT/"physical_curves.csv",index=False)
    baseline=table.loc[table.kind=="baseline"].iloc[0]
    side={k:np.asarray(v,dtype=int) for k,v in batch["fixed_side_indices"]["stiffness_low"].items()}
    replay=(core.baseline_replay("stiffness_low",baseline.design_id,baseline,side) if baseline.valid else
            {"source":"stiffness_low","status":"baseline_failed","error":baseline.error})
    core.dump(OUT/"baseline_replay.json",replay)
    baseline_curve=(pd.read_csv(OUT/by_design[baseline.design_id]["curve_path"]).iloc[:200] if baseline.valid else None)
    effects=[];effect_curves=[]
    for _,row in table.loc[table.kind!="baseline"].iterrows():
        result={"condition_id":row.condition_id,"source":"stiffness_low","objective":row.objective,
                "kind":row.kind,"trial":int(row.trial),"polarity":int(row.polarity),
                "design_id":row.design_id,"baseline_design_id":baseline.design_id,
                "baseline_valid":bool(baseline.valid),"valid":bool(row.valid and baseline.valid),
                "failure":None if row.valid and baseline.valid else (row.error or baseline.error),
                "edit_count":len(designs[row.design_id]["changes"]),
                "k_match_mean_absolute_log_distance":None,"k_match_max_absolute_log_distance":None,
                "actual_edit_l1":None,"actual_edit_l2":None,"max_edit_vector_mismatch_vs_top":None}
        changes=designs[row.design_id]["changes"]
        edit=np.asarray([v["actual_delta_k"] for v in changes],dtype=float)
        top_delta=np.asarray([v["actual_delta_k"][str(int(row.polarity))]
                              for v in selection["selection"][row.objective]["top"]],dtype=float)
        result["actual_edit_l1"]=float(np.abs(edit).sum())
        result["actual_edit_l2"]=float(np.linalg.norm(edit))
        result["max_edit_vector_mismatch_vs_top"]=float(np.max(np.abs(edit-top_delta)))
        if row.kind=="random":
            matches=selection["selection"][row.objective]["random_trials"][int(row.trial)]
            distances=[item["absolute_log_k_distance"] for item in matches]
            result["k_match_mean_absolute_log_distance"]=float(np.mean(distances))
            result["k_match_max_absolute_log_distance"]=float(max(distances))
        if result["valid"]:
            for key in ("p_box_fit_30_199","p_boundary_fit_30_199","p_box_endpoint_199","p_boundary_endpoint_199"):
                result["delta_"+key]=float(row[key]-baseline[key])
            curve=pd.read_csv(OUT/by_design[row.design_id]["curve_path"]).iloc[:200]
            diff=curve[["delta_ly","epsilon_x","epsilon_y","shape_residual_length"]].to_numpy()-baseline_curve[["delta_ly","epsilon_x","epsilon_y","shape_residual_length"]].to_numpy()
            for col,values in zip(("delta_ly","epsilon_x","epsilon_y","shape_residual_length"),diff.T):
                result[f"delta_{col}_curve_rms_0_199"]=rms(values)
            effect=curve[["frame","epsilon_x","epsilon_y","delta_ly","shape_residual_length"]].copy()
            effect.columns=["frame","edited_epsilon_x","edited_epsilon_y","edited_delta_ly","edited_shape_residual_length"]
            effect["baseline_epsilon_x"]=baseline_curve.epsilon_x.to_numpy()
            effect["baseline_epsilon_y"]=baseline_curve.epsilon_y.to_numpy()
            effect["baseline_delta_ly"]=baseline_curve.delta_ly.to_numpy()
            effect["baseline_shape_residual_length"]=baseline_curve.shape_residual_length.to_numpy()
            for col in ("epsilon_x","epsilon_y","delta_ly","shape_residual_length"):
                effect["effect_"+col]=effect["edited_"+col]-effect["baseline_"+col]
            for key in ("condition_id","objective","kind","trial","polarity","design_id"):
                effect[key]=row[key]
            effect_curves.append(effect)
        effects.append(result)
    effects=pd.DataFrame(effects)
    effects.to_csv(OUT/"physical_effects.csv",index=False)
    pd.concat(effect_curves,ignore_index=True).to_csv(OUT/"effect_curves_0_199.csv",index=False) if effect_curves else pd.DataFrame().to_csv(OUT/"effect_curves_0_199.csv",index=False)
    core.dump(OUT/"physical_completion.json",{"job_id":batch["job_id"],"designs_total":len(designs),
        "designs_valid":sum(bool(v.get("valid")) for v in by_design.values()),
        "conditions_mapped":len(table),"conditions_valid":int(table.valid.sum()),
        "arms_total":len(effects),"arms_valid":int(effects.valid.sum()),
        "failed_design_ids":[key for key,value in by_design.items() if not value.get("valid")],
        "physical_results_sha256":core.sha(OUT/"physical_results.csv"),
        "physical_curves_sha256":core.sha(OUT/"physical_curves.csv"),
        "physical_effects_sha256":core.sha(OUT/"physical_effects.csv"),
        "effect_curves_sha256":core.sha(OUT/"effect_curves_0_199.csv"),
        "baseline_replay_sha256":core.sha(OUT/"baseline_replay.json"),
        "collector_sha256":core.sha(Path(__file__))})
    print(json.dumps({"designs":len(designs),"mapped_conditions":len(table),
                      "valid_conditions":int(table.valid.sum()),"arms":len(effects),
                      "valid_arms":int(effects.valid.sum())},indent=2))


if __name__=="__main__":
    main()
