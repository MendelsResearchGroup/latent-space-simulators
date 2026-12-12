#!/usr/bin/env python3
"""Held-out 0--199 AE reconstruction diagnostics for the decorrelation pilot."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from graph_utils import directional_side_indices_from_box
from lss.dynamics._compat.experiment import _load_ae_cache
from lss.dynamics.experiment import resolve_train_val_test
from lss.dynamics.position_evaluation import evaluate_autoencoder
from lss.dynamics.training import decode_latent_to_graph, encode_frame_latent

ROOT=Path(os.environ["LSS_PROJECT_ROOT"]); CODE=Path(__file__).resolve().parent; OUT=ROOT/"notebooks/results/mini_temperature200_decorrelation"
MANIFEST=ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json"; SOURCES=("node_low","stiffness_low"); FRAMES=200
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def source(name, path, ids):
 spec={"name":name,"label":name,"path":path,"train_count":0,"val_count":len(ids),"split_indices":{"train":[],"val":ids,"test":[]}}
 return {"name":name,"label":name,"path":path,"dataset_name":name,"source_name":name,"coordinate_normalization":"position_normalization","dataset_mixture":[spec]}
def width_strain(graph, sides, width0, height0):
 xy=graph.x[:,:2].detach().cpu().numpy(); return ((xy[sides["right"],0].mean()-xy[sides["left"],0].mean()-width0)/width0,(xy[sides["top"],1].mean()-xy[sides["bottom"],1].mean()-height0)/height0)
def r2(a,b):
 a,b=np.asarray(a),np.asarray(b); d=((a-a.mean())**2).sum(); return float(1-((a-b)**2).sum()/d) if len(a)>1 and d>0 else float("nan")
@torch.no_grad()
def strain_rows(result,sims):
 rows=[]; model=result["ae"]; model.eval(); p=result["params"]; n=result["normalizers"]
 from lss.dynamics.position_evaluation import physical, _pref
 for sim in sims:
  ref=sim[0]; pref,_=_pref(ref); sides=directional_side_indices_from_box(pref,quantile=.10); xy=pref.x[:,:2].numpy(); w0=xy[sides["right"],0].mean()-xy[sides["left"],0].mean(); h0=xy[sides["top"],1].mean()-xy[sides["bottom"],1].mean()
  for f in range(FRAMES):
   z=encode_frame_latent(model,sim,f,pos_dim=2,node_feature_mode=p["node_feature_mode"],normalizers=n,device="cpu")
   pred=decode_latent_to_graph(model,sim,z,f,pos_dim=2,ae_target_mode=p["ae_target_mode"],normalizers=n,device="cpu")
   truth=physical(sim[f],ref); prediction=physical(pred,ref)
   if f==0: truth.x[:,:2]=pref.x[:,:2]
   tx,ty=width_strain(truth,sides,w0,h0); px,py=width_strain(prediction,sides,w0,h0)
   rows.append({"source":str(ref.source_name),"trajectory_id":int(ref.source_sim_id),"frame":f,"z0":float(z.reshape(-1)[0]),"z1":float(z.reshape(-1)[1]),"true_strain_x":tx,"true_strain_y":ty,"pred_strain_x":px,"pred_strain_y":py})
 return pd.DataFrame(rows)
def ols(group,end):
 x=group.loc[group.frame.between(0,end),["true_strain_x","true_strain_y"]].to_numpy(float); y=group.loc[group.frame.between(0,end),["pred_strain_x","pred_strain_y"]].to_numpy(float)
 good=np.isfinite(x).all(1)&np.isfinite(y).all(1)
 if good.sum()!=end+1: return np.nan,np.nan,int(good.sum())
 def ratio(a):
  if ((a[:,0]-a[:,0].mean())**2).sum()<=0:return np.nan
  return float(-np.linalg.lstsq(np.c_[np.ones(len(a)),a[:,0]],a[:,1],rcond=None)[0][1])
 return ratio(x[good]),ratio(y[good]),int(good.sum())
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--arm",required=True,choices=("control","decorrelated"));a=ap.parse_args();torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
 folder=OUT/f"{a.arm}{os.environ.get('LSS_RUN_SUFFIX','')}"; recipe=json.loads((folder/"recipe.json").read_text()); result=_load_ae_cache(folder/"ae.pt",recipe["config"],device="cpu")
 manifest=json.loads(MANIFEST.read_text()); all_sims=[]
 for name in SOURCES:
  entry=manifest["datasets"][name]; ids=list(range(40,120)); _,sims,_,_=resolve_train_val_test(source(name,entry["cache_path"],ids),result["params"],split_seed=123); assert [int(x[0].source_sim_id) for x in sims]==ids; all_sims.extend(sims)
 evaluate_autoencoder({**result,"test_data":all_sims},seed=123,latent_dim=2,output=folder/"test",horizon=199,split="test")
 strains=strain_rows(result,all_sims); strains.to_csv(folder/"test/strain_per_frame.csv",index=False)
 strains[["source","trajectory_id","frame","z0","z1"]].to_csv(folder/"test/low_temperature_latents.csv",index=False)
 latent_summary=[]
 for (name,tid),g in strains.groupby(["source","trajectory_id"]):
  g=g.sort_values("frame"); delta=g[["z0","z1"]].to_numpy(float)-g.loc[g.frame.eq(0),["z0","z1"]].to_numpy(float)[0]
  for label,last in (("first20",19),("full199",199)):
   d=delta[:last+1]; centered=d-d.mean(axis=0,keepdims=True); std=np.sqrt((centered*centered).mean(axis=0)+1e-8); corr=float((centered[:,0]*centered[:,1]).mean()/np.sqrt((centered[:,0]**2).mean()*(centered[:,1]**2).mean()+1e-8))
   latent_summary.append({"source":name,"trajectory_id":tid,"window":label,"last_frame":last,"abs_correlation":abs(corr),"correlation":corr,"std_z0":std[0],"std_z1":std[1]})
 pd.DataFrame(latent_summary).to_csv(folder/"test/within_trajectory_latent_summary.csv",index=False)
 summary=[]
 for horizon in (20,50,100,199):
  values=[]
  for (name,tid),g in strains.groupby(["source","trajectory_id"]):
   t,pair,count=ols(g,horizon);values.append({"source":name,"trajectory_id":tid,"horizon":horizon,"true_p_ratio":t,"pred_p_ratio":pair,"valid_frames":count,"total_frames":horizon+1})
  table=pd.DataFrame(values); table.to_csv(folder/f"test/strain_ols_h{horizon}_per_network.csv",index=False)
  for name,g in table.groupby("source"):
   good=g.dropna(subset=["true_p_ratio","pred_p_ratio"]);summary.append({"source":name,"horizon":horizon,"p_ratio_r2":r2(good.true_p_ratio,good.pred_p_ratio),"valid":len(good),"total":len(g),"valid_frames_per_network":horizon+1})
 pd.DataFrame(summary).to_csv(folder/"test/strain_ols_summary.csv",index=False)
 (folder/"completed.json").write_text(json.dumps({"status":"completed","arm":a.arm,"heldout_ids":[40,119],"frames":[0,199],"checkpoint_sha256":sha(folder/"ae.pt"),"test_used_for_selection":False},indent=2)+"\n")
if __name__=="__main__":main()
