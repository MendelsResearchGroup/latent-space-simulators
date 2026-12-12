"""Frozen-AE latent MLP width/loss-horizon pilot on shared cached trajectories."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
from lss.dynamics.propagator import make_latent_propagator

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT/"notebooks/results/mixed200_reduced_prop_capacity"
PROTOCOL = json.loads((CODE/"protocol.json").read_text())
STARTS = tuple(range(1,468))


def frozen_runner():
    path = ROOT/PROTOCOL["prop_frozen_code"]/"run.py"
    spec = importlib.util.spec_from_file_location("frozen_reduced_prop_runner",path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = frozen_runner()


def train_statistics(train:list[dict]):
    z = torch.cat([item["z"][1:468] for item in train])
    dz = torch.cat([item["z"][2:469]-item["z"][1:468] for item in train])
    context = torch.stack([item["context"] for item in train])
    assert len(z)==len(dz)==40*467 and len(context)==40
    return {"z_mean":z.mean(0),"z_std":z.std(0).clamp_min(1e-6),
        "dz_mean":dz.mean(0),"dz_std":dz.std(0).clamp_min(1e-6),
        "context_mean":context.mean(0),"context_std":context.std(0).clamp_min(1e-6),
        "fit_start_range":[1,467],"fit_networks":len(train)}


def main(arm_name:str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    arm = PROTOCOL["arms"][arm_name]
    assert M.sha(ROOT/PROTOCOL["frozen_ae"])==PROTOCOL["frozen_ae_sha256"]
    assert M.sha(ROOT/PROTOCOL["prop_frozen_code"]/"manifest.json")==PROTOCOL["prop_code_manifest_sha256"]
    train,val,cache_receipt = P.load_cache()  # verifies all three frozen cache hashes
    assert cache_receipt["frozen_ae_sha256"]==PROTOCOL["frozen_ae_sha256"]
    ae,norm = M.load_ae()
    assert not any(p.requires_grad for p in ae.parameters())
    stats = train_statistics(train)
    model = make_latent_propagator(2,arm["hidden_width"],model_type="delta_mlp",
        context_dim=16,graph_context_dim=16,context_pool_mode="mean")
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows = [(i,t) for i in range(40) for t in STARTS]
    assert len(rows)==18680 and max(STARTS)+arm["loss_horizon"]<=499
    folder = OUT/arm_name
    folder.mkdir(exist_ok=False)
    M.dump(folder/"recipe.json",{"arm":arm_name,"seed":123,
        "hidden_width":arm["hidden_width"],"loss_horizon":arm["loss_horizon"],
        "job_id":os.environ.get("PBS_JOBID"),"protocol_sha256":M.sha(CODE/"protocol.json"),
        "code_manifest_sha256":M.sha(CODE/"manifest.json"),
        "frozen_prop_manifest_sha256":PROTOCOL["prop_code_manifest_sha256"],
        "frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],
        "cache_manifest_sha256":M.sha(ROOT/PROTOCOL["cache_receipt"]),
        "cache_files_sha256":cache_receipt["files_sha256"],
        "training_starts":[1,467],"train_passes":60,"batch_graphs":32,
        "validation_frames":[50,100,200],"response_training_or_selection":False,
        "final_test_used":False})
    arm_training={"history":1,"loss_horizon":arm["loss_horizon"]}
    history,best,steps=[],float("inf"),0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total=0.0
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            loss=P.training_loss(model,arm_training,stats,train,part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            total+=float(loss.detach())*len(part)
        score,sources=P.validate(model,1,stats,val,ae,norm)
        assert np.isfinite(score) and all(np.isfinite(v) for v in sources.values())
        history.append({"epoch":epoch,"optimizer_steps":steps,
            "train_standardized_free_run_mse":total/len(rows),
            "val_autonomous_physical_position_mse":score,
            **{f"val_{name}":v for name,v in sources.items()}})
        pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
        print(arm_name,epoch,score,flush=True)
        if not np.isfinite(best) or score<best*(1-1e-6):
            best,best_epoch=score,epoch
            torch.save({"model_state_dict":copy.deepcopy(model.state_dict()),
                "stats":stats,"selected_epoch":best_epoch,"validation_mse":best},folder/"model.pt")
    checkpoint=torch.load(folder/"model.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    M.dump(folder/"fit_completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "selected_epoch":best_epoch,"selected_validation_mse":best,
        "relative_selection_tolerance":1e-6,"optimizer_steps":steps,"passes":60,
        "unique_starts_per_pass":len(rows),"checkpoint_sha256":M.sha(folder/"model.pt"),
        "frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],
        "trained_parameter_count":sum(p.numel() for p in model.parameters()),
        "fit_wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train,val
    P.evaluate(folder,model,1,stats,ae,norm)  # development cache is loaded only now
    M.dump(folder/"completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "checkpoint_sha256":M.sha(folder/"model.pt"),
        "development_ids":list(range(80,120)),"sources":PROTOCOL["sources"],
        "horizons":[50,100,150,200],"final_test_used":False,
        "total_wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=tuple(PROTOCOL["arms"]),required=True)
    main(parser.parse_args().arm)
