"""Four-arm frozen-AE latent propagator factorial with autonomous position selection."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import common as M
import latent as L
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT/"notebooks/results/mixed200_reduced_prop_focus"
PROTOCOL = json.loads((CODE/"protocol.json").read_text())
VAL_FRAMES = (50,100,200)
TRAIN_STARTS = tuple(range(1,492))


class History2DeltaMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20,64),nn.GELU(),nn.Linear(64,64),
                                 nn.GELU(),nn.Linear(64,2))
        nn.init.xavier_uniform_(self.net[-1].weight)
        self.net[-1].weight.data.mul_(0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,z,dz,context):
        return self.net(torch.cat((z,dz,context),dim=-1))


def load_cache():
    cache = OUT/"cache"
    receipt = json.loads((cache/"cache_manifest.json").read_text())
    assert receipt["status"]=="completed"
    assert receipt["frozen_ae_sha256"]==PROTOCOL["frozen_ae_sha256"]
    assert receipt["protocol_sha256"]==M.sha(CODE/"protocol.json")
    assert receipt["code_manifest_sha256"]==M.sha(CODE/"manifest.json")
    assert receipt["data_manifest_sha256"]==M.sha(ROOT/PROTOCOL["data_manifest"])
    assert receipt["split_sha256"]==M.sha(ROOT/PROTOCOL["split"])
    assert receipt["development_used_for_training_or_selection"] is False
    files = receipt["files_sha256"]
    assert all(M.sha(cache/f"{name}.pt")==files[name] for name in ("training","validation","development"))
    train = torch.load(cache/"training.pt",map_location="cpu",weights_only=False)
    val = torch.load(cache/"validation.pt",map_location="cpu",weights_only=False)
    assert len(train)==len(val)==40
    split = json.loads((ROOT/PROTOCOL["split"]).read_text())
    for name in PROTOCOL["sources"]:
        assert [r["trajectory_id"] for r in train if r["source"]==name]==split["train_ids_by_count"]["20"]
        assert [r["trajectory_id"] for r in val if r["source"]==name]==split["validation_ids"]
    return train,val,receipt


def statistics(train):
    z = torch.cat([r["z"][1:492] for r in train])
    dz = torch.cat([r["z"][2:493]-r["z"][1:492] for r in train])
    previous_delta = torch.cat([r["z"][1:492]-r["z"][:491] for r in train])
    context = torch.stack([r["context"] for r in train])
    return {"z_mean":z.mean(0),"z_std":z.std(0).clamp_min(1e-6),
        "dz_mean":dz.mean(0),"dz_std":dz.std(0).clamp_min(1e-6),
        "prev_dz_mean":previous_delta.mean(0),
        "prev_dz_std":previous_delta.std(0).clamp_min(1e-6),
        "context_mean":context.mean(0),"context_std":context.std(0).clamp_min(1e-6),
        "fit_start_range":[1,491],"fit_networks":len(train)}


def step(model,history,stats,previous,current,context):
    z = (current-stats["z_mean"])/stats["z_std"]
    ctx = (context-stats["context_mean"])/stats["context_std"]
    if history==1:
        standardized_delta = model(z,ctx)
    else:
        dz = ((current-previous)-stats["prev_dz_mean"])/stats["prev_dz_std"]
        standardized_delta = model(z,dz,ctx)
    return current+standardized_delta*stats["dz_std"]+stats["dz_mean"]


def training_loss(model,arm,stats,train,examples):
    previous = torch.stack([train[i]["z"][t-1] for i,t in examples])
    current = torch.stack([train[i]["z"][t] for i,t in examples])
    context = torch.stack([train[i]["context"] for i,t in examples])
    errors = []
    for k in range(1,arm["loss_horizon"]+1):
        following = step(model,arm["history"],stats,previous,current,context)
        truth = torch.stack([train[i]["z"][t+k] for i,t in examples])
        errors.append(((following-truth)/stats["dz_std"]).square().mean())
        previous,current = current,following  # prediction-only recursion
    return torch.stack(errors).mean()


def rollout_latents(model,history,stats,records):
    previous = torch.stack([r["z"][0] for r in records])
    current = torch.stack([r["z"][1] for r in records])
    context = torch.stack([r["context"] for r in records])
    saved = {}
    for frame in range(2,201):
        following = step(model,history,stats,previous,current,context)
        previous,current = current,following
        if frame in VAL_FRAMES:
            saved[frame] = following
    return saved


@torch.no_grad()
def validate(model,history,stats,val,ae,norm):
    model.eval()
    predictions = rollout_latents(model,history,stats,val)
    by_source = {name:[] for name in PROTOCOL["sources"]}
    for i,item in enumerate(val):
        record = item["record"]
        decoded = L.decode_many(ae,norm,record,
            torch.stack([predictions[frame][i] for frame in VAL_FRAMES]))
        truth = record["positions"][list(VAL_FRAMES)]
        errors = ((decoded-truth)*record["half"]).square().mean((1,2))
        by_source[item["source"]].append(float(errors.mean()))
    source_scores = {name:float(np.mean(values)) for name,values in by_source.items()}
    return float(np.mean(list(source_scores.values()))),source_scores


@torch.no_grad()
def evaluate(folder,model,history,stats,ae,norm):
    cache = OUT/"cache"
    receipt = json.loads((cache/"cache_manifest.json").read_text())
    assert M.sha(cache/"development.pt")==receipt["files_sha256"]["development"]
    development = torch.load(cache/"development.pt",map_location="cpu",weights_only=False)
    assert len(development)==80
    model.eval()
    paths = []
    for item in development:
        record = item["record"]
        record["context"] = item["context"]
        previous,current = item["z"][0],item["z"][1]
        predicted = []
        for _ in range(2,201):
            following = step(model,history,stats,previous.unsqueeze(0),current.unsqueeze(0),
                             item["context"].unsqueeze(0)).squeeze(0)
            previous,current = current,following
            predicted.append(following)
        decoded = L.decode_many(ae,norm,record,torch.stack(predicted))
        positions = torch.cat((record["positions"][:2],decoded),dim=0)
        truth = M.physical_truth(record)
        prediction = M.physical_xy(record,positions)
        prediction[:2] = truth[:2]
        paths.append((record,truth,prediction))
    M.assert_baseline_truth_parity(paths)
    M.score_paths(folder/"latent","latent",paths)


def main(arm_name):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    arm = PROTOCOL["arms"][arm_name]
    folder = OUT/arm_name
    folder.mkdir(exist_ok=False)
    train,val,cache_receipt = load_cache()
    ae,norm = M.load_ae()
    stats = statistics(train)
    model = (make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
             if arm["history"]==1 else History2DeltaMLP())
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows = [(i,t) for i in range(40) for t in TRAIN_STARTS]
    assert len(rows)==19640
    M.dump(folder/"recipe.json",{"arm":arm_name,"history":arm["history"],
        "loss_horizon":arm["loss_horizon"],"seed":123,"job_id":os.environ.get("PBS_JOBID"),
        "protocol_sha256":M.sha(CODE/"protocol.json"),
        "code_manifest_sha256":M.sha(CODE/"manifest.json"),
        "cache_manifest_sha256":M.sha(OUT/"cache/cache_manifest.json"),
        "cache_files_sha256":cache_receipt["files_sha256"],
        "frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],"training_starts":[1,491],
        "train_passes":60,"batch_graphs":32,"validation_frames":VAL_FRAMES,
        "response_training_or_selection":False,"final_test_used":False})
    history_rows,best,steps = [],float("inf"),0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0,len(rows),32):
            part = rows[start:start+32]
            loss = training_loss(model,arm,stats,train,part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(part)
        score,sources = validate(model,arm["history"],stats,val,ae,norm)
        assert np.isfinite(score) and all(np.isfinite(x) for x in sources.values())
        history_rows.append({"epoch":epoch,"optimizer_steps":steps,
            "train_standardized_free_run_mse":total/len(rows),
            "val_autonomous_physical_position_mse":score,
            **{f"val_{name}":v for name,v in sources.items()}})
        pd.DataFrame(history_rows).to_csv(folder/"history.csv",index=False)
        print(arm_name,epoch,score,flush=True)
        if not np.isfinite(best) or score < best*(1-1e-6):
            best,best_epoch = score,epoch
            torch.save({"model_state_dict":copy.deepcopy(model.state_dict()),
                "stats":stats,"selected_epoch":best_epoch,"validation_mse":best},
                folder/"model.pt")
    chosen = torch.load(folder/"model.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(chosen["model_state_dict"])
    M.dump(folder/"fit_completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "selected_epoch":best_epoch,"selected_validation_mse":best,
        "relative_selection_tolerance":1e-6,"optimizer_steps":steps,"passes":60,
        "unique_starts_per_pass":len(rows),"checkpoint_sha256":M.sha(folder/"model.pt"),
        "frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],
        "trained_parameter_count":sum(p.numel() for p in model.parameters()),
        "fit_wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train,val
    evaluate(folder,model,arm["history"],stats,ae,norm)
    M.dump(folder/"completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "checkpoint_sha256":M.sha(folder/"model.pt"),"development_ids":list(range(80,120)),
        "sources":PROTOCOL["sources"],"primary_horizons":[50,100,150,200],
        "final_test_used":False,"total_wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",choices=tuple(PROTOCOL["arms"]),required=True)
    main(parser.parse_args().arm)
