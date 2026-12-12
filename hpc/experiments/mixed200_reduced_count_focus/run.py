"""Count/specialization AEs followed by matched two-frame latent rollout."""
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
from graph_utils import directional_side_indices_from_box

import common as M  # frozen matched-rollout snapshot on PYTHONPATH
import latent as L  # frozen matched-rollout latent helpers on PYTHONPATH
from lss.dynamics.canonical import (CanonicalDynamicsConfig, make_canonical_autoencoder,
                                    make_canonical_propagator)
from lss.dynamics.experiment import resolve_train_val_test, seed_everything
from lss.dynamics.response_metrics import scalar_prediction_metrics
from thermal_metric import frame_time_ols_p_ratio

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT/"notebooks/results/mixed200_reduced_count_focus"
PROTOCOL = json.loads((CODE/"protocol.json").read_text())
HORIZONS = (100, 150, 200)


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = imported("count_focus_frozen_base", ROOT/PROTOCOL["base_frozen_code"]/"run.py")


def source_spec(manifest: dict, source_names: list[str], ids: list[int], val_ids: list[int]):
    mixture = []
    for name in source_names:
        path = manifest["datasets"][name]["cache_path"]
        mixture.append({"name": name, "label": name, "path": path,
            "train_count": len(ids), "val_count": len(val_ids),
            "split_indices": {"train": ids, "val": val_ids, "test": []}})
    return {"name": "mixed200_reduced_count_focus", "label": "mixed200_reduced_count_focus",
        "path": mixture[0]["path"], "dataset_name": "mixed200_reduced_count_focus",
        "source_name": "mixed200_reduced_count_focus",
        "coordinate_normalization": "position_normalization", "dataset_mixture": mixture}


def load_partitions(manifest, arm):
    names, ids = arm["sources"], arm["train_ids"]
    spec = source_spec(manifest, names, ids, list(range(60,80)))
    params = {"pos_dim": 2, "coordinate_normalization": "position_normalization",
              "edge_mode": "compact_stored"}
    train, val, _, _ = resolve_train_val_test(spec, params, split_seed=123)
    for name in names:
        assert [int(sim[0].source_sim_id) for sim in train if sim[0].source_name == name] == ids
        assert [int(sim[0].source_sim_id) for sim in val if sim[0].source_name == name] == list(range(60,80))
    assert all(len(sim) == 500 and int(sim[-1].time) == 99800 for sim in train+val)
    return train, val


@torch.no_grad()
def ae_validation(model, norm, val_sims, val_targets, source_names):
    model.eval()
    result = {}
    for name in source_names:
        rows = [(i,t) for i,sim in enumerate(val_sims) if sim[0].source_name == name
                for t in range(500)]
        total = 0.0
        for start in range(0,len(rows),32):
            part = rows[start:start+32]
            pred,batch,_ = BASE.forward_batch(model,norm,val_sims,part)
            total += float(BASE.batch_loss(pred,batch,norm,val_targets,part))*len(part)
        result[name] = total/len(rows)
    return float(np.mean(list(result.values()))), result


def fit_ae(folder, manifest, arm, train_sims, val_sims):
    norm = BASE.raw_normalizers(train_sims,499)
    train_targets = BASE.target_cache(train_sims,"raw",499)
    val_targets = BASE.target_cache(val_sims,"raw",499)
    model = make_canonical_autoencoder(pos_dim=2,node_feature_dim=2,
        edge_feature_dim=4,reconstruction_dim=2,config=CanonicalDynamicsConfig(latent_dim=2))
    model.set_edge_normalization(norm["edge_mean"],norm["edge_std"],
                                 norm["ref_edge_mean"],norm["ref_edge_std"])
    model.edge_mode = "compact_stored"
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows = [(i,t) for i in range(len(train_sims)) for t in range(500)]
    history, best, steps = [],float("inf"),0
    started = time.monotonic()
    for epoch in range(61):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0,len(rows),32):
            part = rows[start:start+32]
            loss = BASE.objective(model,norm,train_sims,train_targets,part,target="raw")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(part)
        score,by_source = ae_validation(model,norm,val_sims,val_targets,arm["sources"])
        history.append({"epoch":epoch,"optimizer_steps":steps,"train_raw_loss":total/len(rows),
                        "val_raw":score,**{f"val_raw_{n}":v for n,v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder/"ae_history.csv",index=False)
        print("AE",folder.name,epoch,score,flush=True)
        if score < best-1e-8:
            best,best_epoch = score,epoch
            torch.save({"model_state_dict":copy.deepcopy(model.state_dict()),
                "normalizers":{k:v.cpu() for k,v in norm.items()},"latent_dim":2,
                "target":"raw","seed":123,"selected_epoch":best_epoch,
                "selected_validation_loss":best,"training_last_frame":499,
                "source":source_spec(manifest,arm["sources"],arm["train_ids"],list(range(60,80)))},
                folder/"ae.pt")
    checkpoint = torch.load(folder/"ae.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)
    M.dump(folder/"ae_fit_completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "selected_epoch":best_epoch,"selected_validation_loss":best,"optimizer_steps":steps,
        "unique_train_graphs":len(rows),"passes":61,"checkpoint_sha256":M.sha(folder/"ae.pt"),
        "train_wall_seconds":time.monotonic()-started,
        "parameter_count":sum(p.numel() for p in model.parameters()),
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return model,norm


def add_latents(ae,norm,sims,records,times):
    for sim,record in zip(sims,records):
        record["h0"] = L.static_reference(ae,norm,sim)
        record["context"] = record["h0"].mean(0)
        record["z"] = L.encode_times(ae,norm,sim,times)


@torch.no_grad()
def latent_validation(model,ae,norm,stats,records,source_names):
    model.eval()
    by_source = {name:[] for name in source_names}
    times = torch.tensor(M.VAL_TIMES)
    for record in records:
        z = record["z"]
        predicted_z = L.next_z(model,stats,z,record["context"].expand(len(z),-1))
        predicted = L.decode_many(ae,norm,record,predicted_z)
        truth = record["positions"][times+1]
        mse = ((predicted-truth)*record["half"]).square().mean((1,2))
        by_source[record["source"]].append(float(mse.mean()))
    means = {name:float(np.mean(values)) for name,values in by_source.items()}
    return float(np.mean(list(means.values()))),means


def fit_latent(folder,ae,norm,arm,train_sims,val_sims):
    train,val = M.prepare_records(train_sims),M.prepare_records(val_sims)
    add_latents(ae,norm,train_sims,train,list(range(500)))
    add_latents(ae,norm,val_sims,val,list(M.VAL_TIMES))
    stats = L.latent_stats(train)
    seed_everything(123)  # separate, explicit propagator initialization recipe
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows = [(i,t) for i in range(len(train)) for t in range(1,499)]
    history,best,steps = [],float("inf"),0
    started = time.monotonic()
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0,len(rows),32):
            part = rows[start:start+32]
            z = torch.stack([train[i]["z"][t] for i,t in part])
            dz = torch.stack([train[i]["z"][t+1]-train[i]["z"][t] for i,t in part])
            context = torch.stack([train[i]["context"] for i,t in part])
            target = (dz-stats["dz_mean"])/stats["dz_std"]
            pred = model((z-stats["z_mean"])/stats["z_std"],
                         (context-stats["context_mean"])/stats["context_std"])
            loss = (pred-target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(part)
        score,by_source = latent_validation(model,ae,norm,stats,val,arm["sources"])
        history.append({"epoch":epoch,"optimizer_steps":steps,"train_standardized_delta_mse":total/len(rows),
                        "val_physical_next_position_mse":score,
                        **{f"val_{name}":v for name,v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder/"latent_history.csv",index=False)
        print("LATENT",folder.name,epoch,score,flush=True)
        if score < best-1e-8:
            best,best_epoch = score,epoch
            torch.save({"model_state_dict":copy.deepcopy(model.state_dict()),
                "latent_stats":stats,"selected_epoch":best_epoch,"validation_mse":best},
                folder/"latent.pt")
    checkpoint = torch.load(folder/"latent.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    M.dump(folder/"latent_fit_completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "selected_epoch":best_epoch,"selected_validation_mse":best,"optimizer_steps":steps,
        "unique_train_transitions":len(rows),"passes":60,"checkpoint_sha256":M.sha(folder/"latent.pt"),
        "ae_checkpoint_sha256":M.sha(folder/"ae.pt"),"train_wall_seconds":time.monotonic()-started,
        "trained_parameter_count":sum(p.numel() for p in model.parameters()),
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return model,stats


def score_paths(folder:Path,mode:str,paths:list,source_names:list[str]):
    output = folder/mode/"development"
    output.mkdir(parents=True,exist_ok=False)
    positions_dir = output/"positions"
    positions_dir.mkdir()
    frame_rows,prefix_rows = [],[]
    for record,truth,prediction in paths:
        assert truth.shape == prediction.shape and truth.shape[0] == 201
        name,idx = record["source"],record["trajectory_id"]
        sides = directional_side_indices_from_box(record["physical_reference"],quantile=.10)
        np.savez_compressed(positions_dir/f"{name}_{idx:03d}.npz",true_xy=truth,pred_xy=prediction,
                            frames=np.arange(201))
        def strains(pos):
            width = pos[:,sides["right"],0].mean(1)-pos[:,sides["left"],0].mean(1)
            height = pos[:,sides["top"],1].mean(1)-pos[:,sides["bottom"],1].mean(1)
            return (width-width[0])/width[0],(height-height[0])/height[0]
        tx,ty = strains(truth)
        px,py = strains(prediction)
        for t in range(201):
            frame_rows.append({"source":name,"trajectory_id":idx,"mode":mode,"frame":t,
                "true_strain_x":tx[t],"true_strain_y":ty[t],"pred_strain_x":px[t],
                "pred_strain_y":py[t],"position_mse_physical":float(np.square(prediction[t]-truth[t]).mean())})
        for h in HORIZONS:
            true_fit = frame_time_ols_p_ratio(truth[:h+1],sides,frame_index=np.arange(h+1),
                min_frames=8,min_axial_total_strain=1e-3)
            pred_fit = frame_time_ols_p_ratio(prediction[:h+1],sides,frame_index=np.arange(h+1),
                min_frames=8,min_axial_total_strain=1e-3)
            prefix_rows.append({"source":name,"trajectory_id":idx,"mode":mode,"horizon":h,
                "true_p_ratio":true_fit["p_ratio"],"pred_p_ratio":pred_fit["p_ratio"],
                "true_valid":true_fit["valid"],"pred_valid":pred_fit["valid"],
                "true_axial_span":true_fit["slope_x"]*h,"pred_axial_span":pred_fit["slope_x"]*h,
                "true_transverse_span":true_fit["slope_y"]*h,
                "pred_transverse_span":pred_fit["slope_y"]*h})
    frames,prefixes = pd.DataFrame(frame_rows),pd.DataFrame(prefix_rows)
    assert len(prefixes) == 40*len(source_names)*len(HORIZONS)
    assert len(frames) == 40*len(source_names)*201
    summaries = []
    for (name,h),group in prefixes.groupby(["source","horizon"]):
        score = scalar_prediction_metrics(group.true_p_ratio,group.pred_p_ratio)
        at_h = frames[(frames.source == name)&(frames.frame == h)]
        row = {"source":name,"mode":mode,"horizon":h,"p_ratio_r2":score["p_ratio_r2"],
               "p_ratio_mae":score["mae"],"valid":score["valid"],"total":score["total"],
               "true_valid":score["true_valid"],"pred_nonfinite":score["pred_nonfinite"],
               "position_mse_physical":float(at_h.position_mse_physical.mean())}
        for component in ("axial","transverse"):
            truth_span = group[f"true_{component}_span"].to_numpy(dtype=float)
            pred_span = group[f"pred_{component}_span"].to_numpy(dtype=float)
            good = np.isfinite(truth_span)&np.isfinite(pred_span)
            row[f"{component}_span_mae"] = float(np.abs(truth_span[good]-pred_span[good]).mean()) if good.any() else float("nan")
            row[f"{component}_span_valid"] = int(good.sum())
        summaries.append(row)
    frames.to_csv(output/"per_network_frame.csv",index=False)
    prefixes.to_csv(output/"per_network_prefix.csv",index=False)
    pd.DataFrame(summaries).to_csv(output/"source_horizon_summary.csv",index=False)


@torch.no_grad()
def evaluate(folder,ae,norm,model,stats,manifest,arm):
    paths = {"ae_reconstruction":[],"latent":[]}
    split = {"sources":arm["sources"],"development_ids":list(range(80,120))}
    for sim in M.development_sims(manifest,split):
        record = M.prepare_record(sim)
        record["h0"] = L.static_reference(ae,norm,sim)
        record["context"] = record["h0"].mean(0)
        z1 = L.encode_times(ae,norm,sim,[1])[0]
        autonomous_z = [z1]
        for _ in range(2,201):
            autonomous_z.append(L.next_z(model,stats,autonomous_z[-1].unsqueeze(0),
                record["context"].unsqueeze(0)).squeeze(0))
        decoded = L.decode_many(ae,norm,record,torch.stack(autonomous_z[1:]))
        autonomous = torch.cat((record["positions"][:2],decoded),dim=0)
        z_all = L.encode_times(ae,norm,sim,list(range(201)))
        reconstruction = L.decode_many(ae,norm,record,z_all)
        truth = M.physical_truth(record)
        latent_xy = M.physical_xy(record,autonomous)
        latent_xy[:2] = truth[:2]
        paths["latent"].append((record,truth,latent_xy))
        paths["ae_reconstruction"].append((record,truth,M.physical_xy(record,reconstruction)))
    for rows in paths.values():
        M.assert_baseline_truth_parity(rows)
    for mode,rows in paths.items():
        score_paths(folder,mode,rows,arm["sources"])


def main(arm_name:str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    seed_everything(123)
    arm = PROTOCOL["arms"][arm_name]
    manifest_path,split_path = ROOT/PROTOCOL["data_manifest"],ROOT/PROTOCOL["split"]
    manifest,split = json.loads(manifest_path.read_text()),json.loads(split_path.read_text())
    assert manifest["status"] == "complete"
    assert arm["train_ids"] == (split["train_ids_by_count"]["20"][:5] if arm_name=="joint5" else
        split["train_ids_by_count"]["10"] if arm_name=="joint10" else
        split["train_ids_by_count"]["20"])
    for name in arm["sources"]:
        entry = manifest["datasets"][name]
        assert M.sha(Path(entry["cache_path"])) == entry["cache_sha256"]
        if "train_temperature_K_per_source" in arm:
            assert [entry["records"][i]["temperature_K"] for i in arm["train_ids"]] == arm["train_temperature_K_per_source"]
    assert M.sha(ROOT/PROTOCOL["base_frozen_code"]/"run.py") == PROTOCOL["base_run_sha256"]
    assert M.sha(ROOT/PROTOCOL["matched_frozen_code"]/"manifest.json") == PROTOCOL["matched_code_manifest_sha256"]
    folder = OUT/arm_name
    folder.mkdir(exist_ok=False)
    M.dump(folder/"recipe.json",{"protocol_sha256":M.sha(CODE/"protocol.json"),
        "code_manifest_sha256":M.sha(CODE/"manifest.json"),"job_id":os.environ.get("PBS_JOBID"),
        "arm":arm_name,"seed":123,"train_ids":arm["train_ids"],"sources":arm["sources"],
        "validation_ids":list(range(60,80)),"development_ids":list(range(80,120)),
        "data_manifest_sha256":M.sha(manifest_path),"split_sha256":M.sha(split_path),
        "response_training_or_selection":False,"final_test_used":False})
    train_sims,val_sims = load_partitions(manifest,arm)
    ae,norm = fit_ae(folder,manifest,arm,train_sims,val_sims)
    model,stats = fit_latent(folder,ae,norm,arm,train_sims,val_sims)
    del train_sims,val_sims
    evaluate(folder,ae,norm,model,stats,manifest,arm)
    M.dump(folder/"completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "ae_checkpoint_sha256":M.sha(folder/"ae.pt"),"latent_checkpoint_sha256":M.sha(folder/"latent.pt"),
        "development_sources":arm["sources"],"development_ids":list(range(80,120)),
        "horizons":HORIZONS,"final_test_used":False,"total_wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",choices=tuple(PROTOCOL["arms"]),required=True)
    args = parser.parse_args()
    main(args.arm)
