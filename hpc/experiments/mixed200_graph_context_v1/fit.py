"""Matched warm-started graph-context curriculum; validation-only selection."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
MULTI = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_graph_context_v1"
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(MULTI))
import run as baseline
import fit as oldfit
from model import GraphContextPropagator
from lss.dynamics.experiment import seed_everything

P = json.loads((CODE / "protocol.json").read_text())
SOURCES = tuple(P["sources"])
VAL_STARTS = tuple(P["validation_diagnostic_starts"])
HVAL = P["validation_diagnostic_horizon"]


def load_graphs(train, val):
    folder = OUT / "graph_cache"
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["status"] != "completed" or \
            receipt["protocol_sha256"] != baseline.M.sha(CODE / "protocol.json") or \
            receipt["training_sha256"] != baseline.M.sha(folder / "training.pt") or \
            receipt["validation_sha256"] != baseline.M.sha(folder / "validation.pt"):
        raise ValueError("Static graph cache receipt/hash mismatch")
    graphs = [torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)
              for name in ("training", "validation")]
    for items, records in zip(graphs, (train, val)):
        if [(x["source"], x["trajectory_id"]) for x in items] != \
                [(x["source"], x["trajectory_id"]) for x in records]:
            raise ValueError("Static graph cache ordering mismatch")
    return graphs, baseline.M.sha(folder / "receipt.json")


def make_batch(records, graphs, examples, steps, *, train):
    original = oldfit.make_batch(records, examples, steps, train=train)
    return (*original, [graphs[i] for i, _ in examples])


def context_features(model, context, tokens, mask, graphs, stats):
    standardized = (context - stats["context_mean"]) / stats["context_std"]
    return standardized, model.encode_tokens_with_graph(tokens, mask, graphs)


def unroll(model, data, stats, steps, *, truncated):
    window, _, context, tokens, mask, graphs = data
    standardized_context, encoded = context_features(model, context, tokens, mask, graphs, stats)
    predicted = []
    for offset in range(steps):
        if truncated and offset > 0 and offset % 16 == 0:
            window = window.detach()
        following = baseline.step(model, window, standardized_context, stats, encoded, mask)
        predicted.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    return torch.stack(predicted, dim=1)


def losses(model, data, stats, steps, *, truncated):
    error = (unroll(model, data, stats, steps, truncated=truncated) - data[1]) / stats["dz_std"]
    return error[:, 0].square().mean(), error.square().mean()


@torch.no_grad()
def validate_state(model, val, graphs, stats):
    model.eval()
    by_source = {}
    for source in SOURCES:
        examples = [(i,t) for i,item in enumerate(val) if item["source"] == source for t in VAL_STARTS]
        sums = np.zeros(2, dtype=float)
        for start in range(0, len(examples), 16):
            piece = examples[start:start+16]
            values = losses(model, make_batch(val, graphs, piece, HVAL, train=False),
                            stats, HVAL, truncated=False)
            sums += np.array([float(x) for x in values]) * len(piece)
        by_source[source] = dict(zip(("one_step_raw", "raw192"), (sums/len(examples)).tolist()))
    return {"by_source": by_source,
            **{name: float(np.mean([by_source[s][name] for s in SOURCES]))
               for name in ("one_step_raw", "raw192")}}


@torch.no_grad()
def rollout_paths(model, val, graphs, stats, ae, norm):
    model.eval()
    window = torch.stack([r["z"][:3] for r in val])
    context = torch.stack([r["context"] for r in val])
    tokens, mask = baseline.tokens_for(val, list(range(len(val))), train=False)
    standardized_context, encoded = context_features(model, context, tokens, mask, graphs, stats)
    predicted = []
    for _ in range(3, 201):
        following = baseline.step(model, window, standardized_context, stats, encoded, mask)
        predicted.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    future = torch.stack(predicted, dim=1)
    paths = []
    for i, item in enumerate(val):
        record = item["record"]
        decoded = baseline.L.decode_many(ae, norm, record, future[i])
        positions = torch.cat((record["positions"][:3], decoded), dim=0)
        truth = baseline.M.physical_truth(record)
        physical = baseline.M.physical_xy(record, positions)
        physical[:3] = truth[:3]
        paths.append((record, truth, physical))
    return paths


def response_check(epoch, steps, model, val, graphs, stats, ae, norm, folder):
    paths = rollout_paths(model, val, graphs, stats, ae, norm)
    rows, summaries = baseline.score_physical_paths(paths, baseline.HORIZONS)
    target = folder / "validation" / f"epoch_{epoch:03d}"
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / "per_network.csv", index=False)
    summaries.to_csv(target / "source_horizon_summary.csv", index=False)
    torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "stats": stats,
                "epoch": epoch, "optimizer_steps": steps,
                "checkpoint_role": "validation_response_check"}, target / "checkpoint.pt")
    h200 = summaries[summaries.horizon.eq(200)].set_index("source")
    if set(h200.index) != set(SOURCES):
        raise ValueError("Validation source set changed")
    eligible = all(int(h200.loc[s,"total"]) == 40 and
                   int(h200.loc[s,"true_valid"]) == 40 and
                   int(h200.loc[s,"valid"]) == 40 and
                   np.isfinite(h200.loc[s,"p_ratio_r2"]) for s in SOURCES)
    return {"epoch": epoch, "eligible": eligible,
            "score": float(h200.p_ratio_r2.mean()) if eligible else None,
            "h200_valid": {s:int(h200.loc[s,"valid"]) for s in SOURCES},
            "h200_total": {s:int(h200.loc[s,"total"]) for s in SOURCES},
            "per_network_sha256": baseline.M.sha(target / "per_network.csv"),
            "summary_sha256": baseline.M.sha(target / "source_horizon_summary.csv"),
            "checkpoint_sha256": baseline.M.sha(target / "checkpoint.pt")}


def main(arm, seed):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if arm not in P["arms"] or seed not in P["seeds"]:
        raise ValueError("Arm/seed outside protocol")
    train, val, stats, cache = baseline.load_prepared()
    (train_graphs, val_graphs), graph_receipt_sha = load_graphs(train, val)
    if baseline.M.sha(baseline.OUT / "cache/receipt.json") != P["prepared_cache_receipt_sha256"] or \
            baseline.M.sha(OLD / "manifest.json") != P["old_code_manifest_sha256"] or \
            baseline.M.sha(ROOT / baseline.P["frozen_ae"]) != P["frozen_ae_sha256"]:
        raise ValueError("Frozen reference hash mismatch")
    warm_meta = P["warm_checkpoints"][str(seed)]
    warm_path = ROOT / warm_meta["path"]
    old_frozen = json.loads((warm_path.parent / "selected_frozen.json").read_text())
    if baseline.M.sha(warm_path) != warm_meta["sha256"] or \
            old_frozen["selected_checkpoint_sha256"] != warm_meta["sha256"] or \
            old_frozen["selected_epoch"] != warm_meta["selected_epoch"]:
        raise ValueError("Seed-matched warm checkpoint changed")
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    for key in ("z_mean","z_std","dz_mean","dz_std","context_mean","context_std"):
        if not torch.equal(stats[key], warm["stats"][key]):
            raise ValueError(f"Warm statistic mismatch: {key}")
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    seed_everything(seed)
    model = GraphContextPropagator(arm)
    missing, unexpected = model.load_state_dict(warm["model_state_dict"], strict=False)
    if unexpected or set(missing) != {k for k in model.state_dict() if k.startswith("graph_context.")}:
        raise ValueError("Old propagator did not strict-load into unchanged core")
    if any(not torch.equal(model.state_dict()[k], v) for k,v in warm["model_state_dict"].items()):
        raise ValueError("Warm core parameter mismatch")
    if torch.count_nonzero(model.graph_context.readout.weight) or \
            torch.count_nonzero(model.graph_context.readout.bias):
        raise ValueError("Augmentation readout not initialized to zero")
    initial_sha = baseline.state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=6,
        threshold=1e-4, threshold_mode="abs", min_lr=1e-6)
    folder = OUT / f"{arm}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    examples_by_horizon = {h: oldfit.training_examples(train,h) for h in (16,64,192)}
    if {h:len(x) for h,x in examples_by_horizon.items()} != {16:57840,64:52080,192:36720}:
        raise ValueError("Training window counts changed")
    baseline.M.dump(folder / "recipe.json", {
        "arm":arm,"seed":seed,"job_id":os.environ["PBS_JOBID"],
        "protocol_sha256":baseline.M.sha(CODE / "protocol.json"),
        "code_manifest_sha256":baseline.M.sha(CODE / "manifest.json"),
        "graph_cache_receipt_sha256":graph_receipt_sha,
        "old_cache_files_sha256":cache["files_sha256"],
        "warm_checkpoint_sha256":warm_meta["sha256"],
        "frozen_ae_sha256":P["frozen_ae_sha256"],
        "initial_state_sha256":initial_sha,
        "parameter_count":sum(p.numel() for p in model.parameters()),
        "external_latent_dim":2,"internal_gru_state_dim":64,
        "train_ids":[0,59],"validation_ids":[60,99],"observed_frames":[0,1,2],
        "training_examples_by_horizon":{str(h):len(x) for h,x in examples_by_horizon.items()},
        "response_in_validation_selection_only":True,"final_test_used":False})
    history, checks, epoch_digests = [], [], []
    best_score = best_epoch = last_improvement = first_eligible = None
    steps = 0

    def check(epoch):
        nonlocal best_score,best_epoch,last_improvement,first_eligible
        state = validate_state(model,val,val_graphs,stats)
        response = response_check(epoch,steps,model,val,val_graphs,stats,ae,norm,folder)
        response["state_losses"] = state
        summary = pd.read_csv(folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv")
        h200 = summary[summary.horizon.eq(200)].set_index("source")
        response["h200"] = {s:{"r2":float(h200.loc[s,"p_ratio_r2"]),
                              "valid":int(h200.loc[s,"valid"]),
                              "total":int(h200.loc[s,"total"])} for s in SOURCES}
        response["lr_before_scheduler"] = optimizer.param_groups[0]["lr"]
        if epoch == 0:
            oldfit.assert_epoch0_parity(folder,seed,response)
        if response["eligible"]:
            if first_eligible is None:
                first_eligible = epoch
            if best_score is None or response["score"] > best_score + 1e-4:
                best_score,best_epoch,last_improvement = response["score"],epoch,epoch
                baseline.save_checkpoint(folder/"best_response.pt",model,stats,epoch,steps,
                    "validation_h200_equal_source_p_ratio_r2_full40_each",best_score)
            scheduler.step(response["score"])
        elif first_eligible is not None:
            scheduler.step(-1e12)
        response["lr_after_scheduler"] = optimizer.param_groups[0]["lr"]
        checks.append(response)
        baseline.M.dump(folder/"validation_history.json",checks)
        return state

    state = check(0)
    if first_eligible is None:
        raise RuntimeError("First validation response check was ineligible")
    history.append({"epoch":0,"horizon":0,"optimizer_steps":0,"train_objective":None,
        "val_one_step_raw":state["one_step_raw"],"val_raw192":state["raw192"],
        "lr":optimizer.param_groups[0]["lr"],"epoch_training_order_sha256":None})
    stopped = False
    for epoch in range(1,P["maximum_epochs"]+1):
        stage_h = oldfit.horizon("curriculum_truncated",epoch)
        examples = examples_by_horizon[stage_h]
        random.shuffle(examples)
        digest = hashlib.sha256()
        for i,t in examples:
            digest.update(i.to_bytes(2,"little")); digest.update(t.to_bytes(2,"little"))
        model.train()
        total = 0.0
        for start in range(0,len(examples),P["training_batch_graphs"]):
            piece = examples[start:start+P["training_batch_graphs"]]
            tick = time.monotonic() if steps == 0 else None
            _, objective = losses(model,make_batch(train,train_graphs,piece,stage_h,train=True),
                                  stats,stage_h,truncated=True)
            if not bool(torch.isfinite(objective)):
                raise FloatingPointError("Nonfinite training objective")
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            if steps == 0:
                readout_grad = model.graph_context.readout.weight.grad
                if readout_grad is None or not bool(torch.isfinite(readout_grad).all()) or \
                        float(readout_grad.abs().sum()) == 0:
                    raise ValueError("Static graph readout did not receive finite nonzero gradient")
                if not all(p.grad is None for p in ae.parameters()):
                    raise ValueError("Frozen AE unexpectedly received gradients")
            optimizer.step()
            steps += 1
            total += float(objective.detach())*len(piece)
            if steps == 1:
                baseline.M.dump(folder/"first_batch_resource.json",{
                    "loss":float(objective.detach()),"grad_norm_before_clip":float(grad_norm),
                    "readout_weight_grad_l1":float(readout_grad.abs().sum()),
                    "ae_gradients_none":True,
                    "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "wall_seconds":time.monotonic()-tick,"batch_graphs":len(piece),
                    "free_rollout_steps":stage_h})
        state = check(epoch) if epoch%2 == 0 else None
        history.append({"epoch":epoch,"horizon":stage_h,"optimizer_steps":steps,
            "train_objective":total/len(examples),
            "val_one_step_raw":state["one_step_raw"] if state else None,
            "val_raw192":state["raw192"] if state else None,
            "lr":optimizer.param_groups[0]["lr"],"epoch_training_order_sha256":digest.hexdigest()})
        epoch_digests.append(digest.hexdigest())
        pd.DataFrame(history).to_csv(folder/"training_history.csv",index=False)
        recovery={"completed_epoch":epoch,"model_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),
            "stats":stats,"python_random_state":random.getstate(),
            "numpy_random_state":np.random.get_state(),"torch_random_state":torch.get_rng_state(),
            "examples_by_horizon":examples_by_horizon,"epoch_order_digests":epoch_digests,
            "best_score":best_score,"best_epoch":best_epoch,
            "last_improvement":last_improvement,"first_eligible":first_eligible,
            "optimizer_steps":steps,
            "training_history_sha256":baseline.M.sha(folder/"training_history.csv"),
            "validation_history_sha256":baseline.M.sha(folder/"validation_history.json"),
            "best_response_sha256":baseline.M.sha(folder/"best_response.pt")}
        temporary=folder/"recovery_epoch.pt.tmp"
        torch.save(recovery,temporary)
        os.replace(temporary,folder/"recovery_epoch.pt")
        print(arm,seed,epoch,stage_h,steps,best_score,flush=True)
        if epoch%2 == 0 and epoch-max(last_improvement,8)>=30:
            stopped=True
            break
    torch.save({"model_state_dict":model.state_dict(),"stats":stats,"epoch":epoch,
        "optimizer_steps":steps,"optimizer_state_dict":optimizer.state_dict(),
        "scheduler_state_dict":scheduler.state_dict()},folder/"last.pt")
    completed={"status":"completed" if best_score is not None else "selection_failure",
        "job_id":os.environ["PBS_JOBID"],"arm":arm,"seed":seed,
        "first_eligible_epoch":first_eligible,"selected_epoch":best_epoch,
        "selected_validation_score":best_score,"last_epoch":epoch,
        "optimizer_steps":steps,"early_stopped":stopped,
        "budget_limited":epoch==P["maximum_epochs"] and not stopped,
        "initial_state_sha256":initial_sha,
        "training_order_sha256":hashlib.sha256("".join(epoch_digests).encode()).hexdigest(),
        "recovery_epoch_sha256":baseline.M.sha(folder/"recovery_epoch.pt"),
        "validation_history_sha256":baseline.M.sha(folder/"validation_history.json"),
        "best_response_sha256":baseline.M.sha(folder/"best_response.pt"),
        "last_sha256":baseline.M.sha(folder/"last.pt"),
        "wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    baseline.M.dump(folder/"fit_completed.json",completed)
    chosen=torch.load(folder/"best_response.pt",map_location="cpu",weights_only=False)
    if chosen["epoch"] != best_epoch or chosen["value"] != best_score:
        raise ValueError("Selected checkpoint metadata mismatch")
    model.load_state_dict(chosen["model_state_dict"],strict=True)
    model.eval().requires_grad_(False)
    if baseline.M.sha(folder/"best_response.pt") != completed["best_response_sha256"]:
        raise ValueError("Selected checkpoint changed")
    baseline.M.dump(folder/"selected_frozen.json",{
        "status":"frozen_before_any_new_test","arm":arm,"seed":seed,
        "job_id":os.environ["PBS_JOBID"],"selected_epoch":best_epoch,
        "selection_validation_h200_mean_r2":best_score,
        "selected_checkpoint_sha256":completed["best_response_sha256"],
        "validation_history_sha256":completed["validation_history_sha256"],
        "fit_completed_sha256":baseline.M.sha(folder/"fit_completed.json"),
        "test_response_used":False})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=P["arms"])
    parser.add_argument("seed",type=int,choices=P["seeds"])
    args=parser.parse_args()
    main(args.arm,args.seed)
