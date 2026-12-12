"""Bounded architecture, cache orientation, warm parity, and gradient checks."""
from __future__ import annotations

import json
import importlib.util
import os
import sys
from pathlib import Path

import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
MULTI = ROOT / "notebooks/results/mixed200_multistep_training_v1/code_v1"
OUT = ROOT / "notebooks/results/mixed200_graph_context_v1"
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)
sys.path[:0] = [str(CODE),str(MULTI),str(OLD),
                str(ROOT/"notebooks/results/mixed200_reduced_matched_rollout/code_v1"),
                str(ROOT/"notebooks/results/mixed200_ae_denoise/code_v1"),
                str(ROOT/"notebooks/results/mixed200_ae_denoise/code_v1/src"),
                str(ROOT/"src"),str(ROOT.parent/"MetaForge/src")]
import run as baseline
spec=importlib.util.spec_from_file_location("frozen_multistep_fit",MULTI/"fit.py")
if spec is None or spec.loader is None:
    raise RuntimeError("Frozen multistep fit loader missing")
oldfit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(oldfit)
from model import GraphContextPropagator
from prepare_graphs import graph_features
from lss.dynamics.experiment import seed_everything

P=json.loads((CODE/"protocol.json").read_text())


def main():
    torch.set_num_threads(6)
    if baseline.M.sha(OLD/"manifest.json") != P["old_code_manifest_sha256"] or \
            baseline.M.sha(MULTI/"manifest.json") != P["matched_multistep_code_manifest_sha256"] or \
            baseline.M.sha(baseline.OUT/"cache/receipt.json") != P["prepared_cache_receipt_sha256"] or \
            baseline.M.sha(ROOT/baseline.P["frozen_ae"]) != P["frozen_ae_sha256"]:
        raise ValueError("Frozen reference hash changed")
    _,val,stats,_=baseline.load_prepared()
    ae,norm=baseline.D.load_ae(ROOT/baseline.P["frozen_ae"],2)
    ae.eval().requires_grad_(False)
    sample=val[0]
    graph=graph_features(ae,norm,sample["record"]["reference"],sample["record"]["h0"],
                         sample["source"],sample["trajectory_id"])
    results={}
    for seed in P["seeds"]:
        meta=P["warm_checkpoints"][str(seed)]
        warm_path=ROOT/meta["path"]
        if baseline.M.sha(warm_path) != meta["sha256"]:
            raise ValueError("Warm checkpoint hash changed")
        warm=torch.load(warm_path,map_location="cpu",weights_only=False)
        states={}
        for arm in P["arms"]:
            seed_everything(seed)
            model=GraphContextPropagator(arm)
            missing,unexpected=model.load_state_dict(warm["model_state_dict"],strict=False)
            if unexpected or set(missing) != {k for k in model.state_dict() if k.startswith("graph_context.")}:
                raise ValueError("Old core strict-load failed")
            states[arm]={k:v.detach().clone() for k,v in model.state_dict().items()}
            token=sample["record"]["h0"][None]
            mask=torch.zeros(token.shape[:2],dtype=torch.bool)
            if not torch.equal(model.encode_tokens_with_graph(token,mask,[graph]),model.encode_tokens(token,mask)):
                raise ValueError("Zero augmentation changed warm attention tokens")
            old=baseline.RollingHistoryGraphPropagator(attention=True)
            old.load_state_dict(warm["model_state_dict"],strict=True)
            z=sample["z"][:3][None]
            context=sample["context"][None]
            std=(context-stats["context_mean"])/stats["context_std"]
            oldnext=baseline.step(old,z,std,stats,old.encode_tokens(token,mask),mask)
            newnext=baseline.step(model,z,std,stats,model.encode_tokens_with_graph(token,mask,[graph]),mask)
            if not torch.equal(oldnext,newnext):
                raise ValueError("Warm zero-augmentation prediction changed")
            # Static graph context is computed once; no physical scoring or fit.
            if seed == 123:
                model.graph_context.readout.weight.data.zero_()
                model.graph_context.readout.weight.data[:32].copy_(torch.eye(32))
                graph_changed={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in graph.items()}
                receiver=int(graph["receiver"][0]); neighbor=int(graph["neighbor"][0])
                graph_changed["ref_pos"][neighbor,0]+=0.3
                before=model.graph_context(graph["ref_pos"],graph["h0"],graph["receiver"],
                    graph["neighbor"],graph["edge_attr"])[receiver]
                after=model.graph_context(graph_changed["ref_pos"],graph_changed["h0"],
                    graph_changed["receiver"],graph_changed["neighbor"],graph_changed["edge_attr"])[receiver]
                results[f"{arm}_neighbor_perturb_receiver_max_abs"] = float((after-before).detach().abs().max())
                second={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in graph.items()}
                second["trajectory_id"] = -1
                token_pair=torch.stack((token[0],token[0]))
                mask_pair=torch.stack((mask[0],mask[0]))
                batched=model.encode_tokens_with_graph(token_pair,mask_pair,[graph,second])
                separate=torch.cat((model.encode_tokens_with_graph(token,mask,[graph]),
                                    model.encode_tokens_with_graph(token,mask,[second])),dim=0)
                if not torch.allclose(batched,separate,atol=1e-6,rtol=1e-6):
                    raise ValueError("Disconnected batch differs from separate graph passes")
        if any(not torch.equal(states["neighbor_mp"][k],states["local_control"][k]) for k in states["neighbor_mp"]):
            raise ValueError("Matched arms did not start from identical parameters")
        results[f"initial_state_sha256_seed{seed}"]=baseline.state_hash(states["neighbor_mp"])
    if results["local_control_neighbor_perturb_receiver_max_abs"] != 0 or \
            results["neighbor_mp_neighbor_perturb_receiver_max_abs"] <= 0:
        raise ValueError("Local neighbor invariance or MP sensitivity failed")
    # One pre-existing cached validation window; no training optimizer step.
    seed_everything(123)
    model=GraphContextPropagator("neighbor_mp")
    model.load_state_dict(torch.load(ROOT/P["warm_checkpoints"]["123"]["path"],
                                     map_location="cpu",weights_only=False)["model_state_dict"],strict=False)
    data=(*oldfit.make_batch([sample],[(0,2)],16,train=False),[graph])
    window,truth,context,tokens,mask,graphs=data
    std=(context-stats["context_mean"])/stats["context_std"]
    encoded=model.encode_tokens_with_graph(tokens,mask,graphs)
    predicted=[]
    for _ in range(16):
        following=baseline.step(model,window,std,stats,encoded,mask)
        predicted.append(following)
        window=torch.cat((window[:,1:],following[:,None]),dim=1)
    loss=((torch.stack(predicted,dim=1)-truth)/stats["dz_std"]).square().mean()
    loss.backward()
    grad=model.graph_context.readout.weight.grad
    if not bool(torch.isfinite(loss)) or grad is None or not bool(torch.isfinite(grad).all()) or \
            float(grad.abs().sum()) == 0 or any(p.grad is not None for p in ae.parameters()):
        raise ValueError("First-window loss/gradient check failed")
    results["first_window_loss"]=float(loss.detach())
    results["readout_grad_l1"]=float(grad.abs().sum())
    results.update({"status":"passed_no_training_or_physical_evaluation",
        "test_response_used":False,"training_or_optimizer_step":False,
        "protocol_sha256":baseline.M.sha(CODE/"protocol.json"),
        "checks_sha256":baseline.M.sha(CODE/"checks.py"),
        "model_sha256":baseline.M.sha(CODE/"model.py"),
        "prepare_sha256":baseline.M.sha(CODE/"prepare_graphs.py"),
        "fit_sha256":baseline.M.sha(CODE/"fit.py"),
        "graph_block_sha256":baseline.M.sha(ROOT/"src/lss/dynamics/reference_graph_context.py")})
    OUT.mkdir(parents=True,exist_ok=True)
    baseline.M.dump(OUT/"checks_receipt.json",results)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
