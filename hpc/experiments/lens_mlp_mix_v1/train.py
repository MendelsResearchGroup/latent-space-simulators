"""Serial, paired mixed-temperature tests of the paper's low-T delta MLP."""
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hpc.experiments.lens_mixed_start_v1 import run as A
from lss.dynamics.propagator import DeltaLatentDynamicsMLP

V = A.V
J = V.J
OUT = A.OUT.parent / "lens_mlp_mix_v1"
SEEDS = (123, 456, 786, 1024, 2048)
SOURCES = ("node_mixed", "stiffness_mixed")
CODE = Path(__file__).parent
PROTOCOL = dict(seeds=SEEDS, sources=SOURCES, train=[0,59], validation=[60,99],
    analysis=[100,199], frames=[0,199], steps_per_frame=200,
    model="Frozen corresponding mixed AE, DeltaLatentDynamicsMLP 2,64,64,2, mean context16, frame 0 alone",
    training="All 500 frames, H1 or H8 normalized latent state MSE, no history, no temperature. Adam 1e-4 wd 1e-5 clip1, batch 32 H1 / 64 H8 balanced. Matched initial weights and shuffles, add both repeats of each transition to each batch in thermal3. Original train-only population stats shared across paired fits.",
    thermal_bases=[904298,104730,224738], thermal_seed="base plus ID, same T and same initial network",
    selection="Response-informed. Validation every two epochs including 0, 40/40 finite per source, maximize equal mean autonomous physical boundary p R2 q=.1 OLS 0-199, min 8 frames and abs fitted axial strain >=.001. Strict >1e-4 gain, earliest tie, 20 epochs patience, cap 200. Original single-trajectory validation only. No analysis scores used.",
    evaluation="Frozen checkpoints only on existing paper analysis split. AE readout reused from lens_mixed_start_v1. No new final test.")


def model_for(seed):
    torch.manual_seed(seed)
    return DeltaLatentDynamicsMLP(2,64,context_dim=16,graph_context_dim=16,
             context_include_temperature=False,context_pool_mode="mean").cuda()


def load_original(seed):
    base = V.OUT / f"spatial_jepa_s{seed}"
    meta = json.loads((base / "ae_completed.json").read_text())
    def load(name):
        file = base / f"{name}.pt"
        assert J.sha(file) == meta[name + "_sha256"]
        return torch.load(file, map_location="cpu", weights_only=False)
    ae, norm = J.warm_model()
    V.S.widen_node_input(ae)
    ae.load_state_dict(load("selected_ae")["ae_state_dict"])
    ae.cuda().eval().requires_grad_(False)
    train, val = load("train_cache"), load("validation_cache")
    for data, ids in ((train,range(60)),(val,range(60,100))):
        assert [(r["source"],r["trajectory_id"]) for r in data] == [(s,i) for s in SOURCES for i in ids]
    return ae, norm, train, val, meta


def stats_for(train):
    z = torch.stack([x["z"] for x in train])
    assert z.shape == (120,500,2)
    values = {"z":z.flatten(0,1),"dz":z.diff(dim=1).flatten(0,1),
              "context":torch.stack([x["context"] for x in train])}
    return {k+"_"+kind:v.cuda() for k,x in values.items() for kind,v in
            (("mean",x.mean(0)),("std",x.std(0,unbiased=False).clamp_min(1e-6)))}


def tensors(records, stats):
    z = torch.stack([r["z"] for r in records]).cuda()
    c = torch.stack([r["context"] for r in records]).cuda()
    return z, (c-stats["context_mean"])/stats["context_std"]


def step(model, z, c, stats):
    dz = model((z-stats["z_mean"])/stats["z_std"],c)
    return z + dz*stats["dz_std"] + stats["dz_mean"]


@torch.no_grad()
def score(R, model, data, ae, norm, stats):
    model.eval()
    state = torch.stack([r["z"][0] for r in data]).cuda()
    context = torch.stack([r["context"] for r in data]).cuda()
    context = (context-stats["context_mean"])/stats["context_std"]
    trajectory = []
    for t in range(1, 201):  # archived scorer requires 201 entries; t=200 ignored
        state = step(model,state,context,stats)
        trajectory.append(state)
    paths = []
    for item,z in zip(data,torch.stack(trajectory,1)):
        rec = item["record"]
        truth = R.M.physical_truth(rec)
        pred = np.concatenate((truth[:1],R.M.physical_xy(rec,A.decode(ae,norm,rec,z))))
        paths.append((rec,truth,pred))
    rows, summary = R.score_physical_paths(paths,(199,))
    finite = all(np.isfinite(y[:200]).all() and np.isfinite(t[:200]).all() for _,t,y in paths)
    return rows,summary,finite


@torch.no_grad()
def diagnostics(model, stats, vdata, h):
    z, c = vdata
    starts = z[:,:200-h]
    state = starts.flatten(0,1)
    context = c[:,None,:].expand(-1,starts.shape[1],-1).reshape(-1,16)
    losses = []
    for j in range(1,h+1):
        state = step(model,state,context,stats)
        target = z[:,j:j+starts.shape[1]]
        error = (state.reshape_as(target)-target)/stats["dz_std"]
        losses.append(error.square().reshape(2,-1).mean(1))
    mse = torch.stack(losses).cpu()
    return {s:dict(one=float(mse[0,i]),state=float(mse[:,i].mean())) for i,s in enumerate(SOURCES)}


class Epoch:
    """Replay the same CUDA kernels on different shuffled, source-balanced indices."""
    def __init__(self, model, train, stats, h, seed, repeats):
        self.model, self.stats, self.h, self.repeats = model,stats,h,repeats
        self.z,self.c = tensors(train,stats)
        assert self.z.shape == (120*repeats,500,2) and self.c.shape == (120*repeats,16)
        self.optim = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5,
                                      fused=True,capturable=True)
        self.rng = torch.Generator().manual_seed(seed)
        self.batch = 16 if h == 1 else 32
        self.n = 60*(500-h)
        self.idx = torch.zeros((2,self.batch),dtype=torch.long,device="cuda")
        self.totals = torch.zeros(3,device="cuda")
        self.replica = 120*torch.arange(repeats,device="cuda")[:,None]
        self.graph = torch.cuda.CUDAGraph()
        self.updates = 0

    def update(self):
        self.optim.zero_grad(set_to_none=True)
        valid = self.idx.flatten() >= 0
        ids = self.idx.flatten().clamp_min(0)
        row = (ids // (500-self.h) + self.replica).flatten()
        t = (ids % (500-self.h)).repeat(self.repeats)
        weight = valid.repeat(self.repeats).float()
        c = self.c[row]
        state = self.z[row,t]
        losses = []
        for j in range(1,self.h+1):
            state = step(self.model,state,c,self.stats)
            error = (state-self.z[row,t+j])/self.stats["dz_std"]
            losses.append((error.square().mean(1)*weight).sum())
        count = weight.sum()
        loss = torch.stack(losses).mean()
        (loss/count).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        self.optim.step()
        self.totals.add_(torch.stack([losses[0].detach(),loss.detach(),count]))

    def run(self):
        self.model.train()
        self.totals.zero_()
        pad = (-self.n)%self.batch
        order = torch.stack([torch.nn.functional.pad(
            torch.randperm(self.n,generator=self.rng)+i*self.n,(0,pad),value=-1)
            for i in range(2)]).view(2,-1,self.batch).transpose(0,1).contiguous().cuda()
        for batch in order.unbind(0):
            self.idx.copy_(batch)
            if self.updates < 3:
                self.update()
            else:
                if self.updates == 3:
                    with torch.cuda.graph(self.graph):
                        self.update()
                self.graph.replay()
            self.updates += 1
        one, state, count = self.totals.tolist()
        assert count == 2*self.n*self.repeats and math.isfinite(state)
        assert int(self.optim.state[next(self.model.parameters())]["step"].item()) == self.updates
        return dict(one=one/count,state=state/count,transitions=int(count),updates=self.updates)


def fit(R, ae, norm, train, val, stats, seed, h, repeats, folder):
    folder.mkdir()
    start = time.monotonic()
    model = model_for(seed)
    epoch_run = Epoch(model,train,stats,h,seed,repeats)
    vdata = tensors(val,stats)
    best, selected, history = -math.inf,-1,[]
    for epoch in range(201):
        training = epoch_run.run() if epoch else {}
        if epoch % 2:
            continue
        rows, summary, finite = score(R,model,val,ae,norm,stats)
        diag = diagnostics(model,stats,vdata,h)
        valid = bool(finite and (summary.valid == 40).all() and (summary.total == 40).all()
                     and np.isfinite(summary.p_ratio_r2).all() and len(summary)==2)
        metric = float(summary.p_ratio_r2.mean()) if valid else None
        if valid and metric > best+1e-4:
            best, selected = metric, epoch
            J.save(folder/"selected.pt",dict(model=model.state_dict(),stats=stats,epoch=epoch,
                    seed=seed,h=h,repeats=repeats,score=metric))
            rows.to_csv(folder/"selected_validation.csv",index=False)
            summary.to_csv(folder/"selected_summary.csv",index=False)
        entry = dict(epoch=epoch,elapsed=round(time.monotonic()-start,2),train=training,
                     validation=diag,valid=valid,score=metric,selected=selected,
                     response=json.loads(summary.to_json(orient="records",double_precision=12)))
        history.append(entry)
        J.dump(folder/"history.json",history)
        print(folder.name,epoch,summary.p_ratio_r2.round(4).tolist(),selected,entry["elapsed"],flush=True)
        if selected>=0 and epoch-selected>=20:
            break
    if selected < 0:
        J.dump(folder/"frozen.json",dict(status="no eligible checkpoint"))
        return
    J.dump(folder/"frozen.json",dict(status="completed",epoch=selected,validation=best,
           sha256=J.sha(folder/"selected.pt"),seconds=time.monotonic()-start))
    print("FROZEN",folder.name,selected,best,flush=True)


def main(repeats):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    R = V.H.frozen_modules()
    root = OUT / f"thermal{repeats}"
    root.mkdir(parents=True)
    files = [Path(__file__),Path(A.__file__),Path(V.__file__),Path(J.__file__),
             Path(sys.modules[DeltaLatentDynamicsMLP.__module__].__file__),
             Path(sys.modules["scoring"].__file__),Path(sys.modules["thermal_metric"].__file__)]
    if repeats == 3:
        from hpc.experiments.lens_mlp_mix_v1.encode import encode_repeats
        assert json.loads((OUT/"repeats/complete.json").read_text())["status"] == "completed"
        files.extend([CODE/"encode.py", OUT/"repeats/complete.json"])
    J.dump(root/"protocol.json",dict(**PROTOCOL, repeats=repeats,host=platform.node(),
           python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
           hashes={str(p):J.sha(p) for p in files}))
    for seed in SEEDS:
        ae,norm,train,val,meta = load_original(seed)
        stats = stats_for(train)
        J.dump(root/f"input_{seed}.json",meta)
        if repeats == 3:
            folder = root / f"cache_{seed}"
            folder.mkdir()
            extra = encode_repeats(ae,norm,train,folder)
            assert len(extra) == 240
            for i,r in enumerate(extra):
                src = train[i%120]
                assert (src["source"],src["trajectory_id"]) == (r["source"],r["trajectory_id"])
                assert r["thermal_seed"] == PROTOCOL["thermal_bases"][1+i//120]+r["trajectory_id"]
            J.save(folder/"latents.pt",extra)
            train.extend(extra)
        for h in (1,8):
            dest = root/f"s{seed}_h{h}"
            if (dest/"frozen.json").is_file():
                raise FileExistsError(dest)
            fit(R,ae,norm,train,val,stats,seed,h,repeats,dest)
    J.dump(root/"complete.json",dict(status="finished",seeds=SEEDS))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(int(sys.argv[1]))
