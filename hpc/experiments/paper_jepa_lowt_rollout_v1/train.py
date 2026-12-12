"""Recreate the missing AE20 warm fit, then run frozen-recipe JEPA and rollout."""
import copy
import gc
import json
import math
import platform
import random
import sys
import time
import numpy as np
import torch
from . import core as C
from lss.dynamics.experiment import run_latent_experiment, seed_everything
from lss.dynamics.simulation import batch_delta_graphs, ae_target_tensor


def warm_fit():
    folder=C.selected_folder('twenty',123)/'warm'
    if (folder/'completed.json').exists():
        C._warm_entry('twenty',123)
        return
    folder.mkdir(parents=True,exist_ok=True)
    recipe_source=C.ROOT/'notebooks/results/mini_temperature200_frames500/joint_low/recipe.json'
    cfg=json.loads(recipe_source.read_text())['config']
    cfg['cache_path']=str(folder/'ae.pt')
    source=C.source_spec()
    recipe=dict(config=cfg,source=source,seed=123,training_ids=list(range(20)),
        validation_ids=list(range(20,40)),heldout_ids=list(range(40,120)),
        protocol_sha256=C.sha(C.CODE/'protocol.json'),source_recipe_sha256=C.sha(recipe_source),
        host=platform.node(),environment=sys.executable,torch=torch.__version__,
        execution='Original warmup followed by original uniform coordinate objective; GPU float32, no TF32. No heldout loading.')
    if (folder/'recipe.json').exists():
        assert json.loads((folder/'recipe.json').read_text())==recipe
    else:C.dump(folder/'recipe.json',recipe)
    seed_everything(123)
    if not (folder/'warmup_completed.json').exists():
        result=run_latent_experiment(source,cfg,device='cuda')
        result['ae_history'].to_csv(folder/'warmup_history.csv',index=False)
        C.dump(folder/'warmup_completed.json',dict(checkpoint_sha256=C.sha(folder/'ae.pt')))
        del result;gc.collect();torch.cuda.empty_cache()
    from lss.dynamics._compat.experiment import _load_ae_cache
    bundle=_load_ae_cache(folder/'ae.pt',cfg,device='cuda')
    ae,norm=bundle['ae'],bundle['normalizers']
    train=C.load_split('twenty','train');val=C.load_split('twenty','validation')
    ae.requires_grad_(True)
    rows=[(i,t) for i in range(len(train)) for t in range(500)]

    def objective(sims,part):
        b=batch_delta_graphs(sims,part,pos_dim=2,device='cuda',node_feature_mode='normalized_delta',edge_mode='compact_stored')
        target=(ae_target_tensor(b,'normalized_delta')-norm['target_mean'])/norm['target_std']
        pred,_=ae((b['node_feature']-norm['node_feature_mean'])/norm['node_feature_std'],b['ref_pos'],
            (b['edge_attr']-norm['edge_mean'])/norm['edge_std'],
            (b['ref_edge_attr']-norm['ref_edge_mean'])/norm['ref_edge_std'],b['edge_index'],b['batch'])
        err=(pred-target).square().mean(-1)
        return torch.stack([err[b['batch']==j].mean() for j in range(len(part))]).mean()

    @torch.no_grad()
    def validation():
        ae.eval();scores=[]
        for source_name in C.SOURCES:
            selected=[(i,t) for i,s in enumerate(val) if str(s[0].source_name)==source_name for t in range(500)]
            total=0.
            for start in range(0,len(selected),32):
                part=selected[start:start+32];total+=float(objective(val,part))*len(part)
            scores.append(total/len(selected))
        return float(np.mean(scores))

    opt=torch.optim.Adam(ae.parameters(),lr=1e-4,weight_decay=1e-5)
    recovery=folder/'uniform_recovery.pt'
    if recovery.exists():
        r=torch.load(recovery,map_location='cuda',weights_only=False)
        assert r['recipe_sha256']==C.sha(folder/'recipe.json')
        ae.load_state_dict(r['ae']);opt.load_state_dict(r['optimizer'])
        best,state,bad,history,first,rows=r['best'],r['best_state'],r['bad'],r['history'],r['next_epoch'],r['rows']
        random.setstate(r['python_rng']);np.random.set_state(r['numpy_rng'])
        torch.set_rng_state(r['torch_rng'].cpu());torch.cuda.set_rng_state_all(r['cuda_rng'])
    else:
        best=validation();state=copy.deepcopy(ae.state_dict());bad=0
        history=[dict(epoch=0,val_loss=best)];first=1
    for epoch in range(first,61):
        if bad>=12:break
        random.shuffle(rows);ae.train();total=0.
        for start in range(0,len(rows),32):
            part=rows[start:start+32];opt.zero_grad(set_to_none=True)
            loss=objective(train,part);loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(),1.,error_if_nonfinite=True)
            opt.step();total+=float(loss.detach())*len(part)
        score=validation()
        if not math.isfinite(score):raise ValueError('Nonfinite warm validation')
        if score<best-1e-8:best,state,bad=score,copy.deepcopy(ae.state_dict()),0
        else:bad+=1
        history.append(dict(epoch=epoch,train_loss=total/len(rows),val_loss=score,best=best))
        C.dump(folder/'uniform_history.json',history)
        C.save(recovery,dict(ae=ae.state_dict(),optimizer=opt.state_dict(),best=best,best_state=state,
            bad=bad,history=history,next_epoch=epoch+1,rows=rows,python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            recipe_sha256=C.sha(folder/'recipe.json')))
        print('AE20 WARM',epoch,'validation',score,'best',best,flush=True)
    saved=torch.load(folder/'ae.pt',map_location='cpu',weights_only=False)
    saved['ae_state_dict']={k:v.detach().cpu() for k,v in state.items()}
    saved['ae_history']=history
    C.save(folder/'ae.pt',saved)
    C.dump(folder/'completed.json',dict(status='completed',checkpoint_sha256=C.sha(folder/'ae.pt'),
        recipe_sha256=C.sha(folder/'recipe.json'),validation_mse=best,host=platform.node(),environment=sys.executable))
    del ae,train,val,bundle;C.load_split.cache_clear();gc.collect();torch.cuda.empty_cache()


def main():
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('PC CUDA required')
    C.OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((C.OUT/'source_snapshot/manifest.json').read_text())
    for name,digest in manifest['files'].items():C.checked(C.ROOT/name,digest)
    warm_fit()
    # Explicit process-local adapter; the original frozen trainer is unchanged.
    from hpc.experiments.paper_jepa_lowt_v1 import train as original_jepa
    original_jepa.C=C
    original_jepa.fit('twenty',123)
    C.load_split.cache_clear();gc.collect();torch.cuda.empty_cache()
    from .propagate import run
    run()


if __name__=='__main__':main()
