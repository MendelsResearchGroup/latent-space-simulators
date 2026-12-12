"""Full-200 frozen-AE adaptation with a zero-edit residual static attention context."""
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
from torch import nn

import common as M
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.propagator import StaticAttentionContextProjection

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT/'notebooks/results/mixed200_reduced_context_pool'
PROTOCOL = json.loads((CODE/'protocol.json').read_text())


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = imported('frozen_full200_runner', ROOT/PROTOCOL['full200_frozen_code']/'run.py')
LOSS_FRAMES = tuple(B.LOSS_FRAMES)
VAL_FRAMES = tuple(B.VAL_FRAMES)


class ResidualStaticContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = StaticAttentionContextProjection(16, 16)
        self.residual = nn.Linear(16, 16, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, h0: torch.Tensor, batch: torch.Tensor, stats: dict) -> torch.Tensor:
        contexts = []
        for graph in range(int(batch.max())+1):
            tokens = h0[batch == graph]
            assert tokens.ndim == 2 and tokens.shape[1] == 16 and len(tokens) > 0
            mean = (tokens.mean(0)-stats['context_mean'])/stats['context_std']
            contexts.append(mean+self.residual(self.attention(tokens).squeeze(0)))
        return torch.stack(contexts)


def step(prop, stats: dict, z: torch.Tensor, encoded_context: torch.Tensor) -> torch.Tensor:
    delta = prop((z-stats['z_mean'])/stats['z_std'], encoded_context,
                 context_is_encoded=True)
    return z+delta*stats['dz_std']+stats['dz_mean']


def train_batch(ae, prop, adapter, norm: dict, stats: dict, sims: list,
                indices: list[int]) -> torch.Tensor:
    seed_pack = B.pack(sims, [(i,1) for i in indices])
    z,h0,_ = B.encode_seed(ae,norm,seed_pack)
    context = adapter(h0,seed_pack['batch'],stats)
    targets = {frame:B.target(B.pack(sims,[(i,frame) for i in indices]),norm)
               for frame in LOSS_FRAMES}
    losses = []
    for frame in range(2,201):
        z = step(prop,stats,z,context)
        if frame in targets:
            decoded = ae.decode(z,h0,seed_pack['batch'])
            losses.append(B.graph_mse(decoded,targets[frame],seed_pack['batch'],len(indices)))
    assert len(losses) == len(LOSS_FRAMES)
    return torch.stack(losses).mean()


def predicted_latents(ae,prop,adapter,norm,stats,sim,frames):
    packed = B.pack([sim],[(0,1)])
    z,h0,_ = B.encode_seed(ae,norm,packed)
    context = adapter(h0,packed['batch'],stats)
    saved = {}
    for frame in range(2,max(frames)+1):
        z = step(prop,stats,z,context)
        if frame in frames:
            saved[frame] = z[0]
    return h0,torch.stack([saved[frame] for frame in frames])


@torch.no_grad()
def validate(ae,prop,adapter,norm,stats,sims):
    ae.eval();prop.eval();adapter.eval()
    by_source = {source:[] for source in PROTOCOL['sources']}
    for sim in sims:
        record = M.prepare_record(sim)
        h0,latent = predicted_latents(ae,prop,adapter,norm,stats,sim,VAL_FRAMES)
        decoded = B.decode_positions(ae,norm,record,h0,latent)
        truth = record['positions'][list(VAL_FRAMES)]
        error = ((decoded-truth)*record['half']).square().mean((1,2))
        by_source[record['source']].append(float(error.mean()))
    assert all(len(values)==20 for values in by_source.values())
    source = {name:float(np.mean(values)) for name,values in by_source.items()}
    return float(np.mean(list(source.values()))),source


@torch.no_grad()
def evaluate(ae,prop,adapter,norm,stats,manifest,split,folder):
    ae.eval();prop.eval();adapter.eval()
    paths = {'latent':[],'ae_reconstruction':[]}
    for sim in M.development_sims(manifest,split):
        record = M.prepare_record(sim)
        h0,predicted = predicted_latents(ae,prop,adapter,norm,stats,sim,tuple(range(2,201)))
        autonomous = torch.cat((record['positions'][:2],
                                B.decode_positions(ae,norm,record,h0,predicted)))
        recon_z = []
        for start in range(0,201,32):
            times = list(range(start,min(start+32,201)))
            z,_,_ = B.encode_seed(ae,norm,B.pack([sim],[(0,t) for t in times]))
            recon_z.append(z)
        reconstruction = B.decode_positions(ae,norm,record,h0,torch.cat(recon_z))
        truth = M.physical_truth(record)
        for mode,positions in (('latent',autonomous),('ae_reconstruction',reconstruction)):
            physical = M.physical_xy(record,positions)
            if mode=='latent':
                physical[:2] = truth[:2]
            paths[mode].append((record,truth,physical))
    M.assert_baseline_truth_parity(paths['latent'])
    for mode,rows in paths.items():
        M.score_paths(folder/mode,mode,rows)


def check_parity_and_gradients(ae,prop,adapter,norm,stats,sims):
    """Real eight-graph zero-edit parity and independent two-step gradient route."""
    packed = B.pack(sims,[(i,1) for i in range(8)])
    z,h0,mean_context = B.encode_seed(ae,norm,packed)
    adapted = adapter(h0,packed['batch'],stats)
    expected = (mean_context-stats['context_mean'])/stats['context_std']
    assert torch.equal(adapted,expected)
    original = B.step(prop,stats,z,mean_context)
    residual = step(prop,stats,z,adapted)
    assert torch.equal(original,residual)
    test_prop,test_adapter = copy.deepcopy(prop),copy.deepcopy(adapter)
    optimizer = torch.optim.Adam(list(test_prop.parameters())+list(test_adapter.parameters()),
                                 lr=1e-4,weight_decay=1e-5)
    receipts = []
    for iteration in (1,2):
        optimizer.zero_grad(set_to_none=True)
        loss = train_batch(ae,test_prop,test_adapter,norm,stats,sims,list(range(8)))
        loss.backward()
        w_grad = float(test_adapter.residual.weight.grad.abs().sum())
        pool_grad = sum(float(p.grad.abs().sum()) for p in test_adapter.attention.parameters()
                        if p.grad is not None)
        prop_grad = sum(float(p.grad.abs().sum()) for p in test_prop.parameters()
                        if p.grad is not None)
        assert np.isfinite(loss.item()) and w_grad > 0 and prop_grad > 0
        assert np.isfinite(pool_grad) and (pool_grad == 0 if iteration==1 else pool_grad > 0)
        assert all(p.grad is None for p in ae.parameters())
        receipts.append({'step':iteration,'loss':float(loss.detach()),
                         'projection_grad_l1':w_grad,'attention_grad_l1':pool_grad,
                         'prop_grad_l1':prop_grad})
        optimizer.step()
    return {'zero_edit_max_context_error':float((adapted-expected).detach().abs().max()),
            'zero_edit_max_next_latent_error':float((original-residual).detach().abs().max()),
            'steps':receipts,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main(check_only: bool):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(123)
    for stem in ('baseline_ae','baseline_prop'):
        assert M.sha(ROOT/PROTOCOL[stem]) == PROTOCOL[stem+'_sha256']
    _,manifest,split,train_sims,val_sims = M.load_inputs()
    ae,norm = M.load_ae()
    ae.eval().requires_grad_(False)
    bundle = torch.load(ROOT/PROTOCOL['baseline_prop'],map_location='cpu',weights_only=False)
    stats = bundle['stats']
    assert stats['fit_networks']==40 and stats['fit_start_range']==[1,491]
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle['model_state_dict'],strict=True)
    adapter = ResidualStaticContext()
    check = check_parity_and_gradients(ae,prop,adapter,norm,stats,train_sims)
    if check_only:
        print(json.dumps(check,indent=2),flush=True)
        return
    folder = OUT/'residual_attention'
    folder.mkdir(exist_ok=False)
    M.dump(folder/'gradient_check.json',check)
    assert check['peak_rss_kib'] < 16*1024*1024
    M.dump(folder/'recipe.json',{'job_id':os.environ.get('PBS_JOBID'),'seed':123,
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'baseline_ae_sha256':PROTOCOL['baseline_ae_sha256'],
        'baseline_prop_sha256':PROTOCOL['baseline_prop_sha256'],
        'data_manifest_sha256':M.sha(ROOT/PROTOCOL['data_manifest']),
        'split_sha256':M.sha(ROOT/PROTOCOL['split']),
        'train_ids':split['train_ids_by_count']['20'],
        'validation_ids':split['validation_ids'],
        'development_ids':split['development_ids'],
        'response_training_or_selection':False,'final_test_used':False})
    params = list(prop.parameters())+list(adapter.parameters())
    optimizer = torch.optim.Adam(params,lr=1e-4,weight_decay=1e-5)
    def save(epoch,score):
        torch.save({'ae_state_dict':copy.deepcopy(ae.state_dict()),
                    'prop_state_dict':copy.deepcopy(prop.state_dict()),
                    'adapter_state_dict':copy.deepcopy(adapter.state_dict()),
                    'stats':stats,'selected_epoch':epoch,'validation_mse':score},
                   folder/'model.pt')
    best,source = validate(ae,prop,adapter,norm,stats,val_sims)
    assert np.isfinite(best)
    baseline = json.loads((ROOT/'notebooks/results/mixed200_reduced_full_rollout/frozen_ae/fit_completed.json').read_text())
    assert baseline['selected_epoch']==-1
    assert np.isclose(best,baseline['selected_validation_mse'],rtol=0,atol=1e-11), (best,baseline)
    save(-1,best)
    history = [{'epoch':-1,'optimizer_steps':0,'train_mse':float('nan'),
        'val_autonomous_physical_position_mse':best,
        **{f'val_{name}':value for name,value in source.items()}}]
    steps=0
    order=list(range(40))
    for epoch in range(1,201):
        random.shuffle(order)
        prop.train();adapter.train()
        total=0.0
        for start in range(0,40,8):
            loss=train_batch(ae,prop,adapter,norm,stats,train_sims,order[start:start+8])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            total+=float(loss.detach())/5
        if epoch%5==0:
            score,source=validate(ae,prop,adapter,norm,stats,val_sims)
            assert np.isfinite(score)
            history.append({'epoch':epoch,'optimizer_steps':steps,'train_mse':total,
                'val_autonomous_physical_position_mse':score,
                **{f'val_{name}':value for name,value in source.items()}})
            pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
            print('residual_attention',epoch,score,flush=True)
            if score<best*(1-1e-6):
                best=score
                save(epoch,score)
    chosen=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
    prop.load_state_dict(chosen['prop_state_dict'])
    adapter.load_state_dict(chosen['adapter_state_dict'])
    M.dump(folder/'fit_completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'selected_epoch':chosen['selected_epoch'],'selected_validation_mse':best,
        'optimizer_steps':steps,'passes':200,'checkpoint_sha256':M.sha(folder/'model.pt'),
        'fit_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims,val_sims
    evaluate(ae,prop,adapter,norm,stats,manifest,split,folder)
    M.dump(folder/'completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'checkpoint_sha256':M.sha(folder/'model.pt'),'primary_horizons':[50,100,150,200],
        'modes':['ae_reconstruction','latent'],'final_test_used':False,
        'total_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)
