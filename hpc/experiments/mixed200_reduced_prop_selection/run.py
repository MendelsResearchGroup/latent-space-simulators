"""Identical h1-k8 training with two coordinate/latent validation selectors."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
from lss.dynamics.canonical import CanonicalDynamicsConfig,make_canonical_propagator

ROOT=Path(os.environ['LSS_PROJECT_ROOT'])
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mixed200_reduced_prop_selection'
PROTOCOL=json.loads((CODE/'protocol.json').read_text())


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P=imported('frozen_h1k8_runner',ROOT/PROTOCOL['prop_frozen_code']/'run.py')
ARM={'history':1,'loss_horizon':8}


@torch.no_grad()
def latent_validation(model,stats,val):
    model.eval()
    scores={}
    for name in PROTOCOL['sources']:
        indices=[i for i,item in enumerate(val) if item['source']==name]
        assert len(indices)==20
        rows=[(i,t) for i in indices for t in range(1,492)]
        total=0.0
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            total+=float(P.training_loss(model,ARM,stats,val,part))*len(part)
        scores[name]=total/len(rows)
    return float(np.mean(list(scores.values()))),scores


def same_weights(first,second):
    return all(torch.equal(first[key],second[key]) for key in first)


def save(folder,name,model,stats,epoch,step,score):
    torch.save({'model_state_dict':copy.deepcopy(model.state_dict()),
                'stats':stats,'selected_epoch':epoch,'selected_optimizer_step':step,
                'validation_mse':score,'selection_rule':name},folder/f'{name}.pt')


def main():
    started=time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(123)
    assert M.sha(ROOT/PROTOCOL['frozen_ae'])==PROTOCOL['frozen_ae_sha256']
    assert M.sha(ROOT/PROTOCOL['historical_prop'])==PROTOCOL['historical_prop_sha256']
    assert M.sha(ROOT/PROTOCOL['data_manifest'])==PROTOCOL['data_manifest_sha256']
    assert M.sha(ROOT/PROTOCOL['split'])==PROTOCOL['split_sha256']
    assert M.sha(ROOT/PROTOCOL['baseline_cache']/'cache_manifest.json')==PROTOCOL['baseline_cache_manifest_sha256']
    folder=OUT/'h1_k8_selectors'
    folder.mkdir(parents=True,exist_ok=False)
    train,val,cache_receipt=P.load_cache()
    ae,norm=M.load_ae()
    stats=P.statistics(train)
    model=make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows=[(i,t) for i in range(40) for t in range(1,492)]
    assert len(rows)==19640
    M.dump(folder/'recipe.json',{'job_id':os.environ.get('PBS_JOBID'),'seed':123,
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'historical_prop_sha256':PROTOCOL['historical_prop_sha256'],
        'cache_manifest_sha256':M.sha(ROOT/PROTOCOL['baseline_cache']/'cache_manifest.json'),
        'cache_files_sha256':cache_receipt['files_sha256'],
        'train_ids':cache_receipt['train_ids'],
        'validation_ids':cache_receipt['validation_ids'],
        'development_ids':cache_receipt['development_ids'],
        'starts':[1,491],'passes':60,'batch_size':32,
        'optimizer_steps_expected':36840,'validate_every_steps':614,
        'latent_validation_starts':[1,491],
        'response_training_or_selection':False,'final_test_used':False})
    history=[]
    best={'physical':float('inf'),'latent_k8':float('inf')}
    selection={}
    steps=0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total=0.0
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            loss=P.training_loss(model,ARM,stats,train,part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            total+=float(loss.detach())*len(part)
        assert steps==(epoch+1)*614
        physical,physical_source=P.validate(model,1,stats,val,ae,norm)
        latent,latent_source=latent_validation(model,stats,val)
        assert np.isfinite(physical) and np.isfinite(latent)
        history.append({'epoch':epoch,'optimizer_steps':steps,
            'train_standardized_free_run_mse':total/len(rows),
            'val_autonomous_physical_position_mse':physical,
            'val_heldout_k8_standardized_latent_mse':latent,
            **{f'physical_{name}':score for name,score in physical_source.items()},
            **{f'latent_k8_{name}':score for name,score in latent_source.items()}})
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print('selector',epoch,steps,physical,latent,flush=True)
        for name,score in (('physical',physical),('latent_k8',latent)):
            if not np.isfinite(best[name]) or score<best[name]*(1-1e-6):
                best[name]=score
                selection[name]={'epoch':epoch,'step':steps,'validation_mse':score}
                save(folder,name,model,stats,epoch,steps,score)
        model.train()
    assert steps==36840 and len(history)==60
    save(folder,'terminal',model,stats,59,steps,float('nan'))
    selection['terminal']={'epoch':59,'step':steps,'validation_mse':None}
    historical=torch.load(ROOT/PROTOCOL['historical_prop'],map_location='cpu',weights_only=False)
    physical_checkpoint=torch.load(folder/'physical.pt',map_location='cpu',weights_only=False)
    exact=same_weights(historical['model_state_dict'],physical_checkpoint['model_state_dict'])
    assert exact and selection['physical']['epoch']==historical['selected_epoch']
    M.dump(folder/'fit_completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'passes':60,'optimizer_steps':steps,'unique_starts_per_pass':len(rows),
        'validation_checks':60,'validation_networks_per_source':20,
        'latent_validation_starts_per_network':491,
        'selected':selection,'relative_selection_tolerance':1e-6,
        'physical_weights_bitexact_historical':exact,
        'checkpoints_sha256':{name:M.sha(folder/f'{name}.pt') for name in selection},
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train,val
    evaluated=[]
    for name in ('physical','latent_k8','terminal'):
        checkpoint=torch.load(folder/f'{name}.pt',map_location='cpu',weights_only=False)
        target=folder/name
        target.mkdir()
        reused=next((prior for prior,prior_state in evaluated
                     if same_weights(prior_state,checkpoint['model_state_dict'])),None)
        if reused is None:
            model.load_state_dict(checkpoint['model_state_dict'])
            P.evaluate(target,model,1,stats,ae,norm)
            evaluated.append((name,checkpoint['model_state_dict']))
        else:
            shutil.copytree(folder/reused/'latent',target/'latent')
            M.dump(target/'evaluation_reuse.json',{'same_weights_as':reused,
                'source_checkpoint_sha256':M.sha(folder/f'{reused}.pt'),
                'target_checkpoint_sha256':M.sha(folder/f'{name}.pt'),
                'source_summary_sha256':M.sha(folder/reused/'latent/development/source_horizon_summary.csv')})
    old=ROOT/'notebooks/results/mixed200_reduced_prop_focus/ae_reconstruction/development'
    M.dump(folder/'ae_reconstruction_reuse.json',{
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'source':str(old.relative_to(ROOT)),
        'summary_sha256':M.sha(old/'source_horizon_summary.csv'),
        'per_network_prefix_sha256':M.sha(old/'per_network_prefix.csv'),
        'physical_paths_source':str((old/'positions').relative_to(ROOT))})
    M.dump(folder/'completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'checkpoint_sha256':{name:M.sha(folder/f'{name}.pt') for name in selection},
        'development_ids':list(range(80,120)),'sources':PROTOCOL['sources'],
        'primary_horizons':[100,150,200],'final_test_used':False,
        'total_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=='__main__':
    main()
