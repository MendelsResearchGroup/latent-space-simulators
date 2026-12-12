"""Two predeclared terminal-primary h1-k8 seeds with selector diagnostics."""
from __future__ import annotations

import argparse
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
OUT=ROOT/'notebooks/results/mixed200_reduced_prop_terminal_seeds'
PROTOCOL=json.loads((CODE/'protocol.json').read_text())


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S=imported('frozen_selector_runner',ROOT/PROTOCOL['selector_frozen_code']/'run.py')
P=S.P
ARM=S.ARM


def main(seed):
    assert seed in PROTOCOL['seeds']
    started=time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(seed)
    assert M.sha(ROOT/PROTOCOL['frozen_ae'])==PROTOCOL['frozen_ae_sha256']
    assert M.sha(ROOT/PROTOCOL['baseline_cache']/'cache_manifest.json')==PROTOCOL['baseline_cache_manifest_sha256']
    assert M.sha(ROOT/PROTOCOL['data_manifest'])==PROTOCOL['data_manifest_sha256']
    assert M.sha(ROOT/PROTOCOL['split'])==PROTOCOL['split_sha256']
    folder=OUT/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    train,val,cache_receipt=P.load_cache()
    ae,norm=M.load_ae()
    stats=P.statistics(train)
    model=make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows=[(i,t) for i in range(40) for t in range(1,492)]
    assert len(rows)==19640
    M.dump(folder/'recipe.json',{'job_id':os.environ.get('PBS_JOBID'),'seed':seed,
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'selector_code_manifest_sha256':M.sha(ROOT/PROTOCOL['selector_frozen_code']/'manifest.json'),
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'cache_manifest_sha256':M.sha(ROOT/PROTOCOL['baseline_cache']/'cache_manifest.json'),
        'cache_files_sha256':cache_receipt['files_sha256'],
        'train_ids':cache_receipt['train_ids'],
        'validation_ids':cache_receipt['validation_ids'],
        'development_ids':cache_receipt['development_ids'],
        'starts':[1,491],'passes':60,'batch_size':32,
        'optimizer_steps_expected':36840,'validate_every_steps':614,
        'terminal_primary':True,'response_training_or_selection':False,
        'final_test_used':False})
    history=[]
    best={'physical':float('inf'),'latent_k8':float('inf')}
    selections={}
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
        latent,latent_source=S.latent_validation(model,stats,val)
        assert np.isfinite(physical) and np.isfinite(latent)
        history.append({'epoch':epoch,'optimizer_steps':steps,
            'train_standardized_free_run_mse':total/len(rows),
            'val_autonomous_physical_position_mse':physical,
            'val_heldout_k8_standardized_latent_mse':latent,
            **{f'physical_{name}':value for name,value in physical_source.items()},
            **{f'latent_k8_{name}':value for name,value in latent_source.items()}})
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        print(f'seed{seed}',epoch,steps,physical,latent,flush=True)
        for name,score in (('physical',physical),('latent_k8',latent)):
            if not np.isfinite(best[name]) or score<best[name]*(1-1e-6):
                best[name]=score
                selections[name]={'epoch':epoch,'step':steps,'validation_mse':score}
                S.save(folder,name,model,stats,epoch,steps,score)
        model.train()
    assert steps==36840 and len(history)==60
    S.save(folder,'terminal',model,stats,59,steps,float('nan'))
    selections['terminal']={'epoch':59,'step':steps,'validation_mse':None,
                            'predeclared_primary':True}
    M.dump(folder/'fit_completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'seed':seed,'passes':60,'optimizer_steps':steps,
        'unique_starts_per_pass':len(rows),'validation_checks':60,
        'selected':selections,'relative_selection_tolerance':1e-6,
        'terminal_primary':True,
        'checkpoints_sha256':{name:M.sha(folder/f'{name}.pt') for name in selections},
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train,val
    evaluated=[]
    for name in ('terminal','physical','latent_k8'):
        checkpoint=torch.load(folder/f'{name}.pt',map_location='cpu',weights_only=False)
        target=folder/name
        target.mkdir()
        reused=next((prior for prior,prior_state in evaluated
                     if S.same_weights(prior_state,checkpoint['model_state_dict'])),None)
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
        'seed':seed,'terminal_primary':True,
        'checkpoint_sha256':{name:M.sha(folder/f'{name}.pt') for name in selections},
        'development_ids':list(range(80,120)),'sources':PROTOCOL['sources'],
        'primary_horizons':[100,150,200],'final_test_used':False,
        'total_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=PROTOCOL['seeds'],required=True)
    main(parser.parse_args().seed)
