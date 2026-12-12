"""Canonical h1-k8 frozen-AE propagator with 60 training originals per source."""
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
import latent as L
from lss.dynamics.canonical import CanonicalDynamicsConfig,make_canonical_propagator

ROOT=Path(os.environ['LSS_PROJECT_ROOT'])
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mixed200_reduced_prop_more_data'
PROTOCOL=json.loads((CODE/'protocol.json').read_text())


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P=imported('frozen_prop_runner',ROOT/PROTOCOL['prop_frozen_code']/'run.py')


def load_cache():
    local=OUT/'cache'
    receipt=json.loads((local/'cache_manifest.json').read_text())
    assert receipt['status']=='completed'
    assert receipt['protocol_sha256']==M.sha(CODE/'protocol.json')
    assert receipt['code_manifest_sha256']==M.sha(CODE/'manifest.json')
    assert receipt['frozen_ae_sha256']==PROTOCOL['frozen_ae_sha256']
    assert receipt['training_ids']==list(range(60)) and receipt['counts']=={
        'training':120,'reused':40,'new_encoded':80}
    assert M.sha(local/'training.pt')==receipt['training_sha256']
    old=ROOT/PROTOCOL['baseline_cache']
    old_receipt=json.loads((old/'cache_manifest.json').read_text())
    assert M.sha(old/'cache_manifest.json')==PROTOCOL['baseline_cache_manifest_sha256']
    assert old_receipt['frozen_ae_sha256']==PROTOCOL['frozen_ae_sha256']
    assert all(M.sha(old/f'{part}.pt')==old_receipt['files_sha256'][part]
               for part in ('validation','development'))
    train=torch.load(local/'training.pt',map_location='cpu',weights_only=False)
    val=torch.load(old/'validation.pt',map_location='cpu',weights_only=False)
    assert len(train)==120 and len(val)==40
    for name in PROTOCOL['sources']:
        assert [r['trajectory_id'] for r in train if r['source']==name]==list(range(60))
        assert [r['trajectory_id'] for r in val if r['source']==name]==list(range(60,80))
    assert all(r['z'].shape==(500,2) for r in train)
    assert all(r['z'].shape==(500,2) for r in val)
    return train,val,receipt,old_receipt


@torch.no_grad()
def evaluate(folder,model,stats,ae,norm,old_receipt):
    old=ROOT/PROTOCOL['baseline_cache']
    development=torch.load(old/'development.pt',map_location='cpu',weights_only=False)
    assert len(development)==80
    model.eval()
    paths=[]
    for item in development:
        record=item['record']
        record['context']=item['context']
        previous,current=item['z'][0],item['z'][1]
        predicted=[]
        for _ in range(2,201):
            following=P.step(model,1,stats,previous.unsqueeze(0),current.unsqueeze(0),
                             item['context'].unsqueeze(0)).squeeze(0)
            previous,current=current,following
            predicted.append(following)
        decoded=L.decode_many(ae,norm,record,torch.stack(predicted))
        positions=torch.cat((record['positions'][:2],decoded),dim=0)
        truth=M.physical_truth(record)
        physical=M.physical_xy(record,positions)
        physical[:2]=truth[:2]
        paths.append((record,truth,physical))
    M.assert_baseline_truth_parity(paths)
    M.score_paths(folder/'latent','latent',paths)
    baseline=ROOT/'notebooks/results/mixed200_reduced_prop_focus/ae_reconstruction/development'
    baseline_summary=baseline/'source_horizon_summary.csv'
    baseline_prefix=baseline/'per_network_prefix.csv'
    ae_output=folder/'ae_reconstruction'/'development'
    ae_output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(baseline_summary,ae_output/baseline_summary.name)
    shutil.copy2(baseline_prefix,ae_output/baseline_prefix.name)
    M.dump(folder/'ae_reconstruction'/'reuse_receipt.json',{
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'baseline_cache_manifest_sha256':PROTOCOL['baseline_cache_manifest_sha256'],
        'baseline_development_cache_sha256':old_receipt['files_sha256']['development'],
        'source_summary_source':str(baseline_summary.relative_to(ROOT)),
        'source_summary_sha256':M.sha(baseline_summary),
        'per_network_prefix_sha256':M.sha(baseline_prefix),
        'position_paths_source':str((baseline/'positions').relative_to(ROOT)),
        'physical_inverse_and_estimator_unchanged':True})


def main():
    started=time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(123)
    assert M.sha(ROOT/PROTOCOL['frozen_ae'])==PROTOCOL['frozen_ae_sha256']
    assert M.sha(ROOT/PROTOCOL['data_manifest'])==PROTOCOL['data_manifest_sha256']
    assert M.sha(ROOT/PROTOCOL['split'])==PROTOCOL['split_sha256']
    train,val,cache_receipt,old_receipt=load_cache()
    ae,norm=M.load_ae()
    stats=P.statistics(train)
    assert stats['fit_networks']==120 and stats['fit_start_range']==[1,491]
    model=make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    rows=[(i,t) for i in range(120) for t in range(1,492)]
    assert len(rows)==58920
    folder=OUT/'all60_per_source'
    folder.mkdir(exist_ok=False)
    M.dump(folder/'recipe.json',{'job_id':os.environ.get('PBS_JOBID'),'seed':123,
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'cache_manifest_sha256':M.sha(OUT/'cache/cache_manifest.json'),
        'cache_training_sha256':cache_receipt['training_sha256'],
        'baseline_cache_manifest_sha256':PROTOCOL['baseline_cache_manifest_sha256'],
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'train_ids':list(range(60)),'validation_ids':list(range(60,80)),
        'development_ids':list(range(80,120)),
        'source_count':2,'train_graph_count':120,
        'training_starts':[1,491],'unique_starts_per_pass':len(rows),
        'passes':20,'batch_size':32,'batches_per_pass':1842,
        'optimizer_steps_expected':36840,'validation_every_optimizer_steps':614,
        'validation_frames':[50,100,200],
        'response_training_or_selection':False,'final_test_used':False})
    arm={'history':1,'loss_horizon':8}
    history=[]
    best=float('inf')
    steps=0
    for epoch in range(20):
        random.shuffle(rows)
        model.train()
        total=0.0
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            loss=P.training_loss(model,arm,stats,train,part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            total+=float(loss.detach())*len(part)
            if steps%614==0:
                score,source=P.validate(model,1,stats,val,ae,norm)
                assert np.isfinite(score) and all(np.isfinite(v) for v in source.values())
                history.append({'epoch':epoch,'optimizer_steps':steps,
                    'train_standardized_free_run_mse_so_far':total/((start+len(part))),
                    'val_autonomous_physical_position_mse':score,
                    **{f'val_{name}':value for name,value in source.items()}})
                pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                print('all60',epoch,steps,score,flush=True)
                if not np.isfinite(best) or score<best*(1-1e-6):
                    best,selected_epoch,selected_step=score,epoch,steps
                    torch.save({'model_state_dict':copy.deepcopy(model.state_dict()),
                        'stats':stats,'selected_epoch':selected_epoch,
                        'selected_optimizer_step':selected_step,'validation_mse':best},
                        folder/'model.pt')
                model.train()
    assert steps==36840 and len(history)==60
    chosen=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(chosen['model_state_dict'])
    M.dump(folder/'fit_completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'selected_epoch':selected_epoch,'selected_optimizer_step':selected_step,
        'selected_validation_mse':best,'relative_selection_tolerance':1e-6,
        'optimizer_steps':steps,'passes':20,'validation_checks':60,
        'unique_starts_per_pass':len(rows),'train_graph_count':120,
        'checkpoint_sha256':M.sha(folder/'model.pt'),
        'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'trained_parameter_count':sum(p.numel() for p in model.parameters()),
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train,val
    evaluate(folder,model,stats,ae,norm,old_receipt)
    M.dump(folder/'completed.json',{'status':'completed','job_id':os.environ.get('PBS_JOBID'),
        'checkpoint_sha256':M.sha(folder/'model.pt'),
        'development_ids':list(range(80,120)),
        'sources':PROTOCOL['sources'],'primary_horizons':[100,150,200],
        'final_test_used':False,'total_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=='__main__':
    main()
