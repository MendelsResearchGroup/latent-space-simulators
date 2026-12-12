"""Portable CPU repeat of the frozen direct-GNN stability recipe."""
from __future__ import annotations
import argparse,copy,hashlib,importlib.util,json,os,random,resource,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=ROOT/'hpc/experiments/paper_gnn_stability_v1'
FROZEN=ROOT/'notebooks/results/paper_gnn_stability_v1'
OUT=ROOT/'notebooks/results/paper_gnn_cpu_server_repeats_v1'
OLD=ROOT/'notebooks/results/paper_matched_gnn60_v1/code_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
os.environ['LSS_PROJECT_ROOT']=str(ROOT)
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
from lss.dynamics.gnn_tuning import training_loss,rollout_many,velocity_statistics
from hpc.experiments.paper_gnn_stability_v1.loss import stability_loss

def import_old():
    spec=importlib.util.spec_from_file_location('frozen_matched_gnn_run',OLD/'run.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
old=import_old()
P=json.loads((CODE/'protocol.json').read_text())
SOURCES=tuple(P['sources'])
VAL_STARTS=tuple(np.rint(np.linspace(2,498,32)).astype(int).tolist())

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def verify_inputs():
    if sha(CODE/'protocol.json')!=json.loads((FROZEN/'source_snapshot/hashes.json').read_text())['hpc/experiments/paper_gnn_stability_v1/protocol.json']:
        raise ValueError('Protocol changed from frozen snapshot')
    hashes=json.loads((FROZEN/'source_snapshot/hashes.json').read_text())
    for relative,expected in hashes.items():
        if sha(ROOT/relative)!=expected or sha(FROZEN/'source_snapshot'/relative)!=expected:
            raise ValueError(f'Frozen source changed: {relative}')
    for key,path in (('old_code_manifest_sha256',OLD/'manifest.json'),
                     ('old_cache_receipt_sha256',ROOT/'notebooks/results/paper_matched_gnn60_v1/cache/receipt.json'),
                     ('old_gnn_run_sha256',OLD/'run.py')):
        if sha(path)!=P[key]:raise ValueError(f'Pinned input changed: {key}')
    cache=ROOT/'notebooks/results/paper_matched_gnn60_v1/cache'
    receipt=json.loads((cache/'receipt.json').read_text())
    if receipt['status']!='completed' or receipt['files_sha256']!=P['old_cache_files_sha256']:
        raise ValueError('Prepared cache receipt differs from pinned recipe')
    for name,digest in P['old_cache_files_sha256'].items():
        if sha(cache/f'{name}.pt')!=digest:raise ValueError(f'Prepared cache changed: {name}')
    train=torch.load(cache/'training.pt',map_location='cpu',weights_only=False)
    val=torch.load(cache/'validation.pt',map_location='cpu',weights_only=False)
    stats=torch.load(cache/'statistics.pt',map_location='cpu',weights_only=False)
    if len(train)!=120 or len(val)!=80:raise ValueError('Prepared split count changed')
    for source in SOURCES:
        if [r['trajectory_id'] for r in train if r['source']==source]!=list(range(60)):
            raise ValueError(f'Training IDs changed: {source}')
        if [r['trajectory_id'] for r in val if r['source']==source]!=list(range(60,100)):
            raise ValueError(f'Validation IDs changed: {source}')
    return train,val,stats,receipt

def state_hash(model):return old.state_hash(model)

def rng_state():return old.rng_state()

def restore_rng(state):old.restore_rng(state)

def checkpoint(path,value):old.save_atomic(path,value)

@torch.no_grad()
def one_step_diagnostic(model,val,stats,mode):
    result={};model.eval()
    for source in SOURCES:
        ids=[i for i,r in enumerate(val) if r['source']==source]
        examples=[(i,t) for i in ids for t in VAL_STARTS]
        total=0.0
        for start in range(0,len(examples),16):
            part=examples[start:start+16]
            loss=training_loss(model,val,part,stats,mode,1)
            total+=float(loss)*len(part)
        result[source]=total/len(examples)
    return result

@torch.no_grad()
def response_check(epoch,steps,model,val,stats,mode,folder):
    model.eval();paths=[]
    for start in range(0,len(val),8):
        group=val[start:start+8]
        predicted=rollout_many(model,group,stats,mode)
        for record,path in zip(group,predicted,strict=True):
            truth=old.M.physical_truth(record)
            physical=old.M.physical_xy(record,path)
            physical[:3]=truth[:3]
            paths.append((record,truth,physical))
    rows,summaries=old.S.score_physical_paths(paths,(100,150,200))
    target=folder/'validation'/f'epoch_{epoch:03d}'
    target.mkdir(parents=True,exist_ok=True)
    identity={'epoch':epoch,'optimizer_steps':steps,'model_state_sha256':state_hash(model)}
    identity_path=target/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text())!=identity:raise ValueError('Validation replay model mismatch')
    else:dump(identity_path,identity)
    rows.to_csv(target/'per_network.csv',index=False)
    summaries.to_csv(target/'source_horizon_summary.csv',index=False)
    h200=summaries[summaries.horizon.eq(200)].set_index('source')
    eligible=all(int(h200.loc[s,'total'])==40 and int(h200.loc[s,'true_valid'])==40 and
                 int(h200.loc[s,'valid'])==40 and np.isfinite(h200.loc[s,'p_ratio_r2']) for s in SOURCES)
    score=float(h200.p_ratio_r2.mean()) if eligible else None
    return {'epoch':epoch,'optimizer_steps':steps,'eligible':eligible,'score':score,
            'h200_valid':{s:int(h200.loc[s,'valid']) for s in SOURCES},
            'h200_total':{s:int(h200.loc[s,'total']) for s in SOURCES},
            'h200_true_valid':{s:int(h200.loc[s,'true_valid']) for s in SOURCES},
            'one_step_by_source':one_step_diagnostic(model,val,stats,mode),
            'per_network_sha256':sha(target/'per_network.csv'),'summary_sha256':sha(target/'source_horizon_summary.csv')}

def fit(config_id,seed):
    torch.set_num_threads(6)
    config=(P['configs'][config_id] if config_id in P['configs'] else
            P['baseline_repeat_config'] if config_id==P['baseline_config'] else
            P['prior_configs'][config_id])
    train,val,stats,receipt=verify_inputs()
    stats={**stats,**velocity_statistics(train)}
    old.seed_everything(seed)
    architecture={'hidden_dim':config['width'],'steps':config['depth']}
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=config['width'],steps=config['depth'])
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3,
             threshold=1e-4,threshold_mode='abs',min_lr=1e-6)
    folder=OUT/f'{config_id}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    (folder/'validation').mkdir(exist_ok=True)
    if (folder/'selected_frozen.json').exists():raise FileExistsError('Already selected')
    starts=range(2,500-config['horizon'])
    rows=[(i,t) for i in range(len(train)) for t in starts]
    if len(rows)!=120*(498-config['horizon']):raise ValueError('Window count changed')
    micro=8 if config_id in P['configs'] else 16 if config['horizon']==1 else 2
    best_score=best_epoch=last_improvement=first_eligible=None
    epoch=0;cursor=0;steps=0;epoch_loss_sum=0.0;finished=False
    history=[];validations=[];resume=folder/'resume.pt';started=time.monotonic()
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        if saved['protocol_sha256']!=sha(CODE/'protocol.json') or saved['config_id']!=config_id or saved['seed']!=seed:
            raise ValueError('Resume identity mismatch')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);restore_rng(saved['rng'])
        epoch=saved['epoch'];cursor=saved['cursor'];rows=saved['rows'];steps=saved['steps']
        best_score=saved['best_score'];best_epoch=saved['best_epoch'];last_improvement=saved['last_improvement']
        first_eligible=saved['first_eligible'];epoch_loss_sum=saved['epoch_loss_sum'];finished=saved['finished']
        history=saved['history'];validations=saved['validations']
    else:
        dump(folder/'recipe.json',{'config_id':config_id,'config':config,'seed':seed,'job_id':os.getenv('PBS_JOBID'),
             'protocol_sha256':sha(CODE/'protocol.json'),'old_cache_receipt_sha256':sha(ROOT/'notebooks/results/paper_matched_gnn60_v1/cache/receipt.json'),
             'architecture':architecture,'mode':config['mode'],'response_in_validation_selection_only':True})
    def save(next_epoch,next_cursor):
        checkpoint(resume,{'protocol_sha256':sha(CODE/'protocol.json'),'config_id':config_id,'seed':seed,
            'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'rng':rng_state(),'epoch':next_epoch,'cursor':next_cursor,'rows':rows,'steps':steps,
            'best_score':best_score,'best_epoch':best_epoch,'last_improvement':last_improvement,
            'first_eligible':first_eligible,'epoch_loss_sum':epoch_loss_sum,'finished':finished,
            'history':history,'validations':validations})
    def validate(completed_epoch):
        nonlocal best_score,best_epoch,last_improvement,first_eligible
        result=response_check(completed_epoch,steps,model,val,stats,config['mode'],folder)
        result['lr_before_scheduler']=optimizer.param_groups[0]['lr']
        if result['eligible']:
            if first_eligible is None:first_eligible=completed_epoch
            if best_score is None or result['score']>best_score+1e-4:
                best_score=result['score'];best_epoch=last_improvement=completed_epoch
                checkpoint(folder/'best_response.pt',{'model_state_dict':copy.deepcopy(model.state_dict()),
                    'stats':stats,'architecture':architecture,'mode':config['mode'],'config_id':config_id,
                    'epoch':completed_epoch,'optimizer_steps':steps,
                    'criterion':'validation_h200_source_mean_p_ratio_r2_full_40_each','value':best_score})
        if first_eligible is not None:scheduler.step(result['score'] if result['eligible'] else -1e12)
        result['lr_after_scheduler']=optimizer.param_groups[0]['lr']
        validations.append(result);dump(folder/'validation_history.json',validations)
        return result
    if epoch==0 and cursor==0 and not validations:
        response=validate(0)
        history.append({'epoch':0,'optimizer_steps':0,'train_loss':None,
            'val_one_step_by_source':response['one_step_by_source'],'lr':optimizer.param_groups[0]['lr']})
        epoch=1;save(epoch,0)
    while epoch<=P['maximum_epochs'] and not finished:
        if cursor==0:random.shuffle(rows);epoch_loss_sum=0.0
        model.train()
        for start in range(cursor,len(rows),64):
            part=rows[start:start+64]
            batch_started=time.monotonic() if steps==0 else None
            optimizer.zero_grad(set_to_none=True);batch_loss=0.0
            for ms in range(0,len(part),micro):
                block=part[ms:ms+micro]
                loss=(stability_loss(model,train,block,stats,config['horizon'],config['noise_factor'])
                      if config_id in P['configs'] else
                      training_loss(model,train,block,stats,config['mode'],config['horizon']))
                if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite training loss')
                (loss*(len(block)/len(part))).backward()
                batch_loss+=float(loss.detach())*len(block)
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            if not bool(torch.isfinite(grad_norm)):raise ValueError('Nonfinite gradient')
            optimizer.step();steps+=1;epoch_loss_sum+=batch_loss;cursor=start+len(part)
            if steps==1:dump(folder/'first_batch_resource.json',{'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'batch_wall_seconds':time.monotonic()-batch_started,'gradient_norm_before_clip':float(grad_norm),
                'microbatch_graph_windows':micro,'effective_batch_graph_windows':len(part),'horizon':config['horizon']})
            if steps%16==0 or cursor==len(rows):save(epoch,cursor)
        cursor=0
        response=validate(epoch) if epoch%2==0 else None
        history.append({'epoch':epoch,'optimizer_steps':steps,'train_loss':epoch_loss_sum/len(rows),
            'val_one_step_by_source':response['one_step_by_source'] if response else None,
            'lr':optimizer.param_groups[0]['lr']})
        pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
        print('GNN_TUNE',config_id,seed,epoch,steps,best_score,flush=True)
        finished=(first_eligible is not None and epoch%2==0 and epoch-last_improvement>=20) or epoch==P['maximum_epochs']
        save(epoch+1,0)
        if not finished:epoch+=1
    status='completed' if best_score is not None else 'selection_failure'
    dump(folder/'fit_completed.json',{'status':status,'config_id':config_id,'seed':seed,'job_id':os.getenv('PBS_JOBID'),
        'selected_epoch':best_epoch,'selected_validation_score':best_score,'first_eligible_epoch':first_eligible,
        'last_epoch':epoch,'optimizer_steps':steps,'response_checks':len(validations),
        'best_response_sha256':sha(folder/'best_response.pt') if best_score is not None else None,
        'validation_history_sha256':sha(folder/'validation_history.json'),
        'training_history_sha256':sha(folder/'training_history.csv'),
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'segment_wall_seconds':time.monotonic()-started})
    if best_score is None:raise RuntimeError('No eligible response checkpoint')
    dump(folder/'selected_frozen.json',{'status':'frozen_before_transfer','config_id':config_id,'seed':seed,
        'selected_epoch':best_epoch,'selection_validation_h200_mean_r2':best_score,
        'selected_checkpoint_sha256':sha(folder/'best_response.pt'),'protocol_sha256':sha(CODE/'protocol.json'),
        'transfer_used_for_selection':False})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',choices=(*P['configs'],*P['prior_configs'],P['baseline_config']),required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    if args.seed not in (123,456,786):raise ValueError(args.seed)
    fit(args.config,args.seed)

if __name__=='__main__':main()
