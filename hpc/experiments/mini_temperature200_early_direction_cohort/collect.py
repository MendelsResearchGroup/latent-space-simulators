"""Collect direct-edit direction metrics and reuse the frozen ID80/84 targets."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def loaded(out):
    paths=[out/name for name in ('protocol.json','frozen_designs.json','source_manifest.json','selection.json')]
    protocol,frozen,manifest,selection=[json.loads(path.read_text()) for path in paths]
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[3]) or frozen['source_manifest_sha256']!=sha(paths[2]) or manifest['protocol_sha256']!=sha(paths[0]) or manifest['selection_sha256']!=sha(paths[3]) or len(frozen['designs'])!=30:raise ValueError('Frozen direct cohort identity changed')
    for row in manifest['files']:
        if sha(out/manifest['snapshot_root']/row['path'])!=row['sha256']:raise ValueError(f'Frozen source changed: {row["path"]}')
    for entry in protocol['common_inputs'].values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common input changed')
    for n in protocol['new_networks'].values():
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Network input changed {n["network_key"]}')
    batch=json.loads((out/'run_batch.json').read_text());complete=json.loads((out/'run_complete.json').read_text())
    if batch['protocol_sha256']!=sha(paths[0]) or batch['frozen_designs_sha256']!=sha(paths[1]) or batch['source_manifest_sha256']!=sha(paths[2]) or batch['planned_design_ids']!=[d['design_id'] for d in frozen['designs']] or complete['status']!='completed' or complete['designs_run']!=30:raise ValueError('Physical direct batch incomplete')
    return protocol,frozen,manifest

def load_trajectory(out,design,result):
    path=out/'runs'/design['design_id']/'trajectory.npz'
    if sha(path)!=result['trajectory_npz_sha256'] or sha(out/'runs'/design['design_id']/'trajectory.lammpstrj')!=result['trajectory_sha256']:raise ValueError(f'Trajectory hash changed {design["design_id"]}')
    with np.load(path,allow_pickle=False) as source:
        pos=source['positions'].copy();box=source['boxes'].copy();steps=source['steps'].copy();vel=source['velocities']
    if pos.ndim!=3 or pos.shape[0]!=101 or pos.shape[2]!=2 or box.shape!=(101,4) or vel.shape!=pos.shape or not np.array_equal(steps,np.arange(101)*200):raise ValueError('Trajectory shape/cadence changed')
    return pos,box

def direction_label(forward,reverse):
    if forward is None or reverse is None:return None
    if forward>0 and reverse<0:return 'model_aligned'
    if forward<0 and reverse>0:return 'reversed'
    if forward==0 or reverse==0:return 'zero_or_boundary'
    return 'same_sign'

def p_direction_label(forward_delta,reverse_delta):
    if forward_delta is None or reverse_delta is None or not np.isfinite(forward_delta) or not np.isfinite(reverse_delta) or forward_delta==0 or reverse_delta==0:
        return 'zero_or_invalid'
    if forward_delta>0 and reverse_delta<0:return 'forward_increases_reverse_decreases'
    if forward_delta<0 and reverse_delta>0:return 'forward_decreases_reverse_increases'
    if forward_delta>0:return 'both_increase'
    return 'both_decrease'

def response_summary(key,source,network_id,model_seed,thermal_seed,rows,pairs,old_reuse,r2):
    byid={row['design_id']:row for row in rows}
    baseline=next(row for row in rows if row['arm']=='baseline')
    result={'network_key':key,'source':source,'trajectory_id':network_id,'model_seed':model_seed,'thermal_seed':thermal_seed,'reused_frozen_previous_study':old_reuse,'conditions_physical_valid':sum(bool(row['physical_valid']) for row in rows),'conditions_total':5,'path_valid':sum(bool(row['path_metric_valid']) for row in rows),'path_total':5,'ae_reconstruction_p_r2':r2,'baseline_p':baseline.get('p_boundary_fit_80_100'),'amplitudes':{},'failures':[{'design_id':row['design_id'],'failure':row.get('failure') or row.get('path_metric_error')} for row in rows if not row['physical_valid'] or not row['path_metric_valid']]}
    for amplitude in ('small','large'):
        pair=next(pair for pair in pairs if pair['amplitude']==amplitude)
        f=byid[pair['forward_id']];r=byid[pair['reverse_id']]
        pf=f.get('p_boundary_fit_80_100');pr=r.get('p_boundary_fit_80_100');pb=baseline.get('p_boundary_fit_80_100')
        qf=pair.get('q_forward');qr=pair.get('q_reverse')
        dpf=pf-pb if pf is not None and pb is not None else None
        dpr=pr-pb if pr is not None and pb is not None else None
        result['amplitudes'][amplitude]={'pair_valid':bool(pair['pair_valid']),'q_forward':qf,'q_reverse':qr,'q_opposite_signs':bool(qf*qr<0) if qf is not None and qr is not None else None,'q_direction':direction_label(qf,qr),'D':pair.get('D'),'forward_path_cosine':pair.get('forward_path_cosine'),'reverse_path_cosine':pair.get('reverse_path_cosine'),'p_baseline':pb,'p_forward':pf,'p_reverse':pr,'p_delta_forward':dpf,'p_delta_reverse':dpr,'p_opposite_signs':bool(dpf*dpr<0) if dpf is not None and dpr is not None else None,'p_direction':p_direction_label(dpf,dpr),'p_forward_minus_reverse':pf-pr if pf is not None and pr is not None else None}
    return result

def collect_new(out,protocol,key,n,designs,bundle):
    from lss.engineering.early_path_metrics import nonaffine_motion,projection,paired_projection,boundary_p,response_r2
    from lss.engineering.local_path_model import geometry_simulation_from_physical,teacher_forced_positions
    local=out/'networks'/key;root_selection=json.loads((out/'selection.json').read_text())
    identity=next(row for row in root_selection['networks'] if row['network_key']==key)
    for name in ('selection','reference','counterfactual_stage'):
        path=local/(name+'.json' if name=='selection' else name+'.npz')
        if sha(path)!=identity[name+'_sha256']:raise ValueError(f'Frozen {key}/{name} changed')
    selection=json.loads((local/'selection.json').read_text())
    with np.load(local/'reference.npz',allow_pickle=False) as source:reference={name:source[name].copy() for name in source.files}
    posref=reference['positions'];boxref=reference['boxes'];sides={name:reference[f'side_{name}'] for name in ('left','right','top','bottom')}
    R=nonaffine_motion(posref,boxref,posref[0])[1:]
    if len(designs)!=5:raise ValueError(f'Expected five direct conditions {key}')
    byid={d['design_id']:d for d in designs};results={};trajectories={}
    for d in designs:
        did=d['design_id']
        for kind in ('network','script'):
            if sha(out/d[f'{kind}_path'])!=d[f'{kind}_sha256']:raise ValueError(f'Frozen design changed {did}/{kind}')
        path=out/'runs'/did/'result.json';result=json.loads(path.read_text()) if path.exists() else {'design_id':did,'valid':False,'status':'missing','error':'Missing result.json'}
        if result['design_id']!=did:raise ValueError('Result design identity changed')
        results[did]=result
        if result.get('valid'):trajectories[did]=load_trajectory(out,d,result)
    base=next(d for d in designs if d['arm']=='baseline');bid=base['design_id']
    baseline_u=nonaffine_motion(*trajectories[bid],posref[0]) if bid in trajectories else None
    rows=[];motion={}
    for d in designs:
        did=d['design_id'];result=results[did]
        row={'design_id':did,'network_key':key,'trajectory_id':n['trajectory_id'],'source':n['source'],'arm':d['arm'],'amplitude':d['amplitude'],'orientation':d['orientation'],'physical_valid':bool(result.get('valid')),'status':result['status'],'failure':result.get('error'),'frames_valid':result.get('frames_valid',0),'frames_total':result.get('frames_total',101),'frame0_valid':result.get('frame0_valid',False),'geometry_valid':result.get('geometry_valid',False),'axial_box_parity_valid':result.get('axial_box_parity_valid',False),'network_sha256':d['network_sha256'],'script_sha256':d['script_sha256'],'result_sha256':sha(out/'runs'/did/'result.json') if (out/'runs'/did/'result.json').exists() else None,'trajectory_npz_sha256':result.get('trajectory_npz_sha256'),'predicted_signed_latent_projection':d['predicted_signed_latent_projection'],'path_metric_valid':False,'path_metric_error':None}
        if did in trajectories and baseline_u is not None:
            try:
                pos,box=trajectories[did];u=nonaffine_motion(pos,box,posref[0]);motion[did]=u;row.update(projection(R,u[1:]-baseline_u[1:]));row.update(boundary_p(pos,sides));row['path_metric_valid']=True
            except ValueError as error:row['path_metric_error']=str(error)
        elif did in trajectories:row['path_metric_error']='Baseline physical trajectory invalid'
        rows.append(row)
    byrow={row['design_id']:row for row in rows};pairs=[]
    for amplitude in ('small','large'):
        forward=next(d for d in designs if d['amplitude']==amplitude and d['orientation']=='forward')
        reverse=next(d for d in designs if d['amplitude']==amplitude and d['orientation']=='reverse')
        f=byrow[forward['design_id']];r=byrow[reverse['design_id']]
        pair={'network_key':key,'trajectory_id':n['trajectory_id'],'source':n['source'],'amplitude':amplitude,'forward_id':forward['design_id'],'reverse_id':reverse['design_id'],'pair_valid':False,'pair_failure':None,'predicted_finite_latent_pair_effect':(forward['predicted_signed_latent_projection']-reverse['predicted_signed_latent_projection'])/2}
        if f['path_metric_valid'] and r['path_metric_valid']:
            try:
                pair.update(paired_projection(R,motion[forward['design_id']],motion[reverse['design_id']],baseline_u));pair['pair_valid']=True
            except ValueError as error:pair['pair_failure']=str(error)
        else:pair['pair_failure']='Forward/reverse physical or path metric invalid'
        pairs.append(pair)
    springs=selection['original_springs'];kmap={tuple(row['pair']):float(row['old_k']) for row in springs}
    raw=torch.load(n['inputs']['trajectory']['path'],map_location='cpu',weights_only=False)
    templates=list(raw[:101]);recon={}
    for did,(pos,box) in trajectories.items():
        sim=geometry_simulation_from_physical(templates,posref[0],boxref[0],pos,box,kmap,source=n['source'],index=n['trajectory_id'])
        item=teacher_forced_positions(bundle,sim,kmap,list(range(101)))
        recpos=item['reconstructed_physical_positions']
        if recpos.shape!=pos.shape or not np.isfinite(recpos).all():raise ValueError(f'Invalid AE reconstruction {did}')
        recon[did]={'positions':recpos,'latent':item['z']}
        row=byrow[did]
        try:row['ae_reconstructed_p_boundary_fit_80_100']=boundary_p(recpos,sides)['p_boundary_fit_80_100'];row['ae_diagnostic_valid']=True;row['ae_diagnostic_error']=None
        except ValueError as error:row['ae_diagnostic_valid']=False;row['ae_diagnostic_error']=str(error)
    if recon:
        np.savez_compressed(local/'model_reconstructions.npz',design_ids=np.asarray(list(recon)),decoded_positions=np.stack([recon[did]['positions'] for did in recon]),latent_paths=np.stack([recon[did]['latent'] for did in recon]),steps=np.arange(101)*200)
    for row in rows:
        if row['design_id'] not in recon:row.update(ae_diagnostic_valid=False,ae_diagnostic_error='Physical trajectory invalid')
    truth=np.asarray([row.get('p_boundary_fit_80_100',np.nan) for row in rows]);pred=np.asarray([row.get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for row in rows]);r2=response_r2(truth,pred)
    summary=response_summary(key,n['source'],n['trajectory_id'],protocol['model_seed'],n['thermal_seed'],rows,pairs,False,r2)
    summary['original_reference_p']=boundary_p(posref,sides)['p_boundary_fit_80_100']
    return rows,pairs,summary

def collect_reused(protocol):
    from lss.engineering.early_path_metrics import response_r2
    prior=Path(protocol['reuse']['prior_study_root']);expected=protocol['reuse']['sha256']
    for name,value in expected.items():
        if sha(prior/name)!=value:raise ValueError(f'Frozen previous result changed: {name}')
    for item in protocol['reuse']['artifacts']:
        if sha(prior/item['path'])!=item['sha256']:
            raise ValueError(f'Frozen previous design artifact changed: {item["path"]}')
    physical=pd.read_csv(prior/'physical_results.csv');paired=pd.read_csv(prior/'paired_results.csv')
    out=[];pairs=[];summaries=[]
    for i in (80,84):
        ids=[f'early_{i}_baseline']+[f'early_{i}_{amplitude}_{direction}_target_-1' for amplitude in ('small','large') for direction in ('forward','reverse')]
        subset=physical[physical['design_id'].isin(ids)].to_dict('records')
        if len(subset)!=5:raise ValueError(f'Frozen ID{i} target subset incomplete')
        kept=paired[(paired['trajectory_id']==i)&(paired['arm']=='target')].to_dict('records')
        if len(kept)!=2:raise ValueError(f'Frozen ID{i} target pairs incomplete')
        byid={row['design_id']:row for row in subset}
        for row in subset:
            row['network_key']=f'stiffness_low_{i:05d}';row['reused_frozen_previous_study']=True
        for pair in kept:pair['network_key']=f'stiffness_low_{i:05d}';pair['reused_frozen_previous_study']=True
        truth=np.asarray([byid[did].get('p_boundary_fit_80_100',np.nan) for did in ids]);pred=np.asarray([byid[did].get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for did in ids])
        r2=response_r2(truth,pred)
        summary=response_summary(f'stiffness_low_{i:05d}','stiffness_low',i,protocol['model_seed'],904298+i,subset,kept,True,r2)
        out.extend(subset);pairs.extend(kept);summaries.append(summary)
    return out,pairs,summaries

def collect(out):
    torch.set_num_threads(1);protocol,frozen,manifest=loaded(out)
    sys.path.insert(0,str(out/'code_snapshot/src'))
    from lss.engineering.latent_direction import restore_ae
    from lss.engineering.early_path_metrics import response_r2
    bundle=restore_ae(protocol['common_inputs']['model']['path'],dtype=torch.float64)
    rows=[];pairs=[];summaries=[]
    for key,n in protocol['new_networks'].items():
        group=[d for d in frozen['designs'] if d['network_key']==key]
        a,b,c=collect_new(out,protocol,key,n,group,bundle);rows.extend(a);pairs.extend(b);summaries.append(c)
    oldrows,oldpairs,oldsummaries=collect_reused(protocol);rows.extend(oldrows);pairs.extend(oldpairs);summaries.extend(oldsummaries)
    if len(rows)!=40 or len(pairs)!=16 or len(summaries)!=8:raise ValueError('Eight-network report count changed')
    truth=np.asarray([row.get('p_boundary_fit_80_100',np.nan) for row in rows])
    predicted=np.asarray([row.get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for row in rows])
    aggregate_ae_r2=response_r2(truth,predicted)
    pd.DataFrame(rows).to_csv(out/'physical_results.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'paired_results.csv',index=False)
    summary={'study':protocol['study'],'protocol_sha256':sha(out/'protocol.json'),'frozen_designs_sha256':sha(out/'frozen_designs.json'),'source_manifest_sha256':sha(out/'source_manifest.json'),'new_conditions_total':30,'new_conditions_physical_valid':sum(s['conditions_physical_valid'] for s in summaries if not s['reused_frozen_previous_study']),'reused_conditions_total':10,'ae_reconstruction_p_r2_across_40':aggregate_ae_r2,'networks':summaries,'physical_results_sha256':sha(out/'physical_results.csv'),'paired_results_sha256':sha(out/'paired_results.csv'),'claim_boundary':'Eight exposed development originals, one AE model seed and one thermal seed per original; direct direction test, no random ranking claim, no autonomous rollout/readout or held-out reliability.'}
    dump(out/'summary.json',summary);print(json.dumps({'new_conditions_valid':summary['new_conditions_physical_valid'],'new_conditions_total':30,'networks':8,'summary_sha256':sha(out/'summary.json')},indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);args=parser.parse_args();collect(args.output_root.resolve())
