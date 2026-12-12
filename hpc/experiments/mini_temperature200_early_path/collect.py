"""Collect all frozen early-path outcomes, including failures, per original network."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr,spearmanr

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def load_inputs(out):
    paths=[out/name for name in ('protocol.json','frozen_designs.json','source_manifest.json','selection.json','correlation_declaration.json')]
    protocol,frozen,manifest,selection,declaration=[json.loads(p.read_text()) for p in paths]
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[3]) or frozen['source_manifest_sha256']!=sha(paths[2]) or frozen['correlation_declaration_sha256']!=sha(paths[4]) or manifest['protocol_sha256']!=sha(paths[0]) or declaration['protocol_sha256']!=sha(paths[0]):raise ValueError('Frozen early study identity changed')
    if len(frozen['designs'])!=170 or len(set(d['design_id'] for d in frozen['designs']))!=170:raise ValueError('Frozen cohort count changed')
    for entry in manifest['files']:
        if sha(out/manifest['snapshot_root']/entry['path'])!=entry['sha256']:raise ValueError(f'Frozen source changed {entry["path"]}')
    for entry in protocol['common_inputs'].values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common input hash changed')
    for network in protocol['networks'].values():
        for entry in network['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Network input hash changed')
    batch=json.loads((out/'run_batch.json').read_text());complete=json.loads((out/'run_complete.json').read_text())
    if batch['protocol_sha256']!=sha(paths[0]) or batch['frozen_designs_sha256']!=sha(paths[1]) or batch['source_manifest_sha256']!=sha(paths[2]) or batch['planned_design_ids']!=[d['design_id'] for d in frozen['designs']] or complete['status']!='completed' or complete['designs_run']!=170:raise ValueError('Physical batch incomplete or changed')
    return protocol,frozen,manifest

def load_trajectory(out,design,result):
    path=out/'runs'/design['design_id']/'trajectory.npz'
    if sha(path)!=result['trajectory_npz_sha256'] or sha(out/'runs'/design['design_id']/'trajectory.lammpstrj')!=result['trajectory_sha256']:raise ValueError(f'Trajectory hash changed {design["design_id"]}')
    with np.load(path) as saved:
        pos=saved['positions'].copy();box=saved['boxes'].copy();steps=saved['steps'].copy();vel=saved['velocities']
    if pos.ndim!=3 or pos.shape[0]!=101 or pos.shape[2]!=2 or box.shape!=(101,4) or vel.shape!=pos.shape or not np.array_equal(steps,np.arange(101)*200):raise ValueError('Physical trajectory shape/cadence changed')
    return pos,box

def correlation(pairs,subset):
    rows=[r for r in pairs if r['pair_valid'] and (r['arm']=='random' if subset=='random20' else True)]
    x=np.asarray([r['predicted_finite_latent_pair_effect'] for r in rows]);y=np.asarray([r['D'] for r in rows])
    if len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0:
        pearson=float(pearsonr(x,y).statistic);spearman=float(spearmanr(x,y).statistic)
    else:pearson=spearman=None
    return {'subset':subset,'valid':len(rows),'total':20 if subset=='random20' else 21,'pearson_r':pearson,'spearman_rho':spearman,'scope':'descriptive_within_one_original'}

def collect_network(out,protocol,designs,network_id,bundle):
    from lss.engineering.local_path_model import geometry_simulation_from_physical,teacher_forced_positions
    from lss.engineering.early_path_metrics import nonaffine_motion,projection,paired_projection,boundary_p,response_r2
    network=protocol['networks'][str(network_id)];local=out/'networks'/str(network_id)
    selection=json.loads((local/'selection.json').read_text())
    root_selection=json.loads((out/'selection.json').read_text())
    identity=next(row for row in root_selection['networks'] if row['trajectory_id']==network_id)
    for name in ('selection','reference','counterfactual_stage'):
        path=local/(name+'.json' if name=='selection' else name+'.npz')
        if sha(path)!=identity[name+'_sha256']:
            raise ValueError(f'Frozen ID{network_id} {name} hash changed')
    with np.load(local/'reference.npz') as saved:reference={name:saved[name].copy() for name in saved.files}
    if reference['positions'].ndim!=3 or reference['positions'].shape[0]!=101 or reference['boxes'].shape!=(101,4) or not np.array_equal(reference['steps'],np.arange(101)*200):raise ValueError('Frozen reference changed')
    sides={name:reference[f'side_{name}'] for name in ('left','right','top','bottom')}
    original_u=nonaffine_motion(reference['positions'],reference['boxes'],reference['positions'][0]);R=original_u[1:]
    if len(designs)!=85:raise ValueError('Per-network design count changed')
    results={};trajectories={}
    for d in designs:
        did=d['design_id']
        for kind in ('network','script'):
            if sha(out/d[f'{kind}_path'])!=d[f'{kind}_sha256']:raise ValueError(f'Frozen physical input changed {did}/{kind}')
        path=out/'runs'/did/'result.json'
        result=json.loads(path.read_text()) if path.exists() else {'design_id':did,'status':'failed','valid':False,'error':'Missing result.json'}
        if result['design_id']!=did:raise ValueError('Physical result identity changed')
        results[did]=result
        if result.get('valid'):trajectories[did]=load_trajectory(out,d,result)
    base=next(d for d in designs if d['arm']=='baseline');bid=base['design_id']
    if bid not in trajectories:raise ValueError(f'ID{network_id} baseline invalid; paired scoring unavailable')
    basepos,basebox=trajectories[bid];baseline_u=nonaffine_motion(basepos,basebox,reference['positions'][0]);baseline_p=boundary_p(basepos,sides)['p_boundary_fit_80_100']
    rows=[];motion={}
    for d in designs:
        did=d['design_id'];r=results[did]
        row={'design_id':did,'trajectory_id':network_id,'source':'stiffness_low','arm':d['arm'],'amplitude':d['amplitude'],'orientation':d['orientation'],'trial':d['trial'],'physical_valid':bool(r.get('valid')),'status':r['status'],'failure':r.get('error'),'frames_valid':r.get('frames_valid',0),'frames_total':r.get('frames_total',101),'frame0_valid':r.get('frame0_valid',False),'frame0_position_max_abs':r.get('frame0_position_max_abs'),'frame0_velocity_max_abs':r.get('frame0_velocity_max_abs'),'frame0_box_max_abs':r.get('frame0_box_max_abs'),'geometry_valid':r.get('geometry_valid',False),'geometry_first_failure':r.get('geometry_first_failure'),'axial_box_parity_valid':r.get('axial_box_parity_valid',False),'axial_box_max_abs':r.get('axial_box_max_abs'),'network_sha256':d['network_sha256'],'script_sha256':d['script_sha256'],'result_sha256':sha(out/'runs'/did/'result.json') if (out/'runs'/did/'result.json').exists() else None,'trajectory_npz_sha256':r.get('trajectory_npz_sha256'),'predicted_signed_latent_projection':d['predicted_signed_latent_projection'],'path_metric_valid':False,'path_metric_error':None}
        if did in trajectories:
            try:
                pos,box=trajectories[did];u=nonaffine_motion(pos,box,reference['positions'][0]);motion[did]=u
                row.update(projection(R,u[1:]-baseline_u[1:]));row.update(boundary_p(pos,sides));row['path_metric_valid']=True
            except ValueError as error:row['path_metric_error']=str(error)
        rows.append(row)
    byrow={r['design_id']:r for r in rows};pairs=[]
    for amplitude in ('small','large'):
        for arm in ('target','random'):
            trials=[-1] if arm=='target' else range(20)
            for trial in trials:
                selected=[d for d in designs if d['amplitude']==amplitude and d['arm']==arm and d['trial']==trial]
                if len(selected)!=2 or {d['orientation'] for d in selected}!={'forward','reverse'}:raise ValueError('Frozen pair matrix changed')
                forward=next(d for d in selected if d['orientation']=='forward');reverse=next(d for d in selected if d['orientation']=='reverse')
                f=byrow[forward['design_id']];r=byrow[reverse['design_id']]
                pair={'trajectory_id':network_id,'source':'stiffness_low','amplitude':amplitude,'arm':arm,'trial':trial,'forward_id':forward['design_id'],'reverse_id':reverse['design_id'],'pair_valid':False,'pair_failure':None,'predicted_finite_latent_pair_effect':(forward['predicted_signed_latent_projection']-reverse['predicted_signed_latent_projection'])/2}
                if f['path_metric_valid'] and r['path_metric_valid']:
                    try:
                        pair.update(paired_projection(R,motion[forward['design_id']],motion[reverse['design_id']],baseline_u))
                        pf=f['p_boundary_fit_80_100'];pr=r['p_boundary_fit_80_100'];pair.update(p_forward=pf,p_reverse=pr,p_baseline=baseline_p,p_pair_half_difference=(pf-pr)/2,p_pair_abs_half_difference=abs((pf-pr)/2),pair_valid=True)
                    except ValueError as error:pair['pair_failure']=str(error)
                else:pair['pair_failure']='Forward or reverse physical/path metric invalid'
                pairs.append(pair)
    # Geometry-only AE reconstruction uses each observed physical frame and original K.
    springs=selection['original_springs'];kmap={tuple(row['pair']):float(row['old_k']) for row in springs}
    source=torch.load(network['inputs']['trajectory']['path'],map_location='cpu',weights_only=False)
    templates=list(source[:101])
    if len(templates)!=101 or len(kmap)!=len(springs):raise ValueError('Original AE template/spring mapping changed')
    recon={};diagnostics={}
    for did,(pos,box) in trajectories.items():
        sim=geometry_simulation_from_physical(templates,reference['positions'][0],reference['boxes'][0],pos,box,kmap,source='stiffness_low',index=network_id)
        decoded=teacher_forced_positions(bundle,sim,kmap,list(range(101)))
        recpos=decoded['reconstructed_physical_positions']
        if recpos.shape!=pos.shape or not np.isfinite(recpos).all():raise ValueError(f'AE reconstruction invalid {did}')
        diagnostic={'ae_diagnostic_valid':False,'ae_diagnostic_error':None,'ae_latent_frame0':decoded['z'][0].tolist(),'ae_latent_frame100':decoded['z'][-1].tolist()}
        try:
            p=boundary_p(recpos,sides);diagnostic.update(ae_reconstructed_p_boundary_fit_80_100=p['p_boundary_fit_80_100'])
            u=nonaffine_motion(recpos,box,recpos[0]);diagnostic.update(ae_geometry_path_cosine=projection(R,u[1:])['path_cosine'],ae_geometry_rms_motion=float(np.sqrt(np.mean(np.sum(np.square(u[1:]),axis=-1)))),ae_diagnostic_valid=True)
        except ValueError as error:diagnostic['ae_diagnostic_error']=str(error)
        recon[did]={'positions':recpos,'latent':decoded['z']};diagnostics[did]=diagnostic
    if bid not in recon:
        raise ValueError('Baseline AE reconstruction missing')
    baseline_rec=recon[bid]
    baseline_rec_u=nonaffine_motion(baseline_rec['positions'],trajectories[bid][1],baseline_rec['positions'][0])
    unit=np.asarray(selection['unit_tangent'],dtype=float)
    if unit.shape!=(2,) or not np.isclose(np.linalg.norm(unit),1.0,rtol=1e-5,atol=1e-7):
        raise ValueError('Frozen latent direction invalid')
    for did,item in recon.items():
        diagnostic=diagnostics[did]
        diagnostic['ae_encoded_path_progress_mean']=float(np.mean((item['latent'][1:]-baseline_rec['latent'][1:])@unit))
        if diagnostic['ae_diagnostic_valid']:
            try:
                u=nonaffine_motion(item['positions'],trajectories[did][1],baseline_rec['positions'][0])
                diagnostic['ae_geometry_q']=projection(R,u[1:]-baseline_rec_u[1:])['q']
            except ValueError as error:
                diagnostic['ae_diagnostic_valid']=False
                diagnostic['ae_diagnostic_error']=str(error)
    np.savez_compressed(local/'model_reconstructions.npz',design_ids=np.asarray(list(recon)),decoded_positions=np.stack([recon[did]['positions'] for did in recon]),latent_paths=np.stack([recon[did]['latent'] for did in recon]),steps=np.arange(101)*200)
    for row in rows:row.update(diagnostics.get(row['design_id'],{'ae_diagnostic_valid':False,'ae_diagnostic_error':'Physical trajectory invalid'}))
    truthful=np.asarray([row.get('p_boundary_fit_80_100',np.nan) for row in rows]);predicted=np.asarray([row.get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for row in rows]);r2=response_r2(truthful,predicted)
    summaries={}
    for amplitude in ('small','large'):
        group=[p for p in pairs if p['amplitude']==amplitude];target=next(p for p in group if p['arm']=='target');randoms=[p for p in group if p['arm']=='random'];valid=[p for p in randoms if p['pair_valid']]
        all_valid=len(valid)==20 and target['pair_valid'] and sum(bool(r['physical_valid'] and r['path_metric_valid']) for r in rows)==85
        path_success=bool(all_valid and target['q_forward']>0>target['q_reverse'] and target['D']>max(abs(p['D']) for p in valid)) if all_valid else False
        summaries[amplitude]={'path_success':path_success,'all_85_physical_path_valid':sum(bool(r['physical_valid'] and r['path_metric_valid']) for r in rows)==85,'target_pair':target,'random_path_pairs_valid':len(valid),'random_path_pairs_total':20,'random_abs_D_max':max((abs(p['D']) for p in valid),default=None),'random_path_abs_exceed_target':sum(abs(p['D'])>=target['D'] for p in valid) if target['pair_valid'] else None,'randomization_rank_tail':(1+sum(abs(p['D'])>=target['D'] for p in valid))/21 if all_valid else None,'random_p_pairs_valid':sum('p_pair_abs_half_difference' in p for p in randoms),'random_p_pairs_total':20,'random_abs_p_exceed_target':sum(p['p_pair_abs_half_difference']>=target['p_pair_abs_half_difference'] for p in randoms if 'p_pair_abs_half_difference' in p) if target['pair_valid'] else None,'random_abs_p_median':float(np.median([p['p_pair_abs_half_difference'] for p in randoms if 'p_pair_abs_half_difference' in p])) if valid else None,'correlations':{'random20':correlation(group,'random20'),'all21':correlation(group,'all21')}}
    summary={'trajectory_id':network_id,'source':'stiffness_low','model_seed':protocol['model_seed'],'thermal_seed':network['thermal_seed'],'conditions_valid':sum(bool(r['physical_valid']) for r in rows),'conditions_total':85,'path_valid':sum(bool(r['path_metric_valid']) for r in rows),'path_total':85,'ae_reconstruction_p_r2':r2,'baseline_p':baseline_p,'original_reference_p':boundary_p(reference['positions'],sides)['p_boundary_fit_80_100'],'amplitudes':summaries,'no_autonomous_prediction':True,'failures':[{'design_id':r['design_id'],'error':r['failure'] or r['path_metric_error']} for r in rows if not r['physical_valid'] or not r['path_metric_valid']]}
    return rows,pairs,summary

def collect(out):
    torch.set_num_threads(1)
    protocol,frozen,manifest=load_inputs(out)
    sys.path.insert(0,str(out/'code_snapshot/src'))
    from lss.engineering.latent_direction import restore_ae
    bundle=restore_ae(protocol['common_inputs']['model']['path'],dtype=torch.float64)
    rows=[];pairs=[];networks=[]
    for i in (80,84):
        local_designs=[d for d in frozen['designs'] if d['trajectory_id']==i]
        r,p,s=collect_network(out,protocol,local_designs,i,bundle);rows.extend(r);pairs.extend(p);networks.append(s)
    if len(rows)!=170 or len(pairs)!=84:raise ValueError('Collected cohort count changed')
    pd.DataFrame(rows).to_csv(out/'physical_results.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'paired_results.csv',index=False)
    summary={'study':protocol['study'],'protocol_sha256':sha(out/'protocol.json'),'frozen_designs_sha256':sha(out/'frozen_designs.json'),'source_manifest_sha256':sha(out/'source_manifest.json'),'run_batch_sha256':sha(out/'run_batch.json'),'run_complete_sha256':sha(out/'run_complete.json'),'job_id':json.loads((out/'run_complete.json').read_text())['job_id'],'conditions_total':170,'conditions_physical_valid':sum(s['conditions_valid'] for s in networks),'networks':networks,'physical_results_sha256':sha(out/'physical_results.csv'),'paired_results_sha256':sha(out/'paired_results.csv'),'claim_boundary':'One frozen AE model seed, one thermal seed per exposed development original; geometry-only reconstruction, no autonomous prediction/readout or held-out engineering reliability.'}
    dump(out/'summary.json',summary);print(json.dumps({'conditions_physical_valid':summary['conditions_physical_valid'],'conditions_total':170,'summary_sha256':sha(out/'summary.json')},indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);args=parser.parse_args();collect(args.output_root.resolve())
