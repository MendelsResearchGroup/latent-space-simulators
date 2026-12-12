"""Collect all frozen unfiltered designs and teacher-forced AE response scores."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def load(out):
    paths=[out/name for name in ('protocol.json','selection.json','source_manifest.json','frozen_designs.json')]
    protocol,selection,manifest,frozen=[json.loads(path.read_text()) for path in paths]
    if frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[1]) or frozen['source_manifest_sha256']!=sha(paths[2]) or manifest['protocol_sha256']!=sha(paths[0]) or len(frozen['designs'])!=89 or len(frozen['logical_conditions'])!=96:raise ValueError('Frozen unfiltered identity changed')
    for item in manifest['files']:
        if sha(out/manifest['snapshot_root']/item['path'])!=item['sha256']:raise ValueError(f'Frozen source changed {item["path"]}')
    for entry in list(protocol['common_inputs'].values())+list(protocol['dependencies'].values()):
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common/dependency changed')
    for n in protocol['networks'].values():
        for key in ('prior_protocol','prior_selection','prior_reference','prior_physical_results','prior_summary'):
            if sha(n[key]['path'])!=n[key]['sha256']:raise ValueError(f'Prior source changed {key}')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Original source changed')
        for item in [n['baseline'],*n['filtered_forward'].values(),*n.get('prior_reverse_reuse',{}).values()]:
            for entry in item['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError('Reused physical outcome changed')
    batch=json.loads((out/'run_batch.json').read_text());complete=json.loads((out/'run_complete.json').read_text())
    planned=[row['design_id'] for row in frozen['designs'] if row['reused_prior'] is None]
    if batch['protocol_sha256']!=sha(paths[0]) or batch['selection_sha256']!=sha(paths[1]) or batch['source_manifest_sha256']!=sha(paths[2]) or batch['frozen_designs_sha256']!=sha(paths[3]) or batch['planned_design_ids']!=planned or complete['status']!='completed' or complete['designs_run']!=85:raise ValueError('Physical batch incomplete or changed')
    return protocol,frozen,batch,complete

def read_positions(path,expected_hash,node_count):
    if sha(path)!=expected_hash:raise ValueError(f'Physical trajectory hash changed {path}')
    with np.load(path,allow_pickle=False) as source:
        pos=source['positions'].copy();vel=source['velocities'].copy();box=source['boxes'].copy();steps=source['steps'].copy()
    if pos.shape!=(101,node_count,2) or vel.shape!=pos.shape or box.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):raise ValueError(f'Physical trajectory shape/cadence changed {path}')
    return pos,box

def collect(out):
    torch.set_num_threads(1);protocol,frozen,batch,complete=load(out)
    sys.path.insert(0,str(out/'code_snapshot/src'))
    from lss.engineering.early_path_metrics import nonaffine_motion,projection,boundary_p,response_r2
    from lss.engineering.latent_direction import restore_ae
    from lss.engineering.local_path_model import geometry_simulation_from_physical,teacher_forced_positions
    bundle=restore_ae(protocol['common_inputs']['model']['path'],dtype=torch.float64)
    bydesign={d['design_id']:d for d in frozen['designs']};results={};baseline_rows=[];comparators=[];per_network=[];decoded=[]
    for key,n in protocol['networks'].items():
        i=int(key);local=out/'networks'/key;selection=json.loads((local/'selection.json').read_text())
        with np.load(n['prior_reference']['path'],allow_pickle=False) as source:reference={name:source[name].copy() for name in source.files}
        posref=reference['positions'];boxref=reference['boxes'];sides={name:reference[f'side_{name}'] for name in ('left','right','top','bottom')}
        node_count=posref.shape[1]
        if posref.shape!=(101,node_count,2) or boxref.shape!=(101,4):raise ValueError('Original reference shape changed')
        R=nonaffine_motion(posref,boxref,posref[0])[1:]
        prior_rows=pd.read_csv(n['prior_physical_results']['path']).set_index('design_id')
        base_item=n['baseline'];bid=base_item['design_id'];base_result=json.loads(Path(base_item['artifacts']['result.json']['path']).read_text())
        if not base_result['valid']:raise ValueError(f'Previously frozen baseline invalid {bid}')
        base_pos,base_box=read_positions(base_item['artifacts']['trajectory.npz']['path'],base_item['artifacts']['trajectory.npz']['sha256'],node_count)
        base_u=nonaffine_motion(base_pos,base_box,posref[0]);base_p=boundary_p(base_pos,sides)['p_boundary_fit_80_100']
        baseline_decoded=float(prior_rows.loc[bid,'ae_reconstructed_p_boundary_fit_80_100'])
        baseline_row={'design_id':bid,'trajectory_id':i,'source':'stiffness_low','arm':'baseline_reused','top_count':0,'amplitude':'baseline','orientation':'baseline','physical_valid':True,'status':'reused','failure':None,'frames_valid':101,'frames_total':101,'geometry_valid':True,'path_metric_valid':True,'q':0.0,'path_cosine':None,'p_boundary_fit_80_100':base_p,'p_delta_from_baseline':0.0,'ae_reconstructed_p_boundary_fit_80_100':baseline_decoded,'ae_diagnostic_valid':np.isfinite(baseline_decoded),'reused_prior_design_id':bid,'result_sha256':base_item['artifacts']['result.json']['sha256'],'trajectory_npz_sha256':base_item['artifacts']['trajectory.npz']['sha256']}
        baseline_rows.append(baseline_row)
        for amplitude,info in n['filtered_forward'].items():
            row=prior_rows.loc[info['design_id']]
            comparators.append({'trajectory_id':i,'source':'stiffness_low','amplitude':amplitude,'prior_filtered_design_id':info['design_id'],'p_boundary_fit_80_100':float(row['p_boundary_fit_80_100']),'p_delta_from_baseline':float(row['p_boundary_fit_80_100']-base_p),'q':float(row['q']),'path_cosine':float(row['path_cosine']),'result_sha256':info['artifacts']['result.json']['sha256'],'trajectory_npz_sha256':info['artifacts']['trajectory.npz']['sha256']})
        old_selection=json.loads(Path(n['prior_selection']['path']).read_text());springs=old_selection['original_springs'];kmap={tuple(row['pair']):float(row['old_k']) for row in springs}
        source=torch.load(n['inputs']['trajectory']['path'],map_location='cpu',weights_only=False);templates=list(source[:101])
        if len(templates)!=101 or len(kmap)!=len(springs):raise ValueError('Original AE template/springs changed')
        local_rows=[];recon_ids=[];recon_positions=[];recon_latents=[]
        for design in [row for row in frozen['designs'] if row['trajectory_id']==i]:
            did=design['design_id'];reused=design['reused_prior']
            if reused:
                prior_id=reused['prior_design_id'];result=json.loads(Path(reused['artifacts']['result.json']['path']).read_text());trajectory_path=Path(reused['artifacts']['trajectory.npz']['path']);trajectory_hash=reused['artifacts']['trajectory.npz']['sha256'];result_hash=reused['artifacts']['result.json']['sha256']
            else:
                result_path=out/'runs'/did/'result.json';result=json.loads(result_path.read_text()) if result_path.exists() else {'design_id':did,'valid':False,'status':'missing','error':'Missing result.json'}
                trajectory_path=out/'runs'/did/'trajectory.npz';trajectory_hash=result.get('trajectory_npz_sha256');result_hash=sha(result_path) if result_path.exists() else None;prior_id=None
            if result['design_id']!=(prior_id or did):raise ValueError(f'Physical result identity changed {did}')
            row={'design_id':did,'trajectory_id':i,'source':'stiffness_low','arm':design['arm'],'top_count':design['top_count'],'amplitude':design['amplitude'],'orientation':design['orientation'],'physical_valid':bool(result.get('valid')),'status':result['status'],'failure':result.get('error'),'frames_valid':result.get('frames_valid',0),'frames_total':result.get('frames_total',101),'geometry_valid':result.get('geometry_valid',False),'frame0_valid':result.get('frame0_valid',False),'axial_box_parity_valid':result.get('axial_box_parity_valid',False),'path_metric_valid':False,'path_metric_error':None,'predicted_finite_latent_projection':design['predicted_finite_latent_projection'],'total_absolute_delta_k':design['total_absolute_delta_k'],'capped_edge_count':design['capped_edge_count'],'reused_prior_design_id':prior_id,'result_sha256':result_hash,'trajectory_npz_sha256':trajectory_hash,'script_sha256':design['script_sha256'],'network_sha256':design['network_sha256'],'ae_diagnostic_valid':False,'ae_diagnostic_error':None}
            if result.get('valid'):
                try:
                    pos,box=read_positions(trajectory_path,trajectory_hash,node_count)
                    u=nonaffine_motion(pos,box,posref[0]);row.update(projection(R,u[1:]-base_u[1:]));p=boundary_p(pos,sides)['p_boundary_fit_80_100'];row.update(p_boundary_fit_80_100=p,p_delta_from_baseline=p-base_p,path_metric_valid=True)
                    if reused:
                        value=float(prior_rows.loc[prior_id,'ae_reconstructed_p_boundary_fit_80_100']);row['ae_reconstructed_p_boundary_fit_80_100']=value;row['ae_diagnostic_valid']=np.isfinite(value)
                    else:
                        sim=geometry_simulation_from_physical(templates,posref[0],boxref[0],pos,box,kmap,source='stiffness_low',index=i)
                        item=teacher_forced_positions(bundle,sim,kmap,list(range(101)));recpos=item['reconstructed_physical_positions']
                        if recpos.shape!=pos.shape or not np.isfinite(recpos).all():raise ValueError('Invalid AE decoded geometry')
                        row['ae_reconstructed_p_boundary_fit_80_100']=boundary_p(recpos,sides)['p_boundary_fit_80_100'];row['ae_diagnostic_valid']=True
                        recon_ids.append(did);recon_positions.append(recpos);recon_latents.append(item['z'])
                except ValueError as error:
                    row['path_metric_error']=str(error)
                    if row['path_metric_valid']:row['ae_diagnostic_error']=str(error)
            local_rows.append(row);results[did]=row
        if recon_ids:
            np.savez_compressed(local/'model_reconstructions.npz',design_ids=np.asarray(recon_ids),decoded_positions=np.stack(recon_positions),latent_paths=np.stack(recon_latents),steps=np.arange(101)*200)
        all_rows=[baseline_row,*local_rows]
        truth=np.asarray([row.get('p_boundary_fit_80_100',np.nan) for row in all_rows],dtype=float);pred=np.asarray([row.get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for row in all_rows],dtype=float)
        r2=response_r2(truth,pred)
        per_network.append({'trajectory_id':i,'source':'stiffness_low','model_seed':protocol['model_seed'],'thermal_seed':n['thermal_seed'],'unique_designs_valid':sum(bool(row['physical_valid']) for row in local_rows),'unique_designs_total':len(local_rows),'baseline_valid':1,'baseline_total':1,'path_valid':sum(bool(row['path_metric_valid']) for row in local_rows),'path_total':len(local_rows),'ae_reconstruction_p_r2':r2,'baseline_p':base_p,'failures':[{'design_id':row['design_id'],'failure':row['failure'] or row['path_metric_error'] or row['ae_diagnostic_error']} for row in local_rows if not row['physical_valid'] or not row['path_metric_valid'] or not row['ae_diagnostic_valid']]})
    unique_rows=[results[d['design_id']] for d in frozen['designs']]
    logical_rows=[]
    for condition in frozen['logical_conditions']:
        source=results[condition['design_id']]
        logical_rows.append({'logical_condition_id':condition['logical_condition_id'],'design_id':condition['design_id'],'trajectory_id':condition['trajectory_id'],'arm':condition['arm'],'top_count':condition['top_count'],'amplitude':condition['amplitude'],'orientation':condition['orientation'],'physical_valid':source['physical_valid'],'path_metric_valid':source['path_metric_valid'],'p_boundary_fit_80_100':source.get('p_boundary_fit_80_100'),'p_delta_from_baseline':source.get('p_delta_from_baseline'),'q':source.get('q'),'path_cosine':source.get('path_cosine'),'failure':source['failure'] or source['path_metric_error']})
    pd.DataFrame([*baseline_rows,*unique_rows]).to_csv(out/'physical_results.csv',index=False)
    pd.DataFrame(logical_rows).to_csv(out/'logical_results.csv',index=False)
    pd.DataFrame(comparators).to_csv(out/'filtered_forward_comparators.csv',index=False)
    all_unique=[*baseline_rows,*unique_rows]
    pooled=response_r2(np.asarray([row.get('p_boundary_fit_80_100',np.nan) for row in all_unique],dtype=float),np.asarray([row.get('ae_reconstructed_p_boundary_fit_80_100',np.nan) for row in all_unique],dtype=float))
    counts={}
    bylogical={(row['trajectory_id'],row['arm'],row['top_count'],row['amplitude'],row['orientation']):row for row in logical_rows}
    for count in (4,8):
        counts[str(count)]={}
        for amplitude in ('small','large'):
            a=[];bf=[];br=[]
            for i in (80,81,82,84,90,94,95,96):
                a.append(bylogical[(i,'A_full_forward',count,amplitude,'forward')]);bf.append(bylogical[(i,'B_symmetric',count,amplitude,'forward')]);br.append(bylogical[(i,'B_symmetric',count,amplitude,'reverse')])
            valid=[(x,y,z) for x,y,z in zip(a,bf,br) if x['path_metric_valid'] and y['path_metric_valid'] and z['path_metric_valid']]
            counts[str(count)][amplitude]={'originals_valid_all_arms':len(valid),'originals_total':8,'A_forward_p_increase':sum(x['p_delta_from_baseline']>0 for x,y,z in valid),'B_forward_p_increase':sum(y['p_delta_from_baseline']>0 for x,y,z in valid),'B_reverse_p_decrease':sum(z['p_delta_from_baseline']<0 for x,y,z in valid),'B_p_straddles_baseline':sum(y['p_delta_from_baseline']*z['p_delta_from_baseline']<0 for x,y,z in valid),'B_q_opposite_signs':sum(y['q']*z['q']<0 for x,y,z in valid),'B_q_intended_orientation':sum(y['q']>0>z['q'] for x,y,z in valid),'B_q_reversed_orientation':sum(y['q']<0<z['q'] for x,y,z in valid)}
    summary={'study':protocol['study'],'protocol_sha256':sha(out/'protocol.json'),'frozen_designs_sha256':sha(out/'frozen_designs.json'),'source_manifest_sha256':sha(out/'source_manifest.json'),'job_id':complete['job_id'],'new_designs_physical_valid':complete['designs_valid'],'new_designs_total':85,'reused_designs_total':4,'reused_baselines_total':8,'logical_conditions_total':96,'unique_designs_total':89,'direction_counts':counts,'networks':per_network,'ae_reconstruction_p_r2_pooled_unique_97':pooled,'physical_results_sha256':sha(out/'physical_results.csv'),'logical_results_sha256':sha(out/'logical_results.csv'),'filtered_forward_comparators_sha256':sha(out/'filtered_forward_comparators.csv'),'claim_boundary':'One frozen AE seed and one thermal seed per exposed development original. Geometry-only AE reconstruction; no autonomous rollout/readout, random-control ranking or held-out engineering reliability.'}
    dump(out/'summary.json',summary);print(json.dumps({'new_valid':complete['designs_valid'],'new_total':85,'pooled_ae_r2':pooled,'summary_sha256':sha(out/'summary.json')},indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);args=parser.parse_args();collect(args.output_root.resolve())
