"""Freeze direct frame-zero AE edits for six explicitly declared originals."""
from __future__ import annotations
import importlib.util, json, hashlib, shutil, sys, time, resource
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'notebooks/results/mini_temperature200_early_direction_cohort'
PRIOR=ROOT/'notebooks/results/mini_temperature200_early_path'
PRIOR_SOURCE=PRIOR/'code_snapshot/prepare.py'
PRIOR_MODEL=PRIOR/'code_snapshot/src/lss/engineering/local_path_model.py'
PRIOR_SRC=PRIOR/'code_snapshot/src'
sys.path.insert(0,str(PRIOR_SRC))
spec=importlib.util.spec_from_file_location('frozen_prior_early_prepare',ROOT/'hpc/experiments/mini_temperature200_early_path/prepare.py')
prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
from lss.dynamics.training import decode_latent_positions,encode_frame_latent
from lss.engineering.latent_direction import encode_with_k,grouped_springs,restore_ae

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def assert_protocol(protocol):
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or protocol['stage_frame']!=0 or protocol['tangent_frame']!=100 or protocol['end_frame']!=100 or protocol['physics']['unique_conditions_total']!=30 or len(protocol['new_networks'])!=6:
        raise ValueError('Direction cohort declaration changed')
    if sha(PRIOR_SOURCE)!=protocol['dependencies']['prior_prepare_sha256'] or sha(PRIOR_MODEL)!=protocol['dependencies']['prior_model_sha256'] or sha(ROOT/'hpc/experiments/mini_temperature200_early_path/prepare.py')!=sha(PRIOR_SOURCE):
        raise ValueError('Frozen prior preparation dependency changed')
    if protocol['selection']['edge_count']!=4 or protocol['selection']['eligibility_fraction']!=.25 or protocol['selection']['amplitude_median_fractions']!={'small':.02,'large':.10}:
        raise ValueError('Selection declaration changed')
    if sorted(protocol['new_networks'])!=sorted(set(protocol['new_networks'])):
        raise ValueError('Duplicate network keys')
    if sha(protocol['cohort_selection']['path'])!=protocol['cohort_selection']['sha256']:
        raise ValueError('Predeclared cohort selection changed')
    if protocol['cohort_selection']['sha256']!=sha(OUT/'cohort_selection.json'):
        raise ValueError('Wrong cohort selection artifact')
    prior_root=Path(protocol['reuse']['prior_study_root'])
    if prior_root.resolve()!=PRIOR.resolve():
        raise ValueError('Wrong frozen prior-study reuse root')
    for name,value in protocol['reuse']['sha256'].items():
        if sha(prior_root/name)!=value:
            raise ValueError(f'Frozen prior result changed: {name}')
    for item in protocol['reuse']['artifacts']:
        if sha(prior_root/item['path'])!=item['sha256']:
            raise ValueError(f'Frozen prior design artifact changed: {item["path"]}')
    for entry in protocol['common_inputs'].values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Common declared input changed {entry["path"]}')
    for key,n in protocol['new_networks'].items():
        if key!=n['network_key'] or not key.replace('_','').isalnum() or n['source'] not in protocol['allowed_sources']:
            raise ValueError(f'Network identity invalid {key}')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared network input changed {key}/{entry["path"]}')
        if sorted(n['side_ids'])!=['bottom','left','right','top'] or any(not n['side_ids'][k] for k in n['side_ids']):
            raise ValueError(f'Declared side IDs invalid {key}')
        original=Path(n['inputs']['original_script']['path']).read_text()
        token=str(n['thermal_seed'])
        if original.count(token)<2 or original.count('run 20000\n')!=1 or original.count('run 299800\n')!=1:
            raise ValueError(f'Original thermal/loading script changed {key}')

def prepare_one(key,n,protocol,bundle32,bundle64):
    local=OUT/'networks'/key;local.mkdir(parents=True)
    inputs=n['inputs'];path=lambda name:Path(inputs[name]['path'])
    lines=path('original_network').read_text().splitlines(keepends=True)
    coeff,bonds=prior.parser.parse_lammps_data(lines);pairs=sorted(bonds)
    k=np.asarray([coeff[bonds[p]][1] for p in pairs],dtype=np.float64)
    rest=np.asarray([coeff[bonds[p]][2] for p in pairs],dtype=np.float64)
    if len(pairs)<8 or np.any(k<=0) or np.any(rest<=0):raise ValueError(f'Invalid spring inventory {key}')
    with np.load(path('physical_reference'),allow_pickle=False) as source:
        positions=source['positions'][:101].copy();boxes=source['boxes'][:101].copy();steps=source['steps'][:101].copy()
    if positions.ndim!=3 or positions.shape[0]!=101 or positions.shape[2]!=2 or boxes.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):raise ValueError(f'Reference cadence/shape changed {key}')
    raw=list(torch.load(path('trajectory'),map_location='cpu',weights_only=False))[:101]
    if len(raw)!=101 or raw[0].x.shape[0]!=positions.shape[1]:raise ValueError(f'Template shape changed {key}')
    side={name:np.asarray(n['side_ids'][name],dtype=np.int64) for name in ('left','right','top','bottom')}
    if any(np.any(a<0) or np.any(a>=positions.shape[1]) for a in side.values()):raise ValueError(f'Original side ID outside network {key}')
    kmap={pair:float(k[j]) for j,pair in enumerate(pairs)}
    sim=prior.geometry_simulation_from_physical(raw,positions[0],boxes[0],positions,boxes,kmap,source=n['source'],index=n['trajectory_id'])
    group_pairs,group_index,graph_k=grouped_springs(sim)
    if group_pairs!=pairs:raise ValueError('Spring ordering changed')
    parity={}
    for frame in (0,100):
        canonical=encode_frame_latent(bundle32['ae'],sim,frame,pos_dim=2,node_feature_mode=bundle32['params']['node_feature_mode'],normalizers=bundle32['normalizers'],device='cpu').detach()
        direct=encode_with_k(bundle32,sim,frame=frame,group_index=group_index,physical_k=graph_k).detach()
        parity[str(frame)]=float(torch.max(torch.abs(canonical-direct)))
        if parity[str(frame)]>1e-5:raise ValueError(f'Encoder parity failed {key}/{frame}')
    tangent=prior.path_stiffness_derivative(bundle64,sim,kmap,stage_frame=0,tangent_frame=100)
    z0=tangent['z_stage'];u=tangent['unit_tangent'];median=float(np.median(k[k>0]));threshold=.25*median
    deltas={label:median*fraction for label,fraction in protocol['selection']['amplitude_median_fractions'].items()}
    eligible=[j for j,value in enumerate(k) if value>=threshold]
    if len(eligible)<8 or any(k[j]-deltas['large']<=0 for j in eligible):raise ValueError(f'Invalid eligible K pool {key}')
    gradient=tangent['projection_gradient_dk'].numpy()
    top=sorted(eligible,key=lambda j:(-abs(float(gradient[j])),pairs[j]))[:4]
    if any(gradient[j]==0 for j in top):raise ValueError(f'Undefined edit sign {key}')
    sign={j:1 if gradient[j]>0 else -1 for j in top}
    checks=prior.finite_checks(bundle64,sim,tangent,eligible,top,median)
    recon=prior.teacher_forced_positions(bundle64,sim,kmap,list(range(101)))
    if np.max(np.abs(recon['z'][0]-z0.numpy()))>1e-10:raise ValueError('Original latent path parity failed')
    np.savez_compressed(local/'reference.npz',positions=positions,boxes=boxes,steps=steps,**{f'side_{name}':arr for name,arr in side.items()},z_original=recon['z'],ae_reconstruction_positions=recon['reconstructed_physical_positions'])
    choices=[('baseline','baseline','baseline',[])]
    for amplitude in ('small','large'):
        for orientation in ('forward','reverse'):choices.append(('target',amplitude,orientation,top))
    rows=[];predictions={};zs=[];shifts=[];projections=[];decodes=[]
    for arm,amplitude,orientation,slots in choices:
        did=f'direct_{key}_baseline' if arm=='baseline' else f'direct_{key}_{amplitude}_{orientation}'
        edited=tangent['physical_k'].clone();changes=[]
        for j in slots:
            direction=sign[j] if orientation=='forward' else -sign[j]
            delta=direction*deltas[amplitude];new=float(k[j]+delta)
            if new<=0:raise ValueError(f'Nonpositive edited K {did}')
            changes.append({'pair':list(pairs[j]),'bond_type':bonds[pairs[j]],'old_k':float(k[j]),'new_k':new,'rest_length':float(rest[j]),'delta_k':float(delta)})
            edited[j]=new
        with torch.no_grad():
            z=encode_with_k(bundle64,sim,frame=0,group_index=tangent['group_index'],physical_k=edited).detach()
            decoded=decode_latent_positions(bundle64['ae'],sim,z,0,pos_dim=2,ae_target_mode=bundle64['params']['ae_target_mode'],normalizers=bundle64['normalizers'],device='cpu')
            physical=prior.physical_inverse(decoded,sim[0]).detach().numpy()
        shift=z-z0;projected=float(u@shift)
        predictions[did]={'z0_edited':z.tolist(),'delta_z':shift.tolist(),'predicted_signed_latent_projection':projected}
        zs.append(z.numpy());shifts.append(shift.numpy());projections.append(projected);decodes.append(physical)
        directory=OUT/'frozen_inputs'/did;directory.mkdir(parents=True)
        network_path=directory/'network.lmp';script_path=directory/'in.compression'
        shutil.copy2(path('original_network'),network_path)
        script_path.write_text(prior.script_for(path('original_script').read_text(),changes))
        rows.append({'design_id':did,'network_key':key,'trajectory_id':n['trajectory_id'],'source':n['source'],'arm':arm,'amplitude':amplitude,'orientation':orientation,'trial':-1,'changes':changes,'predicted_signed_latent_projection':projected,'network_path':str(network_path.relative_to(OUT)),'network_sha256':sha(network_path),'script_path':str(script_path.relative_to(OUT)),'script_sha256':sha(script_path)})
    np.savez_compressed(local/'counterfactual_stage.npz',design_ids=np.asarray([d['design_id'] for d in rows]),z0_edited=np.asarray(zs),delta_z=np.asarray(shifts),predicted_signed_latent_projection=np.asarray(projections),decoded_frame0_physical_positions=np.asarray(decodes))
    springs=[{'pair':list(pair),'bond_type':bonds[pair],'old_k':float(k[j]),'rest_length':float(rest[j]),'eligible':j in eligible,'projection_gradient_dk':float(gradient[j]),'jacobian_dz_dk':tangent['jacobian_dz_dk'][:,j].tolist()} for j,pair in enumerate(pairs)]
    dump(local/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'reference_sha256':sha(local/'reference.npz'),'counterfactual_stage_sha256':sha(local/'counterfactual_stage.npz'),'model_sha256':protocol['common_inputs']['model']['sha256'],'original_network_sha256':inputs['original_network']['sha256'],'canonical_fp32_parity_max_abs':parity,'z0_original':z0.tolist(),'z100_original':tangent['z_tangent'].tolist(),'unit_tangent':u.tolist(),'tangent_norm':float(torch.linalg.vector_norm(tangent['z_tangent']-z0)),'median_positive_k':median,'eligibility_threshold_k':threshold,'amplitude_delta_k':deltas,'eligible_count':len(eligible),'spring_count':len(pairs),'node_count':positions.shape[1],'target_slots':[{'pair':list(pairs[j]),'sign':sign[j]} for j in top],'finite_difference_checks':checks,'original_springs':springs,'model_predictions':predictions,'interpretation':'Frame-zero K-only frozen-AE attribution at observed original geometry; no autonomous response prediction'})
    return rows,{'network_key':key,'selection_sha256':sha(local/'selection.json'),'reference_sha256':sha(local/'reference.npz'),'counterfactual_stage_sha256':sha(local/'counterfactual_stage.npz'),'eligible_count':len(eligible),'fd_count':len(checks),'design_count':len(rows)}

def snapshot():
    directory=OUT/'code_snapshot'
    shutil.copytree(PRIOR_SRC,directory/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(PRIOR/'code_snapshot/run.py',directory/'prior_run.py')
    shutil.copy2(PRIOR_SOURCE,directory/'prior_prepare.py')
    shutil.copy2(PRIOR/'code_snapshot/run_physical.py',directory/'run_physical.py')
    shutil.copy2(PRIOR/'code_snapshot/prepare_rc_physical.py',directory/'prepare_rc_physical.py')
    for name in ('prepare.py','run.py','collect.py','submit.py','direct_path.pbs'):
        shutil.copy2(Path(__file__).parent/name,directory/name)
    return [{'path':str(p.relative_to(directory)),'sha256':sha(p)} for p in sorted(directory.rglob('*')) if p.is_file()]

def main():
    started=time.monotonic();torch.set_num_threads(1)
    for name in ('networks','frozen_inputs','selection.json','frozen_designs.json','source_manifest.json','code_snapshot'):
        if (OUT/name).exists():raise FileExistsError(f'Already prepared: {name}')
    protocol=json.loads((OUT/'protocol.json').read_text());assert_protocol(protocol)
    model=protocol['common_inputs']['model']['path'];bundle32=restore_ae(model);bundle64=restore_ae(model,dtype=torch.float64)
    designs=[];summaries=[]
    for key,n in protocol['new_networks'].items():
        rows,summary=prepare_one(key,n,protocol,bundle32,bundle64);designs.extend(rows);summaries.append(summary)
    if len(designs)!=30 or len(set(d['design_id'] for d in designs))!=30:raise ValueError('Direct cohort design count changed')
    dump(OUT/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'networks':summaries,'design_ids':[d['design_id'] for d in designs]})
    files=snapshot()
    manifest={'snapshot_root':'code_snapshot','files':files,'protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'prepare_sha256':sha(Path(__file__)),'prior_source_manifest_sha256':sha(PRIOR/'source_manifest.json'),'lammps_wrapper_sha256':json.loads((PRIOR/'source_manifest.json').read_text())['lammps_wrapper_sha256'],'lammps_binary_sha256':json.loads((PRIOR/'source_manifest.json').read_text())['lammps_binary_sha256'],'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'elapsed_seconds':time.monotonic()-started}
    dump(OUT/'source_manifest.json',manifest)
    dump(OUT/'frozen_designs.json',{'status':'frozen_before_lammps','protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'source_manifest_sha256':sha(OUT/'source_manifest.json'),'designs':designs})
    print(json.dumps({'designs':len(designs),'networks':summaries,'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2))
if __name__=='__main__':main()
