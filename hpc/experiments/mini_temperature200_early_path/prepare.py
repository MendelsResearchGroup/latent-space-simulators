"""Freeze 170 frame-zero stiffness interventions before any new LAMMPS run."""
from __future__ import annotations
import importlib.util, json, random, resource, shutil, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'notebooks/results/mini_temperature200_early_path'
PARENT = ROOT/'notebooks/results/mini_temperature200_weak_restoration'
PARENT_SNAPSHOT = PARENT/'code_snapshot'
sys.path.insert(0, str(PARENT_SNAPSHOT/'src'))
from lss.dynamics.training import decode_latent_positions, encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, restore_ae
helper_spec=importlib.util.spec_from_file_location('early_local_path_model', ROOT/'src/lss/engineering/local_path_model.py')
helper=importlib.util.module_from_spec(helper_spec)
sys.modules['early_local_path_model']=helper
helper_spec.loader.exec_module(helper)
geometry_simulation_from_physical=helper.geometry_simulation_from_physical
path_stiffness_derivative=helper.path_stiffness_derivative
physical_inverse=helper.physical_inverse
teacher_forced_positions=helper.teacher_forced_positions
spec = importlib.util.spec_from_file_location('frozen_parent_parser', PARENT_SNAPSHOT/'prepare_rc_physical.py')
parser = importlib.util.module_from_spec(spec)
sys.modules['frozen_parent_parser'] = parser
spec.loader.exec_module(parser)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def finite_checks(bundle, sim, tangent, eligible, top, median):
    chosen=list(top)
    for fraction in (0,1/3,2/3,1):
        near=round(fraction*(len(eligible)-1))
        for candidate in sorted(eligible,key=lambda i:(abs(eligible.index(i)-near),i)):
            if candidate not in chosen:
                chosen.append(candidate);break
    if len(chosen)!=8:raise ValueError('Expected eight distinct FD edges')
    epsilon=1e-4*median; rows=[]; base=tangent['physical_k']; u=tangent['unit_tangent']
    for i in chosen:
        if float(base[i])<=epsilon:raise ValueError('FD crosses K=0')
        probes=[]
        for sign in (-1,1):
            edited=base.clone(); edited[i]+=sign*epsilon
            probes.append(encode_with_k(bundle,sim,frame=0,group_index=tangent['group_index'],physical_k=edited).detach())
        numeric=(probes[1]-probes[0])/(2*epsilon)
        analytic=tangent['jacobian_dz_dk'][:,i]
        nr=float(torch.linalg.vector_norm(numeric-analytic)/max(float(torch.linalg.vector_norm(analytic)),1e-10))
        ng=float(u@numeric); ag=float(tangent['projection_gradient_dk'][i]); pr=abs(ng-ag)/max(abs(ag),1e-10)
        if not np.isfinite(nr) or not np.isfinite(pr) or max(nr,pr)>1e-4:raise ValueError(f'FD failed {tangent["pairs"][i]}')
        rows.append({'pair':list(tangent['pairs'][i]),'epsilon_k':epsilon,'analytic_dz_dk':analytic.tolist(),'numeric_dz_dk':numeric.tolist(),'vector_relative_error':nr,'analytic_projected_gradient':ag,'numeric_projected_gradient':ng,'projection_relative_error':pr})
    return rows

def script_for(original, changes):
    if original.count('run 20000\n')!=1 or original.count('reset_timestep 0\n')!=1 or original.count('run 299800\n')!=1 or original.count('dump_modify trajectory first yes\n')!=1 or 'dump_modify trajectory format float' in original:
        raise ValueError('Original script compression/equilibration pattern changed')
    commands=''.join(f'bond_coeff {row["bond_type"]} {row["new_k"]:.17g} {row["rest_length"]:.17g}\n' for row in changes)
    script=original.replace('reset_timestep 0\n','reset_timestep 0\n'+commands)
    script=script.replace('dump_modify trajectory first yes\n','dump_modify trajectory first yes\ndump_modify trajectory format float %.17g\n')
    script=script.replace('run 299800\n','run 20000\n')
    if script.count('bond_coeff ')!=len(changes) or script.count('run 20000\n')!=2:
        raise ValueError('Early script edit failed')
    return script

def prepare_network(network, protocol, bundle32, bundle64):
    i=network['trajectory_id']; local=OUT/'networks'/str(i);local.mkdir(parents=True)
    inputs=network['inputs']; path=lambda key:Path(inputs[key]['path'])
    lines=path('original_network').read_text().splitlines(keepends=True)
    coeff,bonds=parser.parse_lammps_data(lines); pairs=sorted(bonds)
    k=np.asarray([coeff[bonds[p]][1] for p in pairs],dtype=np.float64)
    rest=np.asarray([coeff[bonds[p]][2] for p in pairs],dtype=np.float64)
    if len(pairs)<4 or np.any(k<=0) or np.any(rest<=0):raise ValueError(f'Invalid original springs ID{i}')
    with np.load(path('physical_reference'),allow_pickle=False) as saved:
        positions=saved['positions'][:101].copy();boxes=saved['boxes'][:101].copy();steps=saved['steps'][:101].copy()
    if positions.ndim!=3 or positions.shape[0]!=101 or positions.shape[2]!=2 or boxes.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):
        raise ValueError(f'Original reference shape/cadence changed ID{i}')
    raw=list(torch.load(path('trajectory'),map_location='cpu',weights_only=False))[:101]
    if len(raw)!=101 or raw[0].x.shape[0]!=positions.shape[1]:raise ValueError(f'Original trajectory mismatch ID{i}')
    sides=json.loads(Path(protocol['common_inputs']['fixed_sides']['path']).read_text())['fixed_side_indices'][str(i)]
    physical_k={pair:float(k[j]) for j,pair in enumerate(pairs)}
    sim=geometry_simulation_from_physical(raw,positions[0],boxes[0],positions,boxes,physical_k,source='stiffness_low',index=i)
    group_pairs,group_index,graph_k=grouped_springs(sim)
    if group_pairs!=pairs:raise ValueError(f'Original pair order changed ID{i}')
    parity={}
    for frame in (0,100):
        canonical=encode_frame_latent(bundle32['ae'],sim,frame,pos_dim=2,node_feature_mode=bundle32['params']['node_feature_mode'],normalizers=bundle32['normalizers'],device='cpu').detach()
        edited=encode_with_k(bundle32,sim,frame=frame,group_index=group_index,physical_k=graph_k).detach()
        parity[str(frame)]=float(torch.max(torch.abs(canonical-edited)))
        if parity[str(frame)]>1e-5:raise ValueError(f'Encoder parity failed ID{i} frame{frame}')
    tangent=path_stiffness_derivative(bundle64,sim,physical_k,stage_frame=0,tangent_frame=100)
    z0=tangent['z_stage'];u=tangent['unit_tangent'];median=float(np.median(k[k>0]));threshold=.25*median
    deltas={row['name']:median*float(row['median_k_fraction']) for row in protocol['selection']['amplitudes']}
    if set(deltas)!={'small','large'} or not np.isclose(deltas['small'],.02*median) or not np.isclose(deltas['large'],.10*median):raise ValueError('Amplitude declaration changed')
    eligible=[j for j,v in enumerate(k) if v>=threshold]
    if len(eligible)<8 or any(k[j]-deltas['large']<=0 for j in eligible):raise ValueError(f'Invalid eligible pool ID{i}')
    gradient=tangent['projection_gradient_dk'].numpy()
    top=sorted(eligible,key=lambda j:(-abs(float(gradient[j])),pairs[j]))[:4]
    if any(gradient[j]==0 for j in top):raise ValueError('Undefined signed top edge')
    signs={j:1 if gradient[j]>0 else -1 for j in top}
    checks=finite_checks(bundle64,sim,tangent,eligible,top,median)
    kvals=k[np.asarray(eligible)];rvals=rest[np.asarray(eligible)]
    kcuts=np.quantile(kvals,[.25,.5,.75]);rcuts=np.quantile(rvals,[.25,.5,.75])
    binof={j:(int(np.searchsorted(kcuts,k[j],side='right')),int(np.searchsorted(rcuts,rest[j],side='right'))) for j in eligible}
    bins={}
    for j in eligible:bins.setdefault(binof[j],[]).append(j)
    rng=random.Random(network['random_seed']);groups=[];seen=set()
    while len(groups)<20:
        used=set();drawn=[]
        for j in top:
            options=[v for v in bins[binof[j]] if v not in used]
            if not options:raise ValueError(f'Empty matched slot ID{i}')
            chosen=rng.choice(options);used.add(chosen);drawn.append(chosen)
        identity=tuple(sorted(drawn))
        if identity in seen:continue
        seen.add(identity);groups.append(drawn)
    recon=teacher_forced_positions(bundle64,sim,physical_k,list(range(101)))
    if np.max(np.abs(recon['z'][0]-z0.numpy()))>1e-10:raise ValueError('Original latent parity failed')
    np.savez_compressed(local/'reference.npz',positions=positions,boxes=boxes,steps=steps,**{f'side_{name}':np.asarray(sides[name],dtype=np.int64) for name in ('left','right','top','bottom')},z_original=recon['z'],ae_reconstruction_positions=recon['reconstructed_physical_positions'])
    choices=[('baseline','baseline','baseline',-1,[])]
    for amplitude in ('small','large'):
        for orientation in ('forward','reverse'):
            choices.append(('target',amplitude,orientation,-1,top))
            choices.extend(('random',amplitude,orientation,trial,group) for trial,group in enumerate(groups))
    if len(choices)!=85:raise ValueError('Per-network condition matrix changed')
    designs=[];predictions={};zs=[];shifts=[];projections=[];decodes=[]
    for arm,amplitude,orientation,trial,slots in choices:
        did=f'early_{i}_baseline' if arm=='baseline' else f'early_{i}_{amplitude}_{orientation}_{arm}_{trial:02d}'
        edited=tangent['physical_k'].clone();changes=[]
        for slot,j in enumerate(slots):
            sign=signs[top[slot]] if orientation=='forward' else -signs[top[slot]]
            delta=sign*deltas[amplitude];new=float(k[j]+delta)
            if new<=0 or abs(delta)>deltas['large']+1e-15:raise ValueError(f'Invalid physical edit {did}')
            changes.append({'pair':list(pairs[j]),'bond_type':bonds[pairs[j]],'old_k':float(k[j]),'new_k':new,'rest_length':float(rest[j]),'delta_k':float(delta)})
            edited[j]=new
        with torch.no_grad():
            z=encode_with_k(bundle64,sim,frame=0,group_index=tangent['group_index'],physical_k=edited).detach()
            decoded=decode_latent_positions(bundle64['ae'],sim,z,0,pos_dim=2,ae_target_mode=bundle64['params']['ae_target_mode'],normalizers=bundle64['normalizers'],device='cpu')
            physical=physical_inverse(decoded,sim[0]).detach().numpy()
        shift=z-z0;projected=float(u@shift)
        predictions[did]={'z0_edited':z.tolist(),'delta_z':shift.tolist(),'predicted_signed_latent_projection':projected}
        zs.append(z.numpy());shifts.append(shift.numpy());projections.append(projected);decodes.append(physical)
        directory=OUT/'frozen_inputs'/did;directory.mkdir(parents=True)
        network_path=directory/'network.lmp';script_path=directory/'in.compression'
        shutil.copy2(path('original_network'),network_path)
        if sha(network_path)!=inputs['original_network']['sha256']:raise ValueError('Frozen network differs from original')
        script_path.write_text(script_for(path('original_script').read_text(),changes))
        designs.append({'design_id':did,'trajectory_id':i,'source':'stiffness_low','arm':arm,'amplitude':amplitude,'orientation':orientation,'trial':trial,'changes':changes,'predicted_signed_latent_projection':projected,'network_path':str(network_path.relative_to(OUT)),'network_sha256':sha(network_path),'script_path':str(script_path.relative_to(OUT)),'script_sha256':sha(script_path)})
    np.savez_compressed(local/'counterfactual_stage.npz',design_ids=np.asarray([d['design_id'] for d in designs]),z0_edited=np.asarray(zs),delta_z=np.asarray(shifts),predicted_signed_latent_projection=np.asarray(projections),decoded_frame0_physical_positions=np.asarray(decodes))
    spring_rows=[{'pair':list(pair),'bond_type':bonds[pair],'old_k':float(k[j]),'rest_length':float(rest[j]),'eligible':j in eligible,'projection_gradient_dk':float(gradient[j]),'jacobian_dz_dk':tangent['jacobian_dz_dk'][:,j].tolist(),'k_quartile':binof[j][0] if j in binof else None,'rest_quartile':binof[j][1] if j in binof else None} for j,pair in enumerate(pairs)]
    dump(local/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'reference_sha256':sha(local/'reference.npz'),'counterfactual_stage_sha256':sha(local/'counterfactual_stage.npz'),'model_sha256':protocol['common_inputs']['model']['sha256'],'original_network_sha256':sha(path('original_network')),'canonical_fp32_parity_max_abs':parity,'z0_original':z0.tolist(),'z100_original':tangent['z_tangent'].tolist(),'unit_tangent':u.tolist(),'tangent_norm':float(torch.linalg.vector_norm(tangent['z_tangent']-z0)),'median_positive_k':median,'eligibility_threshold_k':threshold,'amplitude_delta_k':deltas,'eligible_count':len(eligible),'spring_count':len(pairs),'node_count':positions.shape[1],'k_quartile_cuts':kcuts.tolist(),'rest_quartile_cuts':rcuts.tolist(),'target_slots':[{'pair':list(pairs[j]),'sign':signs[j],'k_quartile':binof[j][0],'rest_quartile':binof[j][1]} for j in top],'random_slot_pairs':[[list(pairs[j]) for j in group] for group in groups],'finite_difference_checks':checks,'original_springs':spring_rows,'model_predictions':predictions,'interpretation':'Frame-zero K-only frozen-AE attribution at observed original geometry; no future-position prediction'})
    return designs,{'trajectory_id':i,'selection_sha256':sha(local/'selection.json'),'reference_sha256':sha(local/'reference.npz'),'counterfactual_stage_sha256':sha(local/'counterfactual_stage.npz'),'eligible_count':len(eligible),'fd_count':len(checks),'design_count':len(designs)}

def snapshot():
    directory=OUT/'code_snapshot'
    shutil.copytree(PARENT_SNAPSHOT/'src',directory/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('local_path_model.py','early_path_metrics.py'):
        shutil.copy2(ROOT/'src/lss/engineering'/name,directory/'src/lss/engineering'/name)
    for name in ('run_physical.py','prepare_rc_physical.py'):
        shutil.copy2(PARENT_SNAPSHOT/name,directory/name)
    for name in ('prepare.py','run.py','collect.py','submit.py','early_path.pbs'):
        shutil.copy2(Path(__file__).parent/name,directory/name)
    return [{'path':str(p.relative_to(directory)),'sha256':sha(p)} for p in sorted(directory.rglob('*')) if p.is_file()]

def main():
    started=time.monotonic();torch.set_num_threads(1)
    for name in ('networks','frozen_inputs','selection.json','frozen_designs.json','source_manifest.json','code_snapshot'):
        if (OUT/name).exists():raise FileExistsError(f'Preparation already started: {name}')
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or sorted(map(int,protocol['networks']))!=[80,84] or protocol['physics']['unique_conditions_total']!=170 or protocol['stage_frame']!=0 or protocol['tangent_frame']!=100:raise ValueError('Early protocol identity changed')
    for entry in list(protocol['common_inputs'].values())+[v for n in protocol['networks'].values() for v in n['inputs'].values()]:
        if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared input changed: {entry["path"]}')
    parent_manifest=json.loads((PARENT/'source_manifest.json').read_text())
    for name in ('prepare_rc_physical.py','run_physical.py'):
        expected=next(v['sha256'] for v in parent_manifest['files'] if v['path']==name)
        if sha(PARENT_SNAPSHOT/name)!=expected:raise ValueError(f'Parent helper changed {name}')
    model=protocol['common_inputs']['model']['path'];bundle32=restore_ae(model);bundle64=restore_ae(model,dtype=torch.float64)
    designs=[];summaries=[]
    for i in (80,84):
        rows,summary=prepare_network(protocol['networks'][str(i)],protocol,bundle32,bundle64)
        designs.extend(rows);summaries.append(summary)
    if len(designs)!=170 or len(set(d['design_id'] for d in designs))!=170:raise ValueError('Frozen cohort count changed')
    dump(OUT/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'networks':summaries,'design_ids':[d['design_id'] for d in designs]})
    files=snapshot()
    source_manifest={'snapshot_root':'code_snapshot','files':files,'protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'prepare_sha256':sha(Path(__file__)),'correlation_declaration_sha256':sha(OUT/'correlation_declaration.json'),'parent_source_manifest_sha256':sha(PARENT/'source_manifest.json'),'lammps_wrapper_sha256':parent_manifest['lammps_wrapper_sha256'],'lammps_binary_sha256':parent_manifest['lammps_binary_sha256'],'input_sha256':{str(i):{name:entry['sha256'] for name,entry in protocol['networks'][str(i)]['inputs'].items()} for i in (80,84)},'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'elapsed_seconds':time.monotonic()-started}
    dump(OUT/'source_manifest.json',source_manifest)
    dump(OUT/'frozen_designs.json',{'status':'frozen_before_lammps','protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'source_manifest_sha256':sha(OUT/'source_manifest.json'),'correlation_declaration_sha256':sha(OUT/'correlation_declaration.json'),'designs':designs})
    print(json.dumps({'designs':len(designs),'networks':summaries,'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2))
if __name__=='__main__':main()
