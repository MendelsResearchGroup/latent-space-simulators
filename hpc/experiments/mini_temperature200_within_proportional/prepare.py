"""Within-trajectory exact gradient-proportional and matched sign-control study."""
from __future__ import annotations
import hashlib,importlib.util,json,resource,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__import__('os').environ['LSS_PROJECT_ROOT']).resolve()
OUT=ROOT/'notebooks/results/mini_temperature200_within_proportional'
DIRECT=ROOT/'notebooks/results/mini_temperature200_early_direction_cohort'
EARLY=ROOT/'notebooks/results/mini_temperature200_early_path'
FROZEN_SRC=DIRECT/'code_snapshot/src'
sys.path.insert(0,str(FROZEN_SRC))
from lss.engineering.latent_direction import encode_with_k,grouped_springs,restore_ae
from lss.engineering.local_path_model import geometry_simulation_from_physical,path_stiffness_derivative
spec=importlib.util.spec_from_file_location('frozen_original_parser',DIRECT/'code_snapshot/prepare_rc_physical.py')
parser=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parser;spec.loader.exec_module(parser)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def check_protocol(protocol):
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or protocol['stage_frame']!=0 or protocol['tangent_frame']!=100 or protocol['end_frame']!=100 or tuple(map(int,protocol['networks']))!=(80,81,82,84,90,94,95,96):raise ValueError('Protocol identity changed')
    if protocol['physics']['logical_conditions_total']!=128:raise ValueError('Declared matrix changed')
    if protocol['selection']['top_counts']!=[4,8] or protocol['selection']['amplitude_median_fractions']!={'small':.02,'large':.10}:raise ValueError('Selection budget changed')
    for entry in list(protocol['common_inputs'].values())+list(protocol['dependencies'].values()):
        if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared common/dependency changed {entry["path"]}')
    for n in protocol['networks'].values():
        if n['source']!='stiffness_low' or n['thermal_seed']!=904298+n['trajectory_id']:raise ValueError('Network identity/seed changed')
        for name in ('prior_protocol','prior_selection','prior_reference','prior_physical_results','prior_summary'):
            if sha(n[name]['path'])!=n[name]['sha256']:raise ValueError(f'Declared prior input changed {name}')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Original input changed')
        for item in [n['baseline'],*n['filtered_forward'].values(),*n.get('prior_reverse_reuse',{}).values()]:
            for entry in item['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Prior physical artifact changed {entry["path"]}')

def script_for(original,changes):
    if original.count('run 20000\n')!=1 or original.count('reset_timestep 0\n')!=1 or original.count('run 299800\n')!=1 or original.count('dump_modify trajectory first yes\n')!=1 or 'dump_modify trajectory format float' in original:raise ValueError('Original compression script changed')
    commands=''.join(f'bond_coeff {row["bond_type"]} {row["new_k"]:.17g} {row["rest_length"]:.17g}\n' for row in changes)
    modified=original.replace('reset_timestep 0\n','reset_timestep 0\n'+commands).replace('dump_modify trajectory first yes\n','dump_modify trajectory first yes\ndump_modify trajectory format float %.17g\n').replace('run 299800\n','run 20000\n')
    if modified.count('bond_coeff ')!=len(changes) or modified.count('run 20000\n')!=2:raise ValueError('Frozen compression script edit failed')
    return modified

def selected_fd(bundle,sim,tangent,indices,median):
    rows=[];k=tangent['physical_k'];u=tangent['unit_tangent']
    for j in indices:
        h=min(1e-4*median,.25*float(k[j]))
        if h<=0 or float(k[j])-h<=0:raise ValueError('FD probe nonpositive')
        probes=[]
        for sign in (-1,1):
            edited=k.clone();edited[j]+=sign*h
            probes.append(encode_with_k(bundle,sim,frame=0,group_index=tangent['group_index'],physical_k=edited).detach())
        numeric=(probes[1]-probes[0])/(2*h);analytic=tangent['jacobian_dz_dk'][:,j]
        vector_error=float(torch.linalg.vector_norm(numeric-analytic)/max(float(torch.linalg.vector_norm(analytic)),1e-10))
        numeric_projection=float(u@numeric);analytic_projection=float(tangent['projection_gradient_dk'][j]);projection_error=abs(numeric_projection-analytic_projection)/max(abs(analytic_projection),1e-10)
        if not np.isfinite(vector_error) or not np.isfinite(projection_error) or max(vector_error,projection_error)>1e-4:raise ValueError(f'Selected gradient FD failed {tangent["pairs"][j]}')
        rows.append({'pair':list(tangent['pairs'][j]),'original_k':float(k[j]),'epsilon_k':h,'analytic_dz_dk':analytic.tolist(),'numeric_dz_dk':numeric.tolist(),'vector_relative_error':vector_error,'analytic_projected_gradient':analytic_projection,'numeric_projected_gradient':numeric_projection,'projection_relative_error':projection_error})
    return rows

def prepare_network(i,n,protocol,bundle):
    local=OUT/'networks'/str(i);local.mkdir(parents=True)
    prior=json.loads(Path(n['prior_selection']['path']).read_text())
    with np.load(n['prior_reference']['path'],allow_pickle=False) as saved:
        positions=saved['positions'].copy();boxes=saved['boxes'].copy();steps=saved['steps'].copy()
    if positions.ndim!=3 or positions.shape[0]!=101 or positions.shape[-1]!=2 or boxes.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):raise ValueError('Frozen original physical reference changed')
    raw=list(torch.load(n['inputs']['trajectory']['path'],map_location='cpu',weights_only=False))[:101]
    if len(raw)!=101 or raw[0].x.shape[0]!=positions.shape[1]:raise ValueError('Original trajectory/reference node mismatch')
    coeff,bonds=parser.parse_lammps_data(Path(n['inputs']['original_network']['path']).read_text().splitlines(keepends=True));pairs=sorted(bonds)
    k=np.asarray([coeff[bonds[p]][1] for p in pairs],dtype=np.float64);rest=np.asarray([coeff[bonds[p]][2] for p in pairs],dtype=np.float64)
    if np.any(k<=0) or np.any(rest<=0) or len(pairs)!=len(prior['original_springs']) or [list(p) for p in pairs]!=[row['pair'] for row in prior['original_springs']]:raise ValueError('Frozen original spring inventory changed')
    median=float(np.median(k[k>0]));kmap={pair:float(k[j]) for j,pair in enumerate(pairs)}
    sim=geometry_simulation_from_physical(raw,positions[0],boxes[0],positions,boxes,kmap,source='stiffness_low',index=i)
    group_pairs,group_index,graph_k=grouped_springs(sim)
    if group_pairs!=pairs or np.max(np.abs(graph_k.detach().numpy()-k))>1e-5:raise ValueError('Grouped spring K mismatch')
    tangent=path_stiffness_derivative(bundle,sim,kmap,stage_frame=0,tangent_frame=100)
    u=tangent['unit_tangent'].numpy();saved_u=np.asarray(prior['unit_tangent'],dtype=float)
    if np.max(np.abs(u-saved_u))>1e-10 or abs(median-prior['median_positive_k'])>1e-10:raise ValueError('Saved latent direction or median K mismatch')
    g=tangent['projection_gradient_dk'].numpy();saved_g=np.asarray([row['projection_gradient_dk'] for row in prior['original_springs']])
    grad_parity=float(np.max(np.abs(g-saved_g)))
    if grad_parity>1e-9:raise ValueError('Saved original full gradient changed')
    ordered=sorted(range(len(pairs)),key=lambda j:(-abs(float(g[j])),pairs[j]))
    if any(g[j]<=0 for j in ordered[:8]):raise ValueError('Top eight gradient signs not all positive')
    checks=selected_fd(bundle,sim,tangent,ordered[:8],median)
    amplitudes={name:fraction*median for name,fraction in protocol['selection']['amplitude_median_fractions'].items()}
    original_script=Path(n['inputs']['original_script']['path']).read_text()
    key_to_design={};designs=[];logical=[];alias_rows=[]
    budget_records=[]
    for arm in ('P_proportional','S_matched_sign'):
        for count in (4,8):
            selected=ordered[:count]
            for amplitude in ('small','large'):
                b=np.minimum(amplitudes[amplitude],.5*k[selected]);B=float(b.sum())
                abs_g=np.abs(g[selected]);eta_budget=B/float(abs_g.sum());eta_cap=float(np.min(.5*k[selected]/abs_g))
                eta=min(eta_budget,eta_cap);proportional=eta*g[selected];actual=float(np.abs(proportional).sum())
                magnitudes=proportional if arm=='P_proportional' else np.sign(g[selected])*b*(actual/B)
                if abs(float(np.abs(magnitudes).sum())-actual)>1e-12 or np.any(np.abs(magnitudes)>.5*k[selected]+1e-14):raise ValueError('Budget/feasibility mismatch')
                budget_records.append({'arm':arm,'top_count':count,'amplitude':amplitude,'eta':eta,'eta_budget':eta_budget,'eta_cap':eta_cap,'global_cap_active':eta_cap<eta_budget,'original_sign_l1_budget':B,'actual_l1_budget':actual,'budget_fraction':actual/B,'selected_gradients':g[selected].tolist(),'selected_pairs':[list(pairs[j]) for j in selected],'delta_forward':magnitudes.tolist()})
                for orientation in ('forward','reverse'):
                    label=f'gp{i}_{arm}_top{count}_{amplitude}_{orientation}'
                    edited=tangent['physical_k'].clone();changes=[]
                    for position,j in enumerate(selected):
                        full=amplitudes[amplitude];delta=float(magnitudes[position])
                        if orientation=='reverse':delta=-delta
                        new=float(k[j]+delta)
                        if new<=0:raise ValueError('Symmetric reverse K invalid')
                        changes.append({'pair':list(pairs[j]),'bond_type':bonds[pairs[j]],'old_k':float(k[j]),'new_k':new,'rest_length':float(rest[j]),'delta_k':float(delta),'full_amplitude_k':full,'cap_active':eta_cap<eta_budget,'gradient':float(g[j])})
                        edited[j]=new
                    identity=tuple(edited.tolist())
                    if identity in key_to_design:
                        design_id=key_to_design[identity];alias_rows.append({'logical_condition_id':label,'design_id':design_id})
                    else:
                        design_id=label;key_to_design[identity]=design_id
                        with torch.no_grad():z=encode_with_k(bundle,sim,frame=0,group_index=tangent['group_index'],physical_k=edited).detach()
                        displacement=z-tangent['z_stage'];projection=float(tangent['unit_tangent']@displacement)
                        if not np.isfinite(projection):raise ValueError('Nonfinite finite latent projection')
                        script=script_for(original_script,changes)
                        old_root=ROOT/'notebooks/results/mini_temperature200_early_unfiltered'
                        old_frozen=json.loads((old_root/'frozen_designs.json').read_text())
                        reused=None
                        for old_row in old_frozen['designs']:
                            if old_row['trajectory_id']!=i:continue
                            old_script=Path(old_row['script_path']);old_script=old_script if old_script.is_absolute() else old_root/old_script
                            if script!=old_script.read_text() or sha(n['inputs']['original_network']['path'])!=old_row['network_sha256']:continue
                            if old_row['reused_prior']:
                                reused=old_row['reused_prior']
                            else:
                                artifacts={name:{'path':str(old_root/'runs'/old_row['design_id']/name),'sha256':sha(old_root/'runs'/old_row['design_id']/name)} for name in ('result.json','trajectory.npz','trajectory.lammpstrj')}
                                reused={'prior_design_id':old_row['design_id'],'artifacts':artifacts}
                            break
                        directory=OUT/'frozen_inputs'/design_id;directory.mkdir(parents=True)
                        network_path=directory/'network.lmp';script_path=directory/'in.compression'
                        shutil.copy2(n['inputs']['original_network']['path'],network_path);script_path.write_text(script)
                        network_rel=str(network_path.relative_to(OUT));script_rel=str(script_path.relative_to(OUT))
                        designs.append({'design_id':design_id,'trajectory_id':i,'source':'stiffness_low','arm':arm,'top_count':count,'amplitude':amplitude,'orientation':orientation,'trial':-1,'changes':changes,'total_signed_delta_k':sum(row['delta_k'] for row in changes),'total_absolute_delta_k':sum(abs(row['delta_k']) for row in changes),'capped_edge_count':sum(row['cap_active'] for row in changes),'z0_edited':z.tolist(),'delta_z':displacement.tolist(),'predicted_finite_latent_projection':projection,'network_path':network_rel,'network_sha256':sha(network_path),'script_path':script_rel,'script_sha256':sha(script_path),'reused_prior':reused})
                    logical.append({'logical_condition_id':label,'design_id':design_id,'trajectory_id':i,'arm':arm,'top_count':count,'amplitude':amplitude,'orientation':orientation})
    selected_springs=[{'pair':list(pairs[j]),'old_k':float(k[j]),'gradient_dobjective_dk':float(g[j]),'rank':rank+1} for rank,j in enumerate(ordered[:8])]
    dump(local/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'prior_selection_sha256':n['prior_selection']['sha256'],'prior_reference_sha256':n['prior_reference']['sha256'],'unit_tangent':u.tolist(),'z0_original':tangent['z_stage'].tolist(),'z100_original':tangent['z_tangent'].tolist(),'median_positive_k':median,'spring_count':len(pairs),'node_count':positions.shape[1],'gradient_parity_max_abs':grad_parity,'top8_springs':selected_springs,'fd_checks':checks,'finite_latent_projection_by_design':{row['design_id']:row['predicted_finite_latent_projection'] for row in designs},'unique_design_count':len(designs),'logical_condition_count':len(logical),'aliases':alias_rows,'budget_records':budget_records})
    return designs,logical,{'trajectory_id':i,'selection_sha256':sha(local/'selection.json'),'unique_design_count':len(designs),'logical_condition_count':len(logical),'fd_checks':len(checks),'aliases':len(alias_rows)}

def snapshot():
    directory=OUT/'code_snapshot'
    shutil.copytree(FROZEN_SRC,directory/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name,source in {'prior_run.py':DIRECT/'code_snapshot/run.py','run_physical.py':DIRECT/'code_snapshot/run_physical.py','prepare_rc_physical.py':DIRECT/'code_snapshot/prepare_rc_physical.py','prior_direct_prepare.py':DIRECT/'code_snapshot/prepare.py','prior_early_prepare.py':EARLY/'code_snapshot/prepare.py'}.items():shutil.copy2(source,directory/name)
    for name in ('prepare.py','run.py','submit.py','collect.py','proportional.pbs'):shutil.copy2(Path(__file__).parent/name,directory/name)
    return [{'path':str(p.relative_to(directory)),'sha256':sha(p)} for p in sorted(directory.rglob('*')) if p.is_file()]

def main():
    started=time.monotonic();torch.set_num_threads(1)
    for name in ('networks','frozen_inputs','selection.json','frozen_designs.json','source_manifest.json','code_snapshot'):
        if (OUT/name).exists():raise FileExistsError(f'Unfiltered preparation already started: {name}')
    protocol=json.loads((OUT/'protocol.json').read_text());check_protocol(protocol)
    bundle=restore_ae(protocol['common_inputs']['model']['path'],dtype=torch.float64)
    designs=[];logical=[];summaries=[]
    for key,n in protocol['networks'].items():
        rows,conditions,summary=prepare_network(int(key),n,protocol,bundle);designs.extend(rows);logical.extend(conditions);summaries.append(summary)
    if len(logical)!=128:raise ValueError('Logical matrix differs from declaration')
    dump(OUT/'selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'networks':summaries,'unique_design_ids':[row['design_id'] for row in designs],'logical_condition_ids':[row['logical_condition_id'] for row in logical]})
    files=snapshot()
    manifest={'snapshot_root':'code_snapshot','files':files,'protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'dependencies':{name:entry['sha256'] for name,entry in protocol['dependencies'].items()},'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'elapsed_seconds':time.monotonic()-started}
    dump(OUT/'source_manifest.json',manifest)
    dump(OUT/'frozen_designs.json',{'status':'frozen_before_lammps','protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),'source_manifest_sha256':sha(OUT/'source_manifest.json'),'designs':designs,'logical_conditions':logical})
    print(json.dumps({'logical_conditions':len(logical),'unique_designs':len(designs),'new_physical_designs':sum(d['reused_prior'] is None for d in designs),'prior_reuses':sum(d['reused_prior'] is not None for d in designs),'fd_checks':sum(row['fd_checks'] for row in summaries),'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),'networks':summaries},indent=2))
if __name__=='__main__':main()
