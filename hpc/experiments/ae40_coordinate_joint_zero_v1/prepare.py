"""Continue every frozen 120-pass ML design with node-only and node/K sweeps."""
from __future__ import annotations
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_v1'
PARENT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route as old_route
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_coordinate_joint_zero_v1.route import spring_mapping,rollout_latents
from hpc.experiments.ae40_coordinate_joint_zero_v1 import export_design
from hpc.experiments.ae40_coordinate_joint_v1 import prepare as joint

IDS=(85,107,115)
ARMS=('node_then_K_zero',)
ENDPOINTS=('sweep180','sweep240')
FRAMES=(1,5,10,20,50)

class Objective:
    def __init__(self,bundle,sim,atoms,mapping,baseline,directions):
        self.bundle=bundle;self.sim=sim;self.atoms=atoms;self.mapping=mapping
        self.baseline=torch.tensor(baseline,dtype=torch.float64)
        self.directions=directions;self.calls=0
    def terms(self,delta,dk):
        self.calls+=1
        _,_,states=rollout_latents(self.bundle,self.sim,self.atoms,delta,dk,self.mapping,self.baseline,FRAMES)
        return [states[t].dot(torch.as_tensor(self.directions[str(t)],dtype=torch.float64)) for t in FRAMES]
    def score(self,delta,dk):
        return torch.stack(self.terms(delta,dk)).mean()

def stage(index,arm):
    if index not in IDS or arm not in ARMS:raise ValueError((index,arm))
    torch.set_num_threads(4);protocol=json.loads((CODE/'protocol.json').read_text())
    for key,path in (('ae_sha256',base.MODEL),('manifest_sha256',base.MANIFEST),('propagator_sha256',pilot.PROP/'propagator.pt'),
                     ('calibration_sha256',pilot.CAL/'calibration.json'),('calibration_paths_sha256',pilot.CAL/'calibration_paths.npz'),
                     ('spring_route_sha256',ROOT/'hpc/experiments/ae40_autonomous_within_joint_v1/route.py'),
                     ('joint_optimizer_sha256',ROOT/'hpc/experiments/ae40_coordinate_joint_v1/prepare.py'),
                     ('absolute_k_route_sha256',CODE/'route.py'),
                     ('zero_exporter_sha256',CODE/'export_design.py'),
                     ('zero_export_audit_sha256',OUT/'zero_export_audit.json'),
                     ('parent_frozen_designs_sha256',PARENT/'frozen_designs.json'),
                     ('parent_global_freeze_sha256',PARENT/'global_freeze.json'),
                     ('comparison_frozen_designs_sha256',ROOT/'notebooks/results/ae40_coordinate_joint_long_v1/frozen_designs.json'),
                     ('comparison_global_freeze_sha256',ROOT/'notebooks/results/ae40_coordinate_joint_long_v1/global_freeze.json'),
                     ('comparison_physical_completion_sha256',ROOT/'notebooks/results/ae40_coordinate_joint_long_v1/physical_completion.json'),
                     ('comparison_effects_sha256',ROOT/'notebooks/results/ae40_coordinate_joint_long_v1/physical_effects.csv')):
        if base.sha(path)!=protocol[key]:raise ValueError(f'Pinned input changed: {key}')
    if base.sha(PARENT/'stage'/f'network_{index:05d}.json')!=protocol['parent_stage_sha256'][str(index)]:
        raise ValueError('Parent stage changed')
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    if input_audit['normalized_target_frames']!=1:raise ValueError('Future target input')
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    bonds,mapping,k0=spring_mapping(info,sim[0]);baseline=k0.numpy();mean_k=float(baseline.mean())
    if not np.isfinite(baseline).all() or np.any(baseline<=0):raise ValueError('Invalid original K')
    lower=np.zeros_like(baseline);upper=baseline+.2*mean_k
    parent=json.loads((PARENT/'frozen_designs.json').read_text())
    old=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['endpoint']=='sweep120' and c['kind']=='top')
    if not old['feasible'] or old['total_completed_sweeps']!=120:raise ValueError('Parent terminal unsuitable')
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    dk=np.zeros(len(bonds),dtype=float);rest=float(parent['networks'][str(index)]['mean_rest'])
    ok,why=base.feasible(info,delta,np.zeros_like(delta))
    if not ok:raise ValueError(f'Parent raw delta geometry fails: {why}')
    zero=torch.tensor(np.zeros_like(delta),dtype=torch.float64)
    old_z,_,old_states=old_route.rollout_latents(bundle,sim,info['atoms'],zero,FRAMES)
    new_z,_,new_states=rollout_latents(bundle,sim,info['atoms'],zero,torch.tensor(dk),mapping,torch.tensor(baseline),FRAMES)
    route_error=max([float((old_z-new_z).abs().max())]+[float((old_states[t]-new_states[t]).abs().max()) for t in FRAMES])
    graph_k_residual=float((sim[0].reference_context_edge_attr[:,3].double()-torch.tensor(baseline)[mapping]).abs().max())
    if route_error>1e-5 or graph_k_residual>5.1e-7:raise ValueError(f'Absolute-K baseline drift too large: {route_error}, {graph_k_residual}')
    old_objective=joint.Objective(bundle,sim,info['atoms'],mapping,directions)
    old_q=float(old_objective.score(torch.tensor(delta),torch.tensor(dk)).detach())
    parent_q_error=abs(old_q-old['q_final'])
    if parent_q_error>1e-10:raise ValueError(f'Parent raw Q mismatch: {parent_q_error}')
    objective=Objective(bundle,sim,info['atoms'],mapping,baseline,directions)
    q0=float(objective.score(torch.tensor(delta),torch.tensor(dk)).detach())
    q_drift=abs(q0-old_q)
    if q_drift>1e-5:raise ValueError(f'Absolute-K objective drift too large: {q_drift}')
    if base.sha(info['network'])!=parent['networks'][str(index)]['source_network_sha256']:
        raise ValueError('Original network changed')
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1:raise ValueError('Thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')
    trace=[];sweeps=[];states={};attempts=0;node_accepts=0;k_attempts=0;k_accepts=0;k_bound_hit_attempts=0
    qprev=q0;termination=None;t0=time.monotonic()
    def snapshot(label,reason,carried=False):
        states[label]={'delta':delta.copy(),'dk':dk.copy(),'q':qprev,'attempts':attempts,'node_accepts':node_accepts,
            'k_attempts':k_attempts,'k_accepts':k_accepts,'k_bound_hit_attempts':k_bound_hit_attempts,
            'completed_sweeps':len(sweeps),'objective_calls':objective.calls,'runtime_seconds':time.monotonic()-t0,
            'termination':reason,'carried':carried}
    for sweep in range(1,121):
        order,norms=joint.rank_all(objective,info,delta,dk)
        start_q=qprev;accepted_sweep=0;complete=True
        for node in order:
            if attempts>=18000:termination='attempt_cap';complete=False;break
            node_candidate,node_record=joint.update_node(objective,info,delta,dk,qprev,node,rest)
            attempts+=1
            if node_candidate is not None:
                delta=node_candidate['delta'];qprev=node_candidate['q'];node_accepts+=1;accepted_sweep+=1
            k_record=None
            if arm=='node_then_K_zero':
                k_candidate,k_record=joint.update_k(objective,delta,dk,qprev,baseline,lower,upper,mean_k)
                k_attempts+=1
                if any(attempt['clipped']>0 for attempt in k_record['attempts']):k_bound_hit_attempts+=1
                if k_candidate is not None:
                    dk=k_candidate['dk'];qprev=k_candidate['q'];k_accepts+=1;accepted_sweep+=1
            trace.append({'sweep':sweep,'attempt':attempts,'node':node_record,'k':k_record,'q_after':qprev})
        if not complete:break
        sweeps.append({'sweep':sweep,'ranked_nodes':len(order),'top_node':order[0],
            'top_gradient_norm':float(norms[order[0]]),'accepted_updates':accepted_sweep,
            'q_start':start_q,'q_end':qprev,'gain':start_q-qprev,'objective_calls':objective.calls})
        if sweep==60:snapshot('sweep180','in_progress')
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
    if termination is None:termination='sweep_cap'
    snapshot('sweep240',termination)
    if 'sweep180' not in states:
        states['sweep180']=dict(states['sweep240']);states['sweep180']['carried']=True
    conditions=[]
    for endpoint in ENDPOINTS:
        state=states[endpoint];saved=state['delta'];saved_k=state['dk']
        nodes=np.flatnonzero(np.any(saved!=0,axis=1)).tolist();vectors=saved[nodes]
        springs=[(i,bonds[i][1],float(saved_k[i])) for i in range(len(bonds)) if abs(saved_k[i])>1e-14]
        feasible,reason=base.feasible(info,saved,np.zeros_like(saved))
        condition_id=f'node_low_{index:05d}_{arm}_{endpoint}'
        row={'condition_id':condition_id,'trajectory_id':index,'arm':arm,'endpoint':endpoint,'kind':'top','trial':-1,
            'node_ids':nodes,'requested_delta_xy':vectors.tolist(),
            'spring_bond_types':[bonds[i][1] for i in range(len(bonds)) if abs(saved_k[i])>1e-14],
            'requested_delta_k':[float(saved_k[i]) for i in range(len(bonds)) if abs(saved_k[i])>1e-14],
            'feasible':bool(feasible),'infeasible_reason':None if feasible else reason,'q_parent':q0,'q_final':state['q'],
            'additional_node_attempts':state['attempts'],'additional_node_accepted':state['node_accepts'],
            'additional_k_attempts':state['k_attempts'],'additional_k_accepted':state['k_accepts'],
            'additional_k_bound_hit_attempts':state['k_bound_hit_attempts'],
            'additional_completed_sweeps':state['completed_sweeps'],'total_completed_sweeps':120+state['completed_sweeps'],
            'objective_calls':state['objective_calls'],'runtime_seconds':state['runtime_seconds'],
            'termination':state['termination'],'carried_early_stop':state['carried'],
            'k_at_lower_count':int(np.count_nonzero(np.isclose(baseline+saved_k,lower,atol=1e-10,rtol=0))),
            'exact_zero_k_count':int(np.count_nonzero(baseline+saved_k==0.0)),
            'k_at_upper_count':int(np.count_nonzero(np.isclose(baseline+saved_k,upper,atol=1e-10,rtol=0))),
            'max_abs_delta_k_fraction_mean_k':float(np.max(np.abs(saved_k))/mean_k)}
        if feasible:
            lines,changes,spring_changes=export_design.edited_file(info,list(zip(nodes,vectors)),springs)
            actual=np.zeros_like(saved)
            for change in changes:actual[change['node_id']]=change['actual_delta_xy']
            rounded_ok,rounded_reason=base.feasible(info,actual,np.zeros_like(saved))
            if not rounded_ok:row.update(feasible=False,infeasible_reason='rounded_'+rounded_reason)
            else:
                for change in spring_changes:
                    i=next(j for j,(_,typ) in enumerate(bonds) if typ==change['bond_type'])
                    if abs(change['edited_k']-(baseline[i]+saved_k[i]))>1e-9 or not lower[i]-1e-9<=change['edited_k']<=upper[i]+1e-9:
                        raise ValueError('K export mismatch or bound failure')
                row['exported_exact_zero_k_count']=sum(change['edited_k']==0.0 for change in spring_changes)
                directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
                network=directory/'network.lmp';script=directory/'in.compression'
                network.write_text(''.join(lines));script.write_text(script_text)
                row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),
                    script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),
                    node_changes=changes,spring_changes=spring_changes)
        conditions.append(row)
    path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
    base.dump(path,{'trajectory_id':index,'arm':arm,'job_id':os.getenv('PBS_JOBID'),
        'protocol_sha256':base.sha(CODE/'protocol.json'),'input_audit':input_audit,
        'source_network_sha256':base.sha(info['network']),'source_trajectory_sha256':input_audit['target_trajectory_sha256'],
        'original_fixed_side_indices':parent['networks'][str(index)]['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'mean_k':mean_k,
        'parent_condition_id':old['condition_id'],'parent_stage_sha256':base.sha(PARENT/'stage'/f'network_{index:05d}.json'),
        'parent_raw_q_error':parent_q_error,'absolute_k_route_zero_edit_error':route_error,
        'physical_graph_k_rounding_max_abs':graph_k_residual,'absolute_k_objective_drift':q_drift,
        'physical_spring_count':len(bonds),'sweeps':sweeps,'trace':trace,'conditions':conditions,
        'termination':termination})
    base.dump(OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json',{'trajectory_id':index,'arm':arm,
        'stage_sha256':base.sha(path),'job_id':os.getenv('PBS_JOBID'),
        'feasible':sum(c['feasible'] for c in conditions),'total':2})
    print(index,arm,termination,len(sweeps),attempts,node_accepts,k_accepts,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    args=parser.parse_args();stage(args.index,args.arm)
