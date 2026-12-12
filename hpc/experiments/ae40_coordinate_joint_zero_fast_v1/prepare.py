"""Continue all three frozen zero-K sweep240 ML states with certified geometry."""
from __future__ import annotations
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_fast_v1'
PARENT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route as old_route
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_coordinate_joint_zero_v1.route import spring_mapping,rollout_latents
from hpc.experiments.ae40_coordinate_joint_zero_v1 import export_design
from lss.engineering.incremental_geometry import IncrementalGeometryChecker
from hpc.experiments.ae40_coordinate_joint_v1 import prepare as joint

IDS=(85,107,115)
ARMS=('node_then_K_zero_fast',)
ENDPOINTS=('sweep300','sweep360')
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
    for key,path in (('ae_sha256',base.MODEL),('manifest_sha256',base.MANIFEST),
                     ('propagator_sha256',pilot.PROP/'propagator.pt'),
                     ('calibration_sha256',pilot.CAL/'calibration.json'),
                     ('calibration_paths_sha256',pilot.CAL/'calibration_paths.npz'),
                     ('absolute_k_route_sha256',ROOT/'hpc/experiments/ae40_coordinate_joint_zero_v1/route.py'),
                     ('zero_exporter_sha256',ROOT/'hpc/experiments/ae40_coordinate_joint_zero_v1/export_design.py'),
                     ('joint_optimizer_sha256',ROOT/'hpc/experiments/ae40_coordinate_joint_v1/prepare.py'),
                     ('incremental_checker_sha256',ROOT/'src/lss/engineering/incremental_geometry.py')):
        if base.sha(path)!=protocol[key]:raise ValueError(f'Pinned input changed: {key}')
    parent_manifest_path=OUT/'input_snapshot/parent_manifest.json'
    parent_manifest=json.loads(parent_manifest_path.read_text())
    copied=parent_manifest['stages'][str(index)]
    parent_stage_path=OUT/'input_snapshot'/copied['stage_path']
    receipt_path=OUT/'input_snapshot'/copied['receipt_path']
    if base.sha(parent_stage_path)!=copied['stage_sha256'] or base.sha(receipt_path)!=copied['receipt_sha256']:
        raise ValueError('Copied parent terminal changed')
    parent_stage=json.loads(parent_stage_path.read_text())
    parent_receipt=json.loads(receipt_path.read_text())
    if parent_receipt['stage_sha256']!=copied['stage_sha256'] or parent_stage['trajectory_id']!=index or \
       parent_stage['job_id']!=copied['job_id']:
        raise ValueError('Parent terminal receipt mismatch')
    old=next(c for c in parent_stage['conditions'] if c['endpoint']=='sweep240')
    if not old['feasible'] or old['total_completed_sweeps']!=copied['parent_completed_sweeps']:
        raise ValueError('Parent sweep240 unsuitable')
    parent_completed_sweeps=old['total_completed_sweeps']
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    if input_audit['normalized_target_frames']!=1:raise ValueError('Future target input')
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    bonds,mapping,k0=spring_mapping(info,sim[0]);baseline=k0.numpy();mean_k=float(baseline.mean())
    if not np.isfinite(baseline).all() or np.any(baseline<=0):raise ValueError('Invalid original K')
    lower=np.zeros_like(baseline);upper=baseline+.2*mean_k
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    by_type={typ:i for i,(_,typ) in enumerate(bonds)}
    if len(by_type)!=len(bonds):raise ValueError('Nonunique physical spring bond type')
    dk=np.zeros(len(bonds),dtype=float)
    for bond_type,value in zip(old['spring_bond_types'],old['requested_delta_k'],strict=True):
        dk[by_type[bond_type]]=float(value)
    if np.any(baseline+dk<lower-1e-12) or np.any(baseline+dk>upper+1e-12):
        raise ValueError('Parent K outside original-relative bounds')
    rest=float(parent_stage['mean_rest'])
    full_feasible=base.feasible
    ok,why=full_feasible(info,delta,np.zeros_like(delta))
    if not ok:raise ValueError(f'Parent raw delta geometry fails: {why}')
    objective=Objective(bundle,sim,info['atoms'],mapping,baseline,directions)
    q0=float(objective.score(torch.tensor(delta),torch.tensor(dk)).detach())
    parent_q_error=abs(q0-old['q_final'])
    if parent_q_error>1e-10:raise ValueError(f'Parent raw Q mismatch: {parent_q_error}')
    if base.sha(info['network'])!=parent_stage['source_network_sha256']:
        raise ValueError('Original network changed')
    checker=IncrementalGeometryChecker(info)
    parent_still_valid=checker.check(delta,np.zeros_like(delta))
    if parent_still_valid!=(True,'valid'):raise ValueError(f'Incremental checker parent parity: {parent_still_valid}')
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1:raise ValueError('Thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')
    trace=[];sweeps=[];states={};attempts=0;node_accepts=0;k_attempts=0;k_accepts=0;k_bound_hit_attempts=0
    qprev=q0;termination=None;t0=time.monotonic()
    def snapshot(label,reason,carried=False):
        states[label]={'delta':delta.copy(),'dk':dk.copy(),'q':qprev,'attempts':attempts,'node_accepts':node_accepts,
            'k_attempts':k_attempts,'k_accepts':k_accepts,'k_bound_hit_attempts':k_bound_hit_attempts,
            'completed_sweeps':len(sweeps),'objective_calls':objective.calls,'runtime_seconds':time.monotonic()-t0,
            'termination':reason,'carried':carried,'geometry_full_certifications':checker.certification_count}
    # joint.update_node calls base.feasible. Only this isolated process routes
    # node proposals through the certified checker; restore the full gate for
    # final and rounded-export validation below.
    base.feasible=lambda current_info,candidate,previous: checker.check(candidate,previous) if current_info is info else full_feasible(current_info,candidate,previous)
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
            if arm=='node_then_K_zero_fast':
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
        if sweep==60:snapshot('sweep300','in_progress')
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
    if termination is None:termination='sweep_cap'
    base.feasible=full_feasible
    snapshot('sweep360',termination)
    if 'sweep300' not in states:
        states['sweep300']=dict(states['sweep360']);states['sweep300']['carried']=True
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
            'additional_completed_sweeps':state['completed_sweeps'],'total_completed_sweeps':parent_completed_sweeps+state['completed_sweeps'],
            'nominal_total_sweep_slot':240+state['completed_sweeps'],
            'objective_calls':state['objective_calls'],'runtime_seconds':state['runtime_seconds'],
            'geometry_full_certifications':state['geometry_full_certifications'],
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
        'original_fixed_side_indices':parent_stage['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'mean_k':mean_k,
        'parent_condition_id':old['condition_id'],'parent_stage_sha256':copied['stage_sha256'],
        'parent_raw_q_error':parent_q_error,'parent_completed_sweeps':parent_completed_sweeps,
        'parent_carried_early_stop':old['carried_early_stop'],'parent_manifest_sha256':base.sha(parent_manifest_path),
        'geometry_full_certifications':checker.certification_count,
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
