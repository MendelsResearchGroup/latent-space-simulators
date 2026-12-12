"""Pristine autonomous coordinate sweeps with independent spring K updates."""
from __future__ import annotations
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_v1'
PARENT=ROOT/'notebooks/results/ae40_autonomous_improvements_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route as old_route
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_autonomous_within_joint_v1.route import spring_mapping,rollout_latents
IDS=(85,107,115)
FRAMES=(1,5,10,20,50)

class Objective:
    def __init__(self,bundle,sim,atoms,mapping,directions):
        self.bundle=bundle;self.sim=sim;self.atoms=atoms;self.mapping=mapping;self.directions=directions;self.calls=0
    def terms(self,delta,dk):
        self.calls+=1
        _,_,states=rollout_latents(self.bundle,self.sim,self.atoms,delta,dk,self.mapping,FRAMES)
        return [states[t].dot(torch.as_tensor(self.directions[str(t)],dtype=torch.float64)) for t in FRAMES]
    def score(self,delta,dk):
        return torch.stack(self.terms(delta,dk)).mean()

def rank_all(objective,info,delta,dk):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    terms=objective.terms(x,torch.tensor(dk,dtype=torch.float64))
    gradients=[torch.autograd.grad(term,x,retain_graph=i<len(terms)-1)[0].detach().numpy() for i,term in enumerate(terms)]
    norms=np.linalg.norm(np.stack(gradients),axis=2).mean(axis=0)
    if not np.isfinite(norms).all():raise ValueError('Nonfinite node rank gradient')
    movable=np.flatnonzero(~info['fixed'].detach().numpy().astype(bool)).tolist()
    return sorted(movable,key=lambda node:(-float(norms[node]),node)),norms

def node_trial(objective,info,delta,dk,qprev,node,gradient,rest):
    magnitude=float(np.linalg.norm(gradient))
    if not math.isfinite(magnitude) or magnitude<=0:return None,[]
    unit=-gradient/magnitude;attempts=[]
    for halve in range(9):
        candidate=delta.copy();candidate[node]+=.01*rest*unit/2**halve
        feasible,reason=base.feasible(info,candidate,delta);q=None
        if feasible:
            q=float(objective.score(torch.tensor(candidate,dtype=torch.float64),torch.tensor(dk,dtype=torch.float64)).detach())
            if not math.isfinite(q):raise ValueError('Nonfinite node objective')
            if q>=qprev-1e-12:reason='insufficient_q_decrease'
        accepted=bool(feasible and q is not None and q<qprev-1e-12)
        attempts.append({'halvings':halve,'geometry_feasible':bool(feasible),'accepted':accepted,'reason':reason,'q':q})
        if accepted:return {'delta':candidate,'q':q,'halvings':halve},attempts
    return None,attempts

def update_node(objective,info,delta,dk,qprev,node,rest):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    q=objective.score(x,torch.tensor(dk,dtype=torch.float64))
    gradient=torch.autograd.grad(q,x)[0].detach().numpy()[node]
    if not np.isfinite(gradient).all():raise ValueError('Nonfinite current node gradient')
    full,full_log=node_trial(objective,info,delta,dk,qprev,node,gradient,rest)
    axes={}
    if full is None:
        for axis in (0,1):
            vector=np.zeros(2);vector[axis]=gradient[axis]
            if vector[axis]:axes['xy'[axis]]=node_trial(objective,info,delta,dk,qprev,node,vector,rest)
    options=[(full['q'],0,'full',full)] if full is not None else [(v[0]['q'],i+1,key,v[0]) for i,(key,v) in enumerate(axes.items()) if v[0] is not None]
    chosen=min(options,key=lambda item:(item[0],item[1])) if options else None
    return (chosen[3] if chosen else None),{'node_id':node,'gradient_xy':gradient.tolist(),'full_attempts':full_log,
        'axis_attempts':{key:value[1] for key,value in axes.items()},'route':chosen[2] if chosen else None,'accepted':chosen is not None}

def update_k(objective,delta,dk,qprev,baseline,lower,upper,mean_k):
    k=torch.tensor(dk,dtype=torch.float64,requires_grad=True)
    q=objective.score(torch.tensor(delta,dtype=torch.float64),k)
    gradient=torch.autograd.grad(q,k)[0].detach().numpy()
    maximum=float(np.max(np.abs(gradient)))
    if not math.isfinite(maximum):raise ValueError('Nonfinite K gradient')
    attempts=[]
    if maximum<=0:return None,{'accepted':False,'reason':'zero_gradient','attempts':attempts}
    for halve in range(9):
        raw=dk-.001*mean_k*gradient/(maximum*2**halve)
        candidate=np.clip(baseline+raw,lower,upper)-baseline
        maximum_change=float(np.max(np.abs(candidate-dk)));q=None
        if maximum_change>0:
            q=float(objective.score(torch.tensor(delta,dtype=torch.float64),torch.tensor(candidate,dtype=torch.float64)).detach())
            if not math.isfinite(q):raise ValueError('Nonfinite K candidate objective')
        accepted=bool(q is not None and q<qprev-1e-12)
        attempts.append({'halvings':halve,'max_abs_step':maximum_change,'clipped':int(np.count_nonzero(np.abs(raw-candidate)>1e-14)),'q':q,'accepted':accepted})
        if accepted:return {'dk':candidate,'q':q,'halvings':halve}, {'accepted':True,'attempts':attempts}
    return None,{'accepted':False,'reason':'no_improving_bounded_step','attempts':attempts}

def stage(index):
    if index not in IDS:raise ValueError(index)
    torch.set_num_threads(4);protocol=json.loads((CODE/'protocol.json').read_text())
    for key,path in (('ae_sha256',base.MODEL),('manifest_sha256',base.MANIFEST),('propagator_sha256',pilot.PROP/'propagator.pt'),
                     ('calibration_sha256',pilot.CAL/'calibration.json'),('calibration_paths_sha256',pilot.CAL/'calibration_paths.npz'),
                     ('parent_frozen_designs_sha256',PARENT/'frozen_designs.json'),('parent_global_freeze_sha256',PARENT/'global_freeze.json'),
                     ('spring_route_sha256',ROOT/'hpc/experiments/ae40_autonomous_within_joint_v1/route.py'),
                     ('prior_focused_probe_sha256',ROOT/'notebooks/results/ae40_autonomous_within_joint_v1/probe_85.json')):
        if base.sha(path)!=protocol[key]:raise ValueError(f'Pinned input changed: {key}')
    if base.sha(PARENT/'stage'/f'network_{index:05d}_baseline.json')!=protocol['parent_baseline_stage_sha256'][str(index)]:
        raise ValueError('Parent baseline stage changed')
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    bonds,mapping,k0=spring_mapping(info,sim[0]);baseline=k0.numpy()
    zero=np.zeros_like(info['atoms']);zero_k=np.zeros(len(bonds))
    old_z,_,old_states=old_route.rollout_latents(bundle,sim,info['atoms'],torch.tensor(zero),FRAMES)
    new_z,_,new_states=rollout_latents(bundle,sim,info['atoms'],torch.tensor(zero),torch.tensor(zero_k),mapping,FRAMES)
    parity=max([float((old_z-new_z).abs().max())]+[float((old_states[t]-new_states[t]).abs().max()) for t in FRAMES])
    if parity>1e-10:raise ValueError(f'Zero-K route parity failed: {parity}')
    objective=Objective(bundle,sim,info['atoms'],mapping,directions)
    parent=json.loads((PARENT/'frozen_designs.json').read_text())
    old=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['arm']=='baseline')
    if not old['feasible'] or old['attempted_node_slots']>3000 or old['completed_sweeps']>20:raise ValueError('Parent baseline invalid')
    q0=float(objective.score(torch.tensor(zero),torch.tensor(zero_k)).detach())
    if abs(q0-old['q_initial'])>1e-10:raise ValueError('Parent initial Q mismatch')
    old_delta=np.zeros_like(zero)
    old_delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    old_q=float(objective.score(torch.tensor(old_delta),torch.tensor(zero_k)).detach())
    if abs(old_q-old['q_final'])>1e-10:raise ValueError('Parent baseline raw delta/Q parity failed')
    rest=float(np.mean([row[2] for row in info['coeff'].values()]));mean_k=float(baseline.mean())
    lower=np.maximum(.5*baseline,baseline-.2*mean_k);upper=baseline+.2*mean_k
    delta=zero.copy();dk=zero_k.copy();qprev=q0;trace=[];sweeps=[];attempts=0;node_accepts=0;k_accepts=0
    t0=time.monotonic();termination=None
    for sweep in range(1,21):
        order,norms=rank_all(objective,info,delta,dk);start_q=qprev;accepted_sweep=0;complete=True
        for node in order:
            if attempts>=3000:termination='attempt_cap';complete=False;break
            node_candidate,node_record=update_node(objective,info,delta,dk,qprev,node,rest)
            attempts+=1
            if node_candidate is not None:
                delta=node_candidate['delta'];qprev=node_candidate['q'];node_accepts+=1;accepted_sweep+=1
            k_candidate,k_record=update_k(objective,delta,dk,qprev,baseline,lower,upper,mean_k)
            if k_candidate is not None:
                dk=k_candidate['dk'];qprev=k_candidate['q'];k_accepts+=1;accepted_sweep+=1
            trace.append({'sweep':sweep,'attempt':attempts,'node':node_record,'k':k_record,'q_after':qprev})
        if not complete:break
        sweeps.append({'sweep':sweep,'attempts':len(order),'accepted_updates':accepted_sweep,'q_start':start_q,'q_end':qprev,'gain':start_q-qprev,'objective_calls':objective.calls})
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
    if termination is None:termination='sweep_cap'
    nodes=np.flatnonzero(np.any(delta!=0,axis=1)).tolist();vectors=delta[nodes]
    springs=[(i,bonds[i][1],float(dk[i])) for i in range(len(bonds)) if abs(dk[i])>1e-14]
    ok,reason=base.feasible(info,delta,np.zeros_like(delta))
    condition_id=f'node_low_{index:05d}_node_then_K_terminal'
    row={'condition_id':condition_id,'trajectory_id':index,'arm':'node_then_K','endpoint':'terminal','kind':'top','trial':-1,
        'node_ids':nodes,'requested_delta_xy':vectors.tolist(),'spring_bond_types':[bonds[i][1] for i in range(len(bonds)) if abs(dk[i])>1e-14],
        'requested_delta_k':[float(dk[i]) for i in range(len(bonds)) if abs(dk[i])>1e-14],
        'feasible':bool(ok),'infeasible_reason':None if ok else reason,'q_initial':q0,'q_final':qprev,
        'attempted_node_slots':attempts,'node_accepted':node_accepts,'k_attempts':attempts,'k_accepted':k_accepts,
        'completed_sweeps':len(sweeps),'objective_calls':objective.calls,'runtime_seconds':time.monotonic()-t0,'termination':termination,
        'max_abs_delta_k_fraction_mean_k':float(np.max(np.abs(dk))/mean_k)}
    if ok:
        lines,changes,spring_changes=base.exporter.edited_file(info,list(zip(nodes,vectors)),springs)
        rounded=np.zeros_like(delta)
        for change in changes:rounded[change['node_id']]=change['actual_delta_xy']
        valid,why=base.feasible(info,rounded,np.zeros_like(rounded))
        if not valid:row.update(feasible=False,infeasible_reason='rounded_'+why)
        else:
            for change in spring_changes:
                i=next(j for j,(_,typ) in enumerate(bonds) if typ==change['bond_type'])
                if abs(change['edited_k']-(baseline[i]+dk[i]))>1e-9 or not lower[i]-1e-9<=change['edited_k']<=upper[i]+1e-9:
                    raise ValueError('Exported K differs from bounded physical spring')
            directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
            network=directory/'network.lmp';script=directory/'in.compression'
            network.write_text(''.join(lines))
            source=info['script'].read_text()
            if source.count('run 299800')!=1:raise ValueError('Thermal script changed')
            script.write_text(source.replace('run 299800','run 10000'))
            row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),
                script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),node_changes=changes,spring_changes=spring_changes)
    path=OUT/'stage'/f'network_{index:05d}.json'
    base.dump(path,{'trajectory_id':index,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':base.sha(CODE/'protocol.json'),
        'input_audit':input_audit,'source_network_sha256':base.sha(info['network']),'source_trajectory_sha256':input_audit['target_trajectory_sha256'],
        'original_fixed_side_indices':parent['networks'][str(index)]['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'mean_k':mean_k,'physical_spring_count':len(bonds),
        'zero_k_route_parity':parity,'parent_baseline_condition_id':old['condition_id'],'parent_baseline_q_initial':old['q_initial'],
        'parent_baseline_raw_q_parity_abs_error':abs(old_q-old['q_final']),
        'sweeps':sweeps,'trace':trace,'condition':row,'termination':termination})
    base.dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,'stage_sha256':base.sha(path),
        'job_id':os.getenv('PBS_JOBID'),'feasible':int(row['feasible']),'total':1})
    print(index,termination,attempts,node_accepts,k_accepts,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    stage(parser.parse_args().index)
