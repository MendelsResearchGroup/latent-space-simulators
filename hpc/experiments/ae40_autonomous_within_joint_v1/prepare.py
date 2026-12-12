"""Pristine autonomous group exhaustion with between, within-rank and joint K arms."""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/ae40_autonomous_within_joint_v1'
BASELINE = ROOT / 'notebooks/results/ae40_highp_autonomous_exhaust_v1'
IDS = (85, 107, 115)
FRAMES = (1,5,10,20,50)
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'tools/analysis'), str(CODE)]
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route as old_route
from hpc.experiments.ae40_highp_autonomous_exhaust_v1 import prepare as exhaust
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as prior
from graph_utils import directional_side_indices_from_box
from hpc.experiments.ae40_autonomous_within_joint_v1.route import rollout_latents, spring_mapping


def between_terms(bundle, sim, atoms, delta, dk, mapping, directions):
    _, _, states = rollout_latents(bundle, sim, atoms, delta, dk, mapping, FRAMES)
    return [states[t].dot(torch.as_tensor(directions[str(t)],dtype=torch.float64)) for t in FRAMES]


def score(bundle, sim, atoms, delta, dk, mapping, directions):
    return torch.stack(between_terms(bundle, sim, atoms, delta, dk, mapping, directions)).mean()


def original_tangents(bundle, sim, atoms, mapping, n_springs):
    zero = torch.zeros((len(atoms),2),dtype=torch.float64)
    dk = torch.zeros(n_springs,dtype=torch.float64)
    z0, _, states = rollout_latents(bundle,sim,atoms,zero,dk,mapping,tuple(range(1,51)))
    tangent = {}
    for t in FRAMES:
        v = states[t]-(z0 if t==1 else states[t-1])
        norm = float(v.norm())
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f'Original autonomous tangent undefined at {t}')
        tangent[t] = (v/norm).detach()
    return tangent


def rank_group(arm,bundle,sim,info,delta,dk,mapping,directions,tangents,retired,count):
    x = torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    if arm=='within_rank':
        z0,_,states=rollout_latents(bundle,sim,info['atoms'],x,
                                    torch.tensor(dk),mapping,FRAMES)
        terms=[(states[t]-z0).dot(tangents[t]) for t in FRAMES]
    else:
        terms=between_terms(bundle,sim,info['atoms'],x,torch.tensor(dk),mapping,directions)
    gradients=[torch.autograd.grad(term,x,retain_graph=i<len(terms)-1)[0].detach().numpy()
               for i,term in enumerate(terms)]
    norms=np.linalg.norm(np.stack(gradients),axis=2).mean(axis=0)
    if not np.isfinite(norms).all(): raise ValueError('Nonfinite node importance')
    movable=np.flatnonzero(~info['fixed'].detach().cpu().numpy().astype(bool)).tolist()
    remaining=[n for n in movable if n not in retired]
    return sorted(remaining,key=lambda n:(-float(norms[n]),n))[:count],norms


def finite_difference_checks(bundle,sim,info,mapping,directions,baseline):
    zero=np.zeros_like(info['atoms']); z_k=np.zeros(len(baseline))
    x=torch.tensor(zero,dtype=torch.float64,requires_grad=True)
    k=torch.tensor(z_k,dtype=torch.float64,requires_grad=True)
    q=score(bundle,sim,info['atoms'],x,k,mapping,directions)
    gx,gk=torch.autograd.grad(q,(x,k))
    movable=np.flatnonzero(~info['fixed'].detach().cpu().numpy().astype(bool))
    node=max(movable,key=lambda i:float(gx[i].norm()))
    axis=int(torch.argmax(gx[node].abs()))
    spring=int(torch.argmax(gk.abs()))
    checks={}
    for name,analytic in (('node',float(gx[node,axis])),('spring_k',float(gk[spring]))):
        ladder=[]
        for eps in ((1e-3,5e-4,2.5e-4) if name=='node' else (1e-4,5e-5,2.5e-5)):
            xp=zero.copy();xm=zero.copy();kp=z_k.copy();km=z_k.copy()
            if name=='node': xp[node,axis]+=eps;xm[node,axis]-=eps
            else: kp[spring]+=eps;km[spring]-=eps
            plus=float(score(bundle,sim,info['atoms'],torch.tensor(xp),torch.tensor(kp),mapping,directions))
            minus=float(score(bundle,sim,info['atoms'],torch.tensor(xm),torch.tensor(km),mapping,directions))
            numeric=(plus-minus)/(2*eps)
            if not math.isfinite(numeric) or abs(numeric-analytic)>max(1e-4,.05*abs(analytic)):
                raise ValueError(f'{name} gradient check failed: {analytic} vs {numeric}')
            ladder.append({'epsilon':eps,'numeric':numeric})
        checks[name]={'analytic':analytic,'ladder':ladder,'index':int(node if name=='node' else spring),
                      'axis':axis if name=='node' else None}
    return checks


def optimize(arm,bundle,sim,info,mapping,baseline,directions,tangents,rest,attempt_cap):
    delta=np.zeros_like(info['atoms']);dk=np.zeros(len(baseline))
    q0=float(score(bundle,sim,info['atoms'],torch.tensor(delta),torch.tensor(dk),mapping,directions))
    qprev=q0
    movable=np.flatnonzero(~info['fixed'].detach().cpu().numpy().astype(bool)).tolist()
    count=math.ceil(.05*len(movable)); retired=set(); retired_groups=[]; trace=[]; history=[]
    support,norms=rank_group(arm,bundle,sim,info,delta,dk,mapping,directions,tangents,retired,count)
    initial_support=support.copy(); visited=set(support)
    history.append({'start_attempt':1,'support':support.copy(),'retired_before':0,
                    'ranking':'within_original_tangent_gradient_norm' if arm=='within_rank' else 'between_gradient_norm',
                    'selected_scores':[float(norms[n]) for n in support]})
    first_gain=None; streak=0; attempts=0; node_accepts=0; k_accepts=0
    node_budget=0.;k_path_budget=0.; k_clipped=0; k_blocked=0
    mean_k=float(baseline.mean()); lower=np.maximum(.5*baseline,baseline-.2*mean_k);upper=baseline+.2*mean_k
    if not (np.isfinite(baseline).all() and (baseline>0).all()):raise ValueError('Invalid original K')
    def retire(reason):
        nonlocal support,norms,first_gain,streak
        retired.update(support);visited.update(support)
        retired_groups.append({'support':support.copy(),'reason':reason,'after_attempt':attempts,
            'after_accepted':node_accepts,'first_positive_gain':first_gain,'low_gain_streak':streak})
        if len(retired)==len(movable): support=[]
        else:
            support,norms=rank_group(arm,bundle,sim,info,delta,dk,mapping,directions,tangents,retired,count)
            visited.update(support)
            history.append({'start_attempt':attempts+1,'support':support.copy(),'retired_before':len(retired),
                'ranking':'within_original_tangent_gradient_norm' if arm=='within_rank' else 'between_gradient_norm',
                'selected_scores':[float(norms[n]) for n in support]})
        first_gain=None;streak=0
    while support and attempts<attempt_cap:
        x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
        q=score(bundle,sim,info['atoms'],x,torch.tensor(dk),mapping,directions)
        gradient=torch.autograd.grad(q,x)[0].detach().numpy()
        direction=np.zeros_like(delta);direction[support]=gradient[support]
        maximum=float(np.linalg.norm(direction[support],axis=1).max())
        if not math.isfinite(maximum):raise ValueError('Nonfinite group gradient')
        if maximum<=0:
            retire('zero_gradient');continue
        direction=-direction/maximum
        attempts+=1;oldq=qprev;node_tries=[];node_accepted=False
        for halve in range(9):
            candidate=delta+(.01*rest/2**halve)*direction
            ok,reason=prior.feasible(info,candidate,delta);qc=None
            if ok:
                qc=float(score(bundle,sim,info['atoms'],torch.tensor(candidate),torch.tensor(dk),mapping,directions))
                if not math.isfinite(qc):ok=False;reason='nonfinite_q'
                elif qc>qprev+1e-12:ok=False;reason='ml_q_increase'
            node_tries.append({'halvings':halve,'feasible':bool(ok),'reason':reason,'q':qc})
            if ok:
                delta=candidate;qprev=qc;node_accepted=True;node_accepts+=1
                node_budget+=.01*rest/2**halve;break
        gain=oldq-qprev if node_accepted else None
        if node_accepted:first_gain,streak,threshold=prior.gain_state(first_gain,streak,gain)
        else:threshold=max(1e-12,.01*(first_gain or 0.))
        retirement=None
        if not node_accepted:retirement=prior.blocked_reason(node_tries)
        elif streak>=5:retirement='plateau'
        k_step={'attempted':arm=='joint','accepted':False}
        if arm=='joint':
            kt=torch.tensor(dk,dtype=torch.float64,requires_grad=True)
            kq=score(bundle,sim,info['atoms'],torch.tensor(delta),kt,mapping,directions)
            kg=torch.autograd.grad(kq,kt)[0].detach().numpy()
            maxg=float(np.max(np.abs(kg)))
            if not math.isfinite(maxg):raise ValueError('Nonfinite physical K gradient')
            k_tries=[]
            if maxg>0:
                for halve in range(9):
                    raw=dk-(.001*mean_k/2**halve)*kg/maxg
                    candidate=np.clip(baseline+raw,lower,upper)-baseline
                    clipped=int(np.count_nonzero(np.abs(candidate-raw)>1e-14))
                    moved=float(np.max(np.abs(candidate-dk)))
                    qc=None;accepted=False
                    if moved>0:
                        qc=float(score(bundle,sim,info['atoms'],torch.tensor(delta),torch.tensor(candidate),mapping,directions))
                        accepted=math.isfinite(qc) and qc<qprev-1e-12
                    k_tries.append({'halvings':halve,'clipped_springs':clipped,'max_step':moved,'q':qc,'accepted':accepted})
                    if accepted:
                        k_path_budget+=moved;k_clipped+=clipped;dk=candidate;qprev=qc;k_accepts+=1
                        k_step={'attempted':True,'accepted':True,'halvings':halve,'clipped_springs':clipped,
                                'max_step':moved,'q':qc};break
            if not k_step['accepted']:
                k_blocked+=1;k_step['tries']=k_tries
        trace.append({'attempt':attempts,'support':support.copy(),'node_accepted':node_accepted,
            'node_attempts':node_tries,'node_gain':gain,'node_q_after':oldq-gain if gain is not None else oldq,
            'q':qprev,'plateau_threshold':threshold,'low_gain_streak':streak,'retirement':retirement,
            'k_step':k_step})
        if retirement:retire(retirement)
        if attempts%25==0 or not support:
            prior.dump(OUT/f'progress_{info["index"]:05d}_{arm}.json',{'trajectory_id':info['index'],
                'arm':arm,'attempt_count':attempts,'node_accepted':node_accepts,'k_accepted':k_accepts,
                'groups_retired':len(retired_groups),'q':qprev})
    return {'delta':delta,'dk':dk,'q0':q0,'q_final':qprev,'attempt_count':attempts,
        'node_accepted':node_accepts,'k_accepted':k_accepts,'termination':'exhausted' if not support else 'budget_limited',
        'initial_support':initial_support,'support_history':history,'retired_groups':retired_groups,
        'retired_node_ids':sorted(retired),'nodes_visited_count':len(visited),'trace':trace,
        'path_budget_fraction_mean_rest':node_budget/rest,'k_path_budget_fraction_mean_k':k_path_budget/mean_k,
        'k_clipped_springs_cumulative':k_clipped,'k_blocked_attempts':k_blocked,
        'k_max_abs_fraction_mean_k':float(np.max(np.abs(dk))/mean_k)}


def stage(index,probe=False):
    if index not in IDS:raise ValueError(index)
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    if protocol['ids']!=list(IDS) or protocol['attempt_cap']!=1000 or protocol['arms']!=['between','within_rank','joint']:
        raise ValueError('Frozen experiment scope changed')
    for path,key in ((prior.MODEL,'ae_sha256'),(pilot.PROP/'propagator.pt','propagator_sha256'),
                     (prior.MANIFEST,'manifest_sha256'),(pilot.CAL/'calibration.json','calibration_sha256'),
                     (pilot.CAL/'calibration_paths.npz','calibration_paths_sha256')):
        if prior.sha(path)!=protocol[key]:raise ValueError(f'Frozen input changed: {path}')
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    if len(sim)!=1 or input_audit['normalized_target_frames']!=1:raise ValueError('Future target entered input')
    script=info['script'].read_text()
    required=('timestep 0.01','fix compression all deform 1 x erate -1e-05 units box remap x',
              'dump trajectory all custom 200','run 299800')
    if any(script.count(token)!=1 for token in required):raise ValueError('Original compression changed')
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    bonds,mapping,baseline=spring_mapping(info,sim[0]);baseline=baseline.numpy()
    mapping_baseline_error=float(np.max(np.abs(sim[0].reference_context_edge_attr[:,3].numpy()-baseline[mapping.numpy()])))
    zero=np.zeros_like(info['atoms']);zero_k=np.zeros(len(bonds))
    old_z,_,old_states=old_route.rollout_latents(bundle,sim,info['atoms'],torch.tensor(zero),FRAMES)
    z,_,states=rollout_latents(bundle,sim,info['atoms'],torch.tensor(zero),torch.tensor(zero_k),mapping,FRAMES)
    route_error=max([float((z-old_z).abs().max())]+[float((states[t]-old_states[t]).abs().max()) for t in FRAMES])
    if route_error>1e-10:raise ValueError(f'Zero K rollout parity failed: {route_error}')
    tangents=original_tangents(bundle,sim,info['atoms'],mapping,len(bonds))
    checks=finite_difference_checks(bundle,sim,info,mapping,directions,baseline)
    if probe:
        prior.dump(OUT/f'probe_{index}.json',{'route_zero_k_max_abs_error':route_error,
            'gradient_checks':checks,'input_audit':input_audit,'physical_springs':len(bonds),'physical_graph_k_max_abs_error':mapping_baseline_error})
        return
    rest=float(np.mean([row[2] for row in info['coeff'].values()]))
    rows=[];results={}
    for arm in protocol['arms']:
        result=optimize(arm,bundle,sim,info,mapping,baseline,directions,tangents,rest,protocol['attempt_cap'])
        delta=result.pop('delta');dk=result.pop('dk');results[arm]=result
        nodes=np.flatnonzero(np.any(delta!=0,axis=1)).tolist();vectors=delta[nodes]
        springs=[(i,bonds[i][1],float(dk[i])) for i in range(len(bonds)) if abs(dk[i])>1e-14]
        ok,reason=prior.feasible(info,delta,np.zeros_like(delta))
        condition_id=f'node_low_{index:05d}_{arm}_terminal'
        row={'condition_id':condition_id,'trajectory_id':index,'arm':arm,'endpoint':'terminal',
            'node_ids':nodes,'requested_delta_xy':vectors.tolist(),
            'spring_bond_types':[bonds[i][1] for i in range(len(bonds)) if abs(dk[i])>1e-14],
            'requested_delta_k':[float(dk[i]) for i in range(len(bonds)) if abs(dk[i])>1e-14],
            'feasible':bool(ok),'infeasible_reason':None if ok else reason,'q0':result['q0'],
            'q_final':result['q_final'],'q_gain':result['q0']-result['q_final'],
            'attempt_count':result['attempt_count'],'node_accepted':result['node_accepted'],
            'k_accepted':result['k_accepted'],'termination':result['termination'],
            'distinct_moved_count':len(nodes),'mean_rest':rest,'groups_retired':len(result['retired_groups']),
            'nodes_visited_count':result['nodes_visited_count'],
            'path_budget_fraction_mean_rest':result['path_budget_fraction_mean_rest'],
            'k_path_budget_fraction_mean_k':result['k_path_budget_fraction_mean_k'],
            'k_max_abs_fraction_mean_k':result['k_max_abs_fraction_mean_k'],
            'k_clipped_springs_cumulative':result['k_clipped_springs_cumulative'],
            'k_blocked_attempts':result['k_blocked_attempts']}
        if ok:
            lines,node_changes,spring_changes=prior.exporter.edited_file(info,list(zip(nodes,vectors)),springs)
            actual=np.zeros_like(delta)
            for change in node_changes:actual[change['node_id']]=change['actual_delta_xy']
            rounded_ok,rounded_reason=prior.feasible(info,actual,np.zeros_like(delta))
            if not rounded_ok:row.update(feasible=False,infeasible_reason='rounded_'+rounded_reason)
            else:
                for change in spring_changes:
                    typ=change['bond_type'];i=next(j for j,(_,t) in enumerate(bonds) if t==typ)
                    target=baseline[i]+dk[i]
                    lower=max(.5*baseline[i],baseline[i]-.2*baseline.mean());upper=baseline[i]+.2*baseline.mean()
                    if abs(change['edited_k']-target)>1e-9 or not lower-1e-9<=change['edited_k']<=upper+1e-9:
                        raise ValueError('Rounded K export violates physical mapping/bounds')
                directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
                network=directory/'network.lmp';run_script=directory/'in.compression'
                network.write_text(''.join(lines));run_script.write_text(script.replace('run 299800','run 10000'))
                row.update(network_path=str(network.relative_to(OUT)),network_sha256=prior.sha(network),
                    script_path=str(run_script.relative_to(OUT)),script_sha256=prior.sha(run_script),
                    node_changes=node_changes,spring_changes=spring_changes)
        rows.append(row)
    parent_path=BASELINE/'stage'/f'network_{index:05d}.json'
    if prior.sha(parent_path)!=protocol['parent_stage_sha256'][str(index)]:
        raise ValueError('Pinned parent stage changed')
    parent=json.loads(parent_path.read_text())
    terminal=next(c for c in parent['conditions'] if c['endpoint']=='terminal')
    expected=np.zeros_like(info['atoms'])
    for node,vector in zip(terminal['node_ids'],terminal['requested_delta_xy']):expected[node]=vector
    actual=np.zeros_like(expected)
    for node,vector in zip(rows[0]['node_ids'],rows[0]['requested_delta_xy']):actual[node]=vector
    parity={'parent_stage_sha256':prior.sha(parent_path),
            'max_abs_delta_difference':float(np.max(np.abs(expected-actual))),
            'abs_q_difference':abs(terminal['q_final']-rows[0]['q_final']),
            'attempt_difference':abs(terminal['attempt_count']-rows[0]['attempt_count'])}
    if max(parity['max_abs_delta_difference'],parity['abs_q_difference'])>1e-10 or parity['attempt_difference']:
        raise ValueError(f'Between arm failed frozen exhaust parity: {parity}')
    stage_path=OUT/'stage'/f'network_{index:05d}.json'
    prior.dump(stage_path,{'trajectory_id':index,'job_id':os.getenv('PBS_JOBID'),
        'protocol_sha256':prior.sha(CODE/'protocol.json'),'input_audit':input_audit,
        'source_network_sha256':prior.sha(info['network']),
        'source_trajectory_sha256':input_audit['target_trajectory_sha256'],
        'original_fixed_side_indices':{key:sorted(map(int,value)) for key,value in
            directional_side_indices_from_box(torch.load(info['record']['trajectory_path'],map_location='cpu',weights_only=False)[0],quantile=.1).items()},
        'thermal_seed':info['record']['thermal_seed'],'directions':directions,
        'schedule':{str(t):2e-5*t for t in FRAMES},'physical_spring_count':len(bonds),
        'route_zero_k_max_abs_error':route_error,'physical_graph_k_max_abs_error':mapping_baseline_error,'gradient_checks':checks,
        'original_tangents':{str(t):tangents[t].tolist() for t in FRAMES},
        'between_parity':parity,'conditions':rows,'arms':results})
    prior.dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,
        'stage_sha256':prior.sha(stage_path),'job_id':os.getenv('PBS_JOBID'),
        'feasible':sum(c['feasible'] for c in rows),'total':3})
    print(index,'feasible',sum(c['feasible'] for c in rows),'between parity',parity,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args();stage(args.index,args.probe)
