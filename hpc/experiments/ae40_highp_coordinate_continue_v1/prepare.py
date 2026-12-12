"""Continue frozen high-initial-p terminal ML designs by node-wise coordinate descent."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_highp_coordinate_continue_v1'
PARENT=ROOT/'notebooks/results/ae40_matched_inter_exhaust_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from independent_route import latent

IDS=(85,87,89,94,95,96,102,106,107,113,115,117)
FRAMES=(1,5,10,20,50)


def rank_all(bundle,sim,info,delta,directions):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    zero_k=torch.zeros(sim[0].edge_index.shape[1],dtype=torch.float64)
    gradients=[]
    for frame in FRAMES:
        direction=torch.as_tensor(directions[str(frame)],dtype=torch.float64)
        score=latent(bundle,sim,info['atoms'],x,zero_k,frame).dot(direction)
        gradients.append(torch.autograd.grad(score,x)[0].detach().numpy())
    norms=np.linalg.norm(np.stack(gradients),axis=2).mean(axis=0)
    fixed=info['fixed'].detach().cpu().numpy().astype(bool)
    movable=np.flatnonzero(~fixed).tolist()
    if not np.isfinite(norms).all():raise ValueError('Nonfinite ranking gradient')
    return sorted(movable,key=lambda node:(-float(norms[node]),node)),norms


def direction_trial(rank,bundle,sim,info,delta,qprev,directions,node,vector,rest):
    magnitude=float(np.linalg.norm(vector))
    if magnitude<=0 or not math.isfinite(magnitude):return None,[]
    unit=-vector/magnitude
    attempts=[]
    for halve in range(9):
        candidate=delta.copy()
        candidate[node]+=(.01*rest/(2**halve))*unit
        geometry,reason=base.feasible(info,candidate,delta)
        q=None
        if geometry:
            q=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(candidate,dtype=torch.float64),directions).detach())
            if not math.isfinite(q):raise ValueError('Nonfinite candidate Q')
            if q>=qprev-1e-12:reason='insufficient_q_decrease'
        accepted=bool(geometry and q<qprev-1e-12)
        attempts.append({'halvings':halve,'geometry_feasible':bool(geometry),'accepted':accepted,'reason':reason,'q':q})
        if accepted:return {'delta':candidate,'q':q,'halvings':halve},attempts
    return None,attempts


def update_node(rank,bundle,sim,info,delta,qprev,directions,node,rest,probe_axis=False):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    q=rank.score_edit(bundle,sim,info['atoms'],x,directions)
    gradient=torch.autograd.grad(q,x)[0].detach().numpy()[node]
    if not np.isfinite(gradient).all():raise ValueError('Nonfinite current node gradient')
    full,full_attempts=direction_trial(rank,bundle,sim,info,delta,qprev,directions,node,gradient,rest)
    axis_trials={}
    if full is None or probe_axis:
        for axis in (0,1):
            vector=np.zeros(2);vector[axis]=gradient[axis]
            if vector[axis]==0:continue
            candidate,attempts=direction_trial(rank,bundle,sim,info,delta,qprev,directions,node,vector,rest)
            axis_trials['xy'[axis]]={'candidate':candidate,'attempts':attempts}
    if full is not None:
        chosen=full;route='full'
    else:
        options=[(v['candidate']['q'],i,v['candidate']) for i,k in enumerate(('x','y'))
                 if (v:=axis_trials.get(k)) and v['candidate'] is not None]
        if options:
            _,which,chosen=min(options,key=lambda item:(item[0],item[1]));route='xy'[which]
        else:chosen=None;route=None
    record={'node_id':node,'gradient_xy':gradient.tolist(),'full_attempts':full_attempts,
            'axis_attempts':{k:v['attempts'] for k,v in axis_trials.items()},
            'route':route,'accepted':chosen is not None,'q_before':qprev,
            'q_after':chosen['q'] if chosen else qprev,
            'halvings':chosen['halvings'] if chosen else None}
    return chosen,record


def stage(index,probe=False):
    if index not in IDS:raise ValueError(index)
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    if base.sha(base.MODEL)!=protocol['model_sha256'] or base.sha(base.MANIFEST)!=protocol['manifest_sha256'] or \
       base.sha(PARENT/'frozen_designs.json')!=protocol['parent_frozen_designs_sha256'] or \
       base.sha(PARENT/'global_freeze.json')!=protocol['parent_global_freeze_sha256']:
        raise ValueError('Frozen source/model/parent changed')
    parent=json.loads((PARENT/'frozen_designs.json').read_text())
    old=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['endpoint']=='terminal' and c['kind']=='top')
    if not old['feasible']:raise ValueError('Parent terminal design was infeasible')
    name,rank_parent=base.parent_for(index)
    rank=base.old_rank if index<90 else base.new_rank
    selection_path=rank_parent/'stage1'/f'network_{index:05d}'/'selection.json'
    selection=json.loads(selection_path.read_text())
    if base.sha(selection_path)!=parent['networks'][str(index)]['selection_sha256']:raise ValueError('Selection changed')
    info,bundle,sim=rank.load_rank_inputs(index)
    if base.sha(info['network'])!=parent['networks'][str(index)]['source_network_sha256']:raise ValueError('Original network changed')
    rest=float(parent['networks'][str(index)]['mean_rest'])
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    if not base.feasible(info,delta,np.zeros_like(delta))[0]:raise ValueError('Parent unrounded terminal design fails original geometry')
    q0=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),selection['directions']).detach())
    q_difference=abs(q0-float(old['conditional_ae_q']))
    if q_difference>1e-10:raise ValueError(f'Parent continuation Q mismatch: {q_difference}')
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1 or source_script.count('run 20000')!=1:raise ValueError('Thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')
    qprev=q0;trace=[];sweeps=[];new_path=0.0;node_attempts=0;accepted_total=0;routes={'full':0,'x':0,'y':0}
    snapshots={};small_sweeps=0
    threshold=max(1e-10,1e-6*abs(q0))
    def snapshot(label,reason,carried=False):
        snapshots[label]={'delta':delta.copy(),'q':qprev,'node_attempts':node_attempts,'accepted_total':accepted_total,
                          'completed_sweeps':len(sweeps),'continuation_path':new_path,'accepted_routes':routes.copy(),
                          'termination':reason,'carried_terminal_before_sweep5':carried}
    if probe:
        order,norms=rank_all(bundle,sim,info,delta,selection['directions'])
        checked=[]
        for node in order[:2]:
            chosen,row=update_node(rank,bundle,sim,info,delta,qprev,selection['directions'],node,rest,probe_axis=True)
            checked.append(row)
            if chosen is not None:delta=chosen['delta'];qprev=chosen['q']
        base.dump(OUT/'local_probe_id107.json',{'trajectory_id':index,'parent_terminal_condition_id':old['condition_id'],
            'parent_terminal_stage_sha256':base.sha(PARENT/'stage'/f'network_{index:05d}.json'),
            'continuation_q':q0,'parent_conditional_ae_q':old['conditional_ae_q'],'q_difference':q_difference,
            'first_two_ranked_nodes':order[:2],'first_two_mean_gradient_norms':[float(norms[n]) for n in order[:2]],
            'checked':checked,'q_after_two':qprev,'protocol_sha256':base.sha(CODE/'protocol.json')})
        print(index,'probe nodes',order[:2],'q_difference',q_difference,'routes',[r['route'] for r in checked],flush=True)
        return
    termination=None
    for sweep in range(1,21):
        order,norms=rank_all(bundle,sim,info,delta,selection['directions'])
        start_q=qprev;accepted_sweep=0
        for node in order:
            if node_attempts>=3000:termination='attempt_cap';break
            chosen,row=update_node(rank,bundle,sim,info,delta,qprev,selection['directions'],node,rest)
            node_attempts+=1;row['sweep']=sweep;row['attempt']=node_attempts;trace.append(row)
            if chosen is not None:
                delta=chosen['delta'];qprev=chosen['q'];accepted_sweep+=1;accepted_total+=1
                routes[row['route']]+=1;new_path+=.01*rest/(2**chosen['halvings'])
        if termination=='attempt_cap':break
        gain=start_q-qprev
        small_sweeps=small_sweeps+1 if gain<=threshold else 0
        sweeps.append({'sweep':sweep,'nodes_ranked':len(order),'top_ranked_node':order[0],
                       'top_mean_frame_gradient_norm':float(norms[order[0]]),'attempts':len(order),
                       'accepted':accepted_sweep,'q_start':start_q,'q_end':qprev,'gain':gain,'small_gain_streak':small_sweeps})
        if sweep==5:snapshot('sweep5','in_progress')
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
        if small_sweeps>=2:termination='two_small_gain_sweeps';break
    if termination is None:termination='sweep_cap'
    snapshot('terminal',termination)
    if 'sweep5' not in snapshots:
        snapshots['sweep5']=snapshots['terminal'].copy()
        snapshots['sweep5']['carried_terminal_before_sweep5']=True
    conditions=[]
    for label in ('sweep5','terminal'):
        state=snapshots[label];saved=state['delta'];union=np.flatnonzero(np.any(saved!=0,axis=1)).tolist()
        vectors=saved[union].copy();condition_id=f'node_low_{index:05d}_{label}_top'
        ok,reason=base.feasible(info,saved,np.zeros_like(saved))
        row={'condition_id':condition_id,'trajectory_id':index,'endpoint':label,'kind':'top','trial':-1,
             'node_ids':union,'requested_delta_xy':vectors.tolist(),'feasible':bool(ok),
             'infeasible_reason':None if ok else reason,'conditional_ae_q':state['q'],
             'q_at_continuation_start':q0,'q_gain':q0-state['q'],'parent_terminal_condition_id':old['condition_id'],
             'parent_terminal_q':old['conditional_ae_q'],'parent_termination':parent['networks'][str(index)]['termination'],
             'node_attempts':state['node_attempts'],'accepted_updates':state['accepted_total'],
             'completed_sweeps':state['completed_sweeps'],'termination':state['termination'],
             'carried_terminal_before_sweep5':state['carried_terminal_before_sweep5'],
             'accepted_routes':state['accepted_routes'],'distinct_moved_count':len(union),
             'achieved_max_fraction_mean_rest':float(np.linalg.norm(vectors,axis=1).max()/rest) if union else 0.0,
             'achieved_l2_fraction_mean_rest':float(np.linalg.norm(vectors)/rest),
             'parent_path_budget_fraction_mean_rest':float(old['path_budget_fraction_mean_rest']),
             'continuation_path_budget_fraction_mean_rest':float(state['continuation_path']/rest),
             'total_path_budget_fraction_mean_rest':float(old['path_budget_fraction_mean_rest']+state['continuation_path']/rest)}
        if ok:
            lines,node_changes,spring_changes=base.exporter.edited_file(info,list(zip(union,vectors)),[])
            actual=np.zeros_like(saved)
            for change in node_changes:actual[change['node_id']]=change['actual_delta_xy']
            rounded_ok,rounded_reason=base.feasible(info,actual,np.zeros_like(saved))
            if not rounded_ok:row.update(feasible=False,infeasible_reason='rounded_'+rounded_reason)
            else:
                directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
                network=directory/'network.lmp';script=directory/'in.compression'
                network.write_text(''.join(lines));script.write_text(script_text)
                if any(abs(c['edited_k']-c['original_k'])>1e-10 for c in spring_changes):raise ValueError('K changed')
                q_round=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(actual,dtype=torch.float64),selection['directions']).detach())
                if not math.isfinite(q_round):raise ValueError('Nonfinite rounded Q')
                row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),
                    script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),
                    node_changes=node_changes,spring_changes=spring_changes,
                    rounded_conditional_ae_q=q_round,rounding_q_difference=q_round-state['q'])
        conditions.append(row)
    stage_path=OUT/'stage'/f'network_{index:05d}.json'
    base.dump(stage_path,{'trajectory_id':index,'parent_study':'ae40_matched_inter_exhaust_v1',
        'parent_terminal_condition_id':old['condition_id'],'parent_terminal_stage_sha256':base.sha(PARENT/'stage'/f'network_{index:05d}.json'),
        'parent_frozen_designs_sha256':base.sha(PARENT/'frozen_designs.json'),'source_network_sha256':base.sha(info['network']),
        'selection_sha256':base.sha(selection_path),'original_fixed_side_indices':parent['networks'][str(index)]['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'q_at_continuation_start':q0,
        'parent_conditional_ae_q':old['conditional_ae_q'],'continuation_q_difference':q_difference,
        'q_gain_threshold':threshold,'sweeps':sweeps,'node_trace':trace,'conditions':conditions,
        'termination':termination,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':base.sha(CODE/'protocol.json')})
    base.dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,'stage_sha256':base.sha(stage_path),
        'job_id':os.getenv('PBS_JOBID'),'feasible':sum(c['feasible'] for c in conditions),'total':2})
    print(index,'sweeps',len(sweeps),'attempts',node_attempts,'accepted',accepted_total,'termination',termination,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--probe-two-nodes',action='store_true');args=parser.parse_args()
    stage(args.index,args.probe_two_nodes)
