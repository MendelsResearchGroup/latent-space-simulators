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
OUT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
PARENT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_more_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_highp_autonomous_coordinate_v1 import prepare as previous_coordinate

IDS=(85,107,115)
FRAMES=(1,5,10,20,50)


def stage(index):
    if index not in IDS:raise ValueError(index)
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    if (base.sha(base.MODEL)!=protocol['ae_sha256'] or base.sha(base.MANIFEST)!=protocol['manifest_sha256'] or
        base.sha(pilot.PROP/'propagator.pt')!=protocol['propagator_sha256'] or
        base.sha(pilot.CAL/'calibration.json')!=protocol['calibration_sha256'] or
        base.sha(pilot.CAL/'calibration_paths.npz')!=protocol['calibration_paths_sha256'] or
        base.sha(ROOT/'hpc/experiments/ae40_highp_autonomous_coordinate_more_v1/protocol.json')!=protocol['parent_protocol_sha256'] or
        base.sha(PARENT/'global_freeze.json')!=protocol['parent_global_freeze_sha256'] or
        base.sha(PARENT/'frozen_designs.json')!=protocol['parent_frozen_designs_sha256'] or
        base.sha(PARENT/'physical_completion.json')!=protocol['parent_physical_completion_sha256'] or
        base.sha(PARENT/'physical_effects.csv')!=protocol['parent_effects_sha256'] or
        base.sha(PARENT/'stage'/f'network_{index:05d}.json')!=protocol['parent_stage_sha256'][str(index)]):
        raise ValueError('Frozen source/model/parent protocol changed')
    parent=json.loads((PARENT/'frozen_designs.json').read_text())
    old=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['endpoint']=='sweep60' and c['kind']=='top')
    if not old['feasible']:raise ValueError('Parent terminal design was infeasible')
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    if len(sim)!=1 or input_audit['normalized_target_frames']!=1:
        raise ValueError('Future target frames entered continuation')
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    class AutonomousRank:
        @staticmethod
        def score_edit(bundle,sim,atoms,delta,directions):
            return pilot.score('rollout',bundle,sim,atoms,delta,directions)
    rank=AutonomousRank
    if base.sha(info['network'])!=parent['networks'][str(index)]['source_network_sha256']:
        raise ValueError('Original network changed')
    rest=float(parent['networks'][str(index)]['mean_rest'])
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    if not base.feasible(info,delta,np.zeros_like(delta))[0]:raise ValueError('Parent unrounded terminal design fails original geometry')
    q0=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),directions).detach())
    q_difference=abs(q0-float(old['q_final']))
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
                          'termination':reason,'carried_terminal_before_sweep80':carried}
    termination=None
    for sweep in range(1,61):
        order,norms=previous_coordinate.rank_all(bundle,sim,info,delta,directions)
        start_q=qprev;accepted_sweep=0
        for node in order:
            if node_attempts>=9000:termination='attempt_cap';break
            chosen,row=previous_coordinate.update_node(rank,bundle,sim,info,delta,qprev,directions,node,rest)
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
        if sweep==20:snapshot('sweep80','in_progress')
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
        if small_sweeps>=2:termination='two_small_gain_sweeps';break
    if termination is None:termination='sweep_cap'
    snapshot('sweep120',termination)
    if 'sweep80' not in snapshots:
        snapshots['sweep80']=snapshots['sweep120'].copy()
        snapshots['sweep80']['carried_terminal_before_sweep80']=True
    conditions=[]
    for label in ('sweep80','sweep120'):
        state=snapshots[label];saved=state['delta'];union=np.flatnonzero(np.any(saved!=0,axis=1)).tolist()
        vectors=saved[union].copy();condition_id=f'node_low_{index:05d}_{label}_top'
        ok,reason=base.feasible(info,saved,np.zeros_like(saved))
        row={'condition_id':condition_id,'trajectory_id':index,'endpoint':label,'kind':'top','trial':-1,
             'node_ids':union,'requested_delta_xy':vectors.tolist(),'feasible':bool(ok),
             'infeasible_reason':None if ok else reason,'q_final':state['q'],
             'q_at_continuation_start':q0,'q_gain':q0-state['q'],'parent_terminal_condition_id':old['condition_id'],
             'parent_terminal_q':old['q_final'],'parent_termination':parent['networks'][str(index)]['termination'],
             'additional_node_attempts':state['node_attempts'],'total_node_attempts':int(old['total_node_attempts'])+state['node_attempts'],'additional_accepted_updates':state['accepted_total'],'total_accepted_updates':int(old['total_accepted_updates'])+state['accepted_total'],
             'additional_completed_sweeps':state['completed_sweeps'],'total_completed_sweeps':int(old['total_completed_sweeps'])+state['completed_sweeps'],'termination':state['termination'],
             'carried_terminal_before_sweep80':state['carried_terminal_before_sweep80'],
             'additional_accepted_routes':state['accepted_routes'],'distinct_moved_count':len(union),
             'achieved_max_fraction_mean_rest':float(np.linalg.norm(vectors,axis=1).max()/rest) if union else 0.0,
             'achieved_l2_fraction_mean_rest':float(np.linalg.norm(vectors)/rest),
             'parent_path_budget_fraction_mean_rest':float(old['total_path_budget_fraction_mean_rest']),
             'additional_path_budget_fraction_mean_rest':float(state['continuation_path']/rest),
             'total_path_budget_fraction_mean_rest':float(old['total_path_budget_fraction_mean_rest']+state['continuation_path']/rest)}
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
                q_round=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(actual,dtype=torch.float64),directions).detach())
                if not math.isfinite(q_round):raise ValueError('Nonfinite rounded Q')
                row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),
                    script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),
                    node_changes=node_changes,spring_changes=spring_changes,
                    rounded_q_final=q_round,rounding_q_difference=q_round-state['q'])
        conditions.append(row)
    stage_path=OUT/'stage'/f'network_{index:05d}.json'
    base.dump(stage_path,{'trajectory_id':index,'parent_study':'ae40_highp_autonomous_coordinate_more_v1',
        'parent_terminal_condition_id':old['condition_id'],'parent_terminal_stage_sha256':base.sha(PARENT/'stage'/f'network_{index:05d}.json'),
        'parent_frozen_designs_sha256':base.sha(PARENT/'frozen_designs.json'),'source_network_sha256':base.sha(info['network']),
        'source_trajectory_sha256':input_audit['target_trajectory_sha256'],'input_audit':input_audit,'original_fixed_side_indices':parent['networks'][str(index)]['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'q_at_continuation_start':q0,
        'parent_terminal_q':old['q_final'],'continuation_q_difference':q_difference,
        'q_gain_threshold':threshold,'sweeps':sweeps,'node_trace':trace,'conditions':conditions,
        'termination':termination,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':base.sha(CODE/'protocol.json')})
    base.dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,'stage_sha256':base.sha(stage_path),
        'job_id':os.getenv('PBS_JOBID'),'feasible':sum(c['feasible'] for c in conditions),'total':2})
    print(index,'sweeps',len(sweeps),'attempts',node_attempts,'accepted',accepted_total,'termination',termination,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    args=parser.parse_args()
    stage(args.index)
