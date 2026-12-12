"""Freeze regradient node edits and matched final-vector controls, without physics."""
from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_matched_inter_exhaust_v1'
DOSE=ROOT/'hpc/experiments/ae40_matched_inter_dose_v1'
sys.path[:0]=[str(CODE),str(DOSE),str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),str(ROOT/'tools/analysis'),str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_fixedk40'),str(ROOT/'hpc/experiments/ae40_matched_inter_direction_v1')]
from common import sha,dump,load_module,parent_for,MANIFEST,MODEL
old_rank=load_module('iter_rank_old',ROOT/'hpc/experiments/ae40_matched_inter_direction_v1/rank.py')
new_rank=load_module('iter_rank_new',ROOT/'hpc/experiments/ae40_matched_inter_direction_expand30_v1/rank.py')
exporter=load_module('iter_export',ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10/export_design.py')
fixed=load_module('iter_fixed',ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/prepare.py')
from lss.engineering.geometry import model_geometry
from independent_route import latent

PARENT=ROOT/'notebooks/results/ae40_matched_inter_iterative_v1'
FRAMES=(1,5,10,20,50)

def rerank(bundle,sim,info,delta,directions,retired):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    zero_k=torch.zeros(sim[0].edge_index.shape[1],dtype=torch.float64)
    gradients=[]
    for frame in FRAMES:
        d=torch.as_tensor(directions[str(frame)],dtype=torch.float64)
        score=latent(bundle,sim,info['atoms'],x,zero_k,frame).dot(d)
        gradients.append(torch.autograd.grad(score,x)[0].detach().numpy())
    magnitudes=np.linalg.norm(np.stack(gradients),axis=2).mean(axis=0)
    fixed_mask=info['fixed'].detach().cpu().numpy().astype(bool)
    movable=np.flatnonzero(~fixed_mask).tolist()
    count=math.ceil(.05*len(movable))
    remaining=[n for n in movable if n not in retired]
    nodes=sorted(remaining,key=lambda n:(-float(magnitudes[n]),n))[:count]
    if not np.isfinite(magnitudes).all() or len(nodes)!=min(count,len(remaining)):raise ValueError('Invalid rerank')
    return nodes,magnitudes

def random_fields(index,endpoint_code,info,delta):
    fixed_mask=info['fixed'].detach().cpu().numpy().astype(bool)
    movable=np.flatnonzero(~fixed_mask)
    field=delta[movable]
    rng=np.random.default_rng(20261103+index+10000*endpoint_code)
    return movable.tolist(),[field[rng.permutation(len(movable))].copy() for _ in range(10)]

def gain_state(first_positive_gain,low_gain_streak,gain):
    if gain>0 and first_positive_gain is None:first_positive_gain=gain
    threshold=max(1e-12,.01*(first_positive_gain or 0.0))
    low_gain_streak=low_gain_streak+1 if gain<=threshold else 0
    return first_positive_gain,low_gain_streak,threshold

def blocked_reason(attempts):
    return 'ml_blocked' if any(a['reason'] in ('ml_q_increase','nonfinite_q') for a in attempts) else 'geometry_blocked'


def feasible(info, delta, previous):
    moves=[(int(n),delta[n]) for n in np.flatnonzero(np.any(delta!=0,axis=1))]
    ok,reason=fixed.feasible_fixed_sides(info,moves)
    if not ok:return False,reason
    a=info['atoms']+previous;b=info['atoms']+delta
    if info['physical_planar'].blocked_nodes(a,b).any():return False,'physical_incremental_path'
    ref=info['ref'];scale=info['scales'][:,None]
    q0=torch.as_tensor(previous,dtype=ref.x.dtype)/scale
    q1=torch.as_tensor(delta,dtype=ref.x.dtype)/scale
    z=torch.zeros(len(ref.edge_attr))
    _,p0,_,_,_=model_geometry(ref,info['physical'],z,q0)
    _,p1,_,_,_=model_geometry(ref,info['physical'],z,q1)
    if info['model_planar'].blocked_nodes(p0.numpy(),p1.numpy()).any():return False,'model_incremental_path'
    return True,'valid'


def stage(index,probe=False):
    if index not in range(80,120):raise ValueError(index)
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    if protocol['model_sha256']!=sha(MODEL) or protocol['manifest_sha256']!=sha(MANIFEST):raise ValueError('model/manifest changed')
    name,parent=parent_for(index)
    rank=old_rank if index<90 else new_rank
    selection_path=parent/'stage1'/f'network_{index:05d}'/'selection.json'
    selection=json.loads(selection_path.read_text())
    frozen=json.loads((parent/'frozen_designs.json').read_text())
    meta=frozen['networks'][str(index)]
    if sha(selection_path)!=meta['rank_selection_sha256']:raise ValueError('rank changed')
    info,bundle,sim=rank.load_rank_inputs(index)
    if sha(info['network'])!=selection['network_sha256']:raise ValueError('source changed')
    initial_support=selection['selected_item_ids']['node']
    fixed_mask=info['fixed'].detach().cpu().numpy().astype(bool)
    movable=np.flatnonzero(~fixed_mask).tolist()
    rest=float(np.mean([row[2] for row in info['coeff'].values()]))
    delta=np.zeros_like(info['atoms'])
    q0=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta),selection['directions']).detach())
    if not np.isfinite(q0):raise ValueError('nonfinite original Q')
    qprev=q0;trace=[];conditions=[];fd_check=None;path_budget=0.0
    support=initial_support;history=[{'start_attempt':1,'support':support,'retired_before':0,'ranking':'original'}]
    retired=set();attempt_count=0;accepted_count=0;first_positive_gain=None;low_gain_streak=0
    snapshots={};prefix_checks=[]
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1 or source_script.count('run 20000')!=1:raise ValueError('thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')

    def snapshot(label,termination):
        snapshots[label]={'delta':delta.copy(),'q':qprev,'attempt_count':attempt_count,'actual_step':accepted_count,
                          'path_budget':path_budget,'groups_retired':len(retired_groups),'nodes_visited_count':len(visited),
                          'retirement_reason_counts':{reason:sum(g['reason']==reason for g in retired_groups) for reason in ('geometry_blocked','ml_blocked','zero_gradient','plateau')},
                          'termination':termination,'terminal_before_40':termination=='exhausted' and attempt_count<40}

    def retire(reason):
        nonlocal support,first_positive_gain,low_gain_streak
        visited.update(support)
        retired.update(support)
        retired_groups.append({'support':support,'reason':reason,'after_attempt':attempt_count,'after_accepted':accepted_count,'first_positive_gain':first_positive_gain,'low_gain_streak':low_gain_streak})
        if len(retired)==len(movable):
            support=[];return
        support,magnitudes=rerank(bundle,sim,info,delta,selection['directions'],retired)
        visited.update(support)
        history.append({'start_attempt':attempt_count+1,'support':support,'retired_before':len(retired),'ranking':'mean_frame_gradient_norm','selected_scores':[float(magnitudes[n]) for n in support]})
        first_positive_gain=None;low_gain_streak=0

    retired_groups=[];visited=set(initial_support)
    while support and attempt_count<(12 if probe else 1000):
        x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
        q=rank.score_edit(bundle,sim,info['atoms'],x,selection['directions'])
        gradient=torch.autograd.grad(q,x)[0].detach().numpy()
        if not np.isfinite(float(q.detach())) or not np.isfinite(gradient).all():raise ValueError('nonfinite Q/gradient')
        direction=np.zeros_like(delta);direction[support]=gradient[support]
        maximum=float(np.linalg.norm(direction[support],axis=1).max())
        if not np.isfinite(maximum):raise ValueError('nonfinite gradient')
        if maximum<=0:
            retire('zero_gradient')
            continue
        direction=-direction/maximum
        attempt_count+=1
        attempts=[];accepted=False;old_q=qprev
        for halve in range(9):
            candidate=delta+(.01*rest/(2**halve))*direction
            ok,reason=feasible(info,candidate,delta)
            if ok:
                qc=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(candidate,dtype=torch.float64),selection['directions']).detach())
                if not np.isfinite(qc):ok=False;reason='nonfinite_q'
                elif qc>qprev+1e-12:ok=False;reason='ml_q_increase'
            else:qc=None
            attempts.append({'halvings':halve,'feasible':ok,'reason':reason,'q':qc})
            if ok:
                delta=candidate;qprev=qc;accepted=True;accepted_count+=1;path_budget+=.01*rest/(2**halve);break
        if accepted and fd_check is None:
            xcheck=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
            qcheck=rank.score_edit(bundle,sim,info['atoms'],xcheck,selection['directions'])
            gcheck=torch.autograd.grad(qcheck,xcheck)[0].detach().numpy()
            check_direction=direction/np.linalg.norm(direction)
            analytic=float(np.sum(gcheck*check_direction))
            ladder=[]
            for fraction in (1e-3,5e-4,2.5e-4):
                epsilon=fraction*rest
                plus=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta+epsilon*check_direction,dtype=torch.float64),selection['directions']).detach())
                minus=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta-epsilon*check_direction,dtype=torch.float64),selection['directions']).detach())
                numeric=(plus-minus)/(2*epsilon)
                if not np.isfinite([plus,minus,numeric,analytic]).all() or abs(numeric-analytic)>max(1e-4,.05*abs(analytic)):
                    raise ValueError('Nonzero directional FD gradient mismatch')
                ladder.append({'fraction_mean_rest':fraction,'numeric':numeric})
            fd_check={'attempt':attempt_count,'cumulative_delta_norm':float(np.linalg.norm(delta)),'feasible':True,'analytic':analytic,'ladder':ladder}
        gain=old_q-qprev if accepted else None
        if accepted:
            first_positive_gain,low_gain_streak,threshold=gain_state(first_positive_gain,low_gain_streak,gain)
        else:threshold=max(1e-12,.01*(first_positive_gain or 0.0))
        trace.append({'attempt':attempt_count,'accepted':accepted,'actual_step':accepted_count,'support':support.copy(),'attempts':attempts,'q':qprev,'gain':gain,'plateau_threshold':threshold,'low_gain_streak':low_gain_streak,'path_budget':path_budget,'max_node_displacement':float(np.linalg.norm(delta,axis=1).max()),'l2_displacement':float(np.linalg.norm(delta))})
        if attempt_count==10 and support==initial_support:
            prior=json.loads((PARENT/'stage'/f'network_{index:05d}.json').read_text())
            prior_row=next(c for c in prior['conditions'] if c['step']==10 and c['kind']=='top')
            prior_delta=np.zeros_like(delta);prior_delta[prior_row['node_ids']]=prior_row['requested_delta_xy']
            error=float(np.max(np.abs(delta-prior_delta)))
            if error>1e-10:raise ValueError(f'First ten edits differ from fixed-support study: {error}')
            prefix_checks.append({'attempt':10,'parent_stage_sha256':sha(PARENT/'stage'/f'network_{index:05d}.json'),'max_abs_delta_difference':error})
        if not accepted:
            retire(blocked_reason(attempts))
        elif low_gain_streak>=5:
            retire('plateau')
        if attempt_count==40:snapshot('step40','in_progress' if support else 'exhausted')
    termination='exhausted' if not support else 'budget_limited'
    snapshot('terminal',termination)
    if 'step40' not in snapshots:
        snapshots['step40']=snapshots['terminal'].copy()
        snapshots['step40']['terminal_before_40']=True
    # Validate exact repeated prefix until the first group transition, even if earlier than attempt ten.
    prior=json.loads((PARENT/'stage'/f'network_{index:05d}.json').read_text())
    old_trace=prior['trace']
    prefix_len=min(10,len(trace),retired_groups[0]['after_attempt'] if retired_groups else 10)
    for i in range(prefix_len):
        new=trace[i];old=old_trace[i]
        if new['attempt']!=old['step'] or new['accepted']!=old['accepted'] or abs(new['q']-old['q'])>1e-10:
            raise ValueError(f'Prefix Q/acceptance mismatch at {i+1}')
    prefix_checks.append({'attempts_compared':prefix_len,'parent_stage_sha256':sha(PARENT/'stage'/f'network_{index:05d}.json'),'max_abs_q_difference':max((abs(trace[i]['q']-old_trace[i]['q']) for i in range(prefix_len)),default=0.0)})
    if probe:
        dump(OUT/'local_probe_id80_20261103.json',{'trajectory_id':index,'attempt_count':attempt_count,'actual_step':accepted_count,'initial_support':initial_support,'support_history':history,'retired_groups':retired_groups,'prefix_checks':prefix_checks,'trace':trace,'fd_check':fd_check,'protocol_sha256':sha(CODE/'protocol.json')})
        print(index,'probe_attempts',attempt_count,'prefix',prefix_checks,flush=True)
        return
    for endpoint,code in (('step40',1),('terminal',2)):
        state=snapshots[endpoint];saved_delta=state['delta'];union=np.flatnonzero(np.any(saved_delta!=0,axis=1)).tolist()
        vectors=saved_delta[union].copy();movable_nodes,permuted=random_fields(index,code,info,saved_delta)
        max_frac=float(np.linalg.norm(vectors,axis=1).max()/rest) if union else 0.0
        l2_frac=float(np.linalg.norm(vectors)/rest)
        for kind,trial,nodes,field in [('top',-1,union,vectors)]+[('random',j,movable_nodes,permuted[j]) for j in range(10)]:
            condition_id=f'node_low_{index:05d}_{endpoint}_{kind}{trial if trial>=0 else ""}'
            changed=np.zeros_like(delta);changed[nodes]=field
            ok,reason=feasible(info,changed,np.zeros_like(delta))
            row={'condition_id':condition_id,'trajectory_id':index,'endpoint':endpoint,'actual_step':state['actual_step'],'attempt_count':state['attempt_count'],'kind':kind,'trial':trial,'node_ids':nodes,'requested_delta_xy':field.tolist(),'feasible':bool(ok),'infeasible_reason':None if ok else reason,'conditional_ae_q':state['q'] if kind=='top' else None,'achieved_max_fraction_mean_rest':max_frac,'achieved_l2_fraction_mean_rest':l2_frac,'path_budget_fraction_mean_rest':float(state['path_budget']/rest),'distinct_moved_count':len(union),'support_union_node_ids':union,'groups_retired':state['groups_retired'],'nodes_visited_count':state['nodes_visited_count'],'retirement_reason_counts':state['retirement_reason_counts'],'termination':state['termination'],'terminal_before_40':state['terminal_before_40'],'control_type':'full_movable_permutation_including_zeros' if kind=='random' else 'guided_union'}
            if ok:
                moves=[(n,field[j]) for j,n in enumerate(nodes) if np.any(field[j]!=0)]
                lines,node_changes,spring_changes=exporter.edited_file(info,moves,[])
                actual=np.zeros_like(delta)
                for change in node_changes:actual[change['node_id']]=change['actual_delta_xy']
                ok2,reason2=feasible(info,actual,np.zeros_like(delta))
                if not ok2:row.update(feasible=False,infeasible_reason='rounded_'+reason2)
                else:
                    directory=OUT/'frozen_inputs'/condition_id
                    directory.mkdir(parents=True,exist_ok=False)
                    network=directory/'network.lmp';script=directory/'in.compression'
                    network.write_text(''.join(lines));script.write_text(script_text)
                    if any(abs(c['edited_k']-c['original_k'])>1e-10 for c in spring_changes):raise ValueError('K changed')
                    if kind=='top':
                        q_round=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(actual,dtype=torch.float64),selection['directions']).detach())
                        if not np.isfinite(q_round):raise ValueError('nonfinite rounded Q')
                        row['rounded_conditional_ae_q']=q_round;row['rounding_q_difference']=q_round-state['q']
                    row.update(network_path=str(network.relative_to(OUT)),network_sha256=sha(network),script_path=str(script.relative_to(OUT)),script_sha256=sha(script),node_changes=node_changes,spring_changes=spring_changes)
            conditions.append(row)
    if len(conditions)!=22 or (accepted_count>0 and fd_check is None):raise ValueError('matrix incomplete or missing feasible FD point')
    stage_path=OUT/'stage'/f'network_{index:05d}.json'
    dump(stage_path,{'trajectory_id':index,'parent_study':name,'source_network_sha256':sha(info['network']),'selection_sha256':sha(selection_path),'original_fixed_side_indices':meta['original_fixed_side_indices'],'thermal_seed':info['record']['thermal_seed'],'initial_support':initial_support,'support_history':history,'retired_groups':retired_groups,'retired_node_ids':sorted(retired),'mean_rest':rest,'q_original':q0,'fd_check':fd_check,'prefix_checks':prefix_checks,'trace':trace,'termination':termination,'attempt_count':attempt_count,'actual_step':accepted_count,'conditions':conditions,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':sha(CODE/'protocol.json')})
    dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,'stage_sha256':sha(stage_path),'job_id':os.getenv('PBS_JOBID'),'feasible':sum(c['feasible'] for c in conditions),'total':22})
    print(index,'attempts',attempt_count,'retired',len(retired_groups),'termination',termination,'feasible',sum(c['feasible'] for c in conditions),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--probe',action='store_true');args=p.parse_args();stage(args.index,args.probe)
