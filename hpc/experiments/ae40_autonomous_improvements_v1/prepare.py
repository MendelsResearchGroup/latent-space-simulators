"""Four pristine-start, fixed-K autonomous engineering routes."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/ae40_autonomous_improvements_v1'
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_highp_autonomous_coordinate_v1 import prepare as coord
from graph_utils import directional_side_indices_from_box

IDS = (85, 107, 115)
ARMS = ('baseline', 'direct_p', 'group5', 'local_direction')
FRAMES = (1, 5, 10, 20, 50)


def physical_prediction(bundle, sim, atoms, delta, sides):
    """Differentiable canonical normalized-delta decode and physical inversion."""
    item = route.edited_frame_zero(sim, atoms, delta)
    _, _, states = route.rollout_latents(bundle, sim, atoms, delta, tuple(range(10, 51)))
    norm = bundle['normalizers']
    edge = (item.reference_context_edge_attr.double()-norm['ref_edge_mean'])/norm['ref_edge_std']
    h0 = bundle['ae'].encode_reference_graph(item.reference_context_positions.double(), edge, item.edge_index.long())
    batch = torch.zeros(item.x.shape[0], dtype=torch.long)
    ref = item.x[:, :2].double()
    span = (ref.max(dim=0).values-ref.min(dim=0).values).clamp_min(1e-6)
    half = item.reference_box_half_extent[:2].double()
    center = item.reference_box_center[:2].double()
    original = ref*half+center
    width0 = original[sides['right'], 0].mean()-original[sides['left'], 0].mean()
    height0 = original[sides['top'], 1].mean()-original[sides['bottom'], 1].mean()
    if abs(float(width0.detach())) <= 1e-12 or abs(float(height0.detach())) <= 1e-12:
        raise ValueError('Degenerate original boundary span')
    xstrain=[]; ystrain=[]
    for frame in range(10, 51):
        target_norm = bundle['ae'].decode(states[frame].unsqueeze(0), h0, batch)
        target = target_norm*norm['target_std']+norm['target_mean']
        xy = (ref+target[:, :2]*span)*half+center
        width = xy[sides['right'],0].mean()-xy[sides['left'],0].mean()
        height = xy[sides['top'],1].mean()-xy[sides['bottom'],1].mean()
        xstrain.append((width-width0)/width0)
        ystrain.append((height-height0)/height0)
    abscissa=torch.arange(10,51,dtype=torch.float64)
    centered=abscissa-abscissa.mean()
    denom=(centered*centered).sum()
    bx=(torch.stack(xstrain)*centered).sum()/denom
    by=(torch.stack(ystrain)*centered).sum()/denom
    if not bool(torch.isfinite(bx)) or not bool(torch.isfinite(by)) or float(bx.detach()) >= -1e-8:
        return None, {'valid':False,'slope_x':float(bx.detach()),'slope_y':float(by.detach()),'reason':'noncompressive_or_nearzero_axial_slope'}
    p=-by/bx
    return p, {'valid':True,'p':float(p.detach()),'slope_x':float(bx.detach()),'slope_y':float(by.detach())}


def local_directions(bundle, sim, atoms, delta, calibration, paths):
    _,_,states=route.rollout_latents(bundle,sim,atoms,delta,FRAMES)
    ids=np.asarray(paths['ids'],dtype=int)
    p=np.asarray([calibration['p_by_id'][str(i)] for i in ids])
    order=np.argsort(p,kind='stable')
    low=set(ids[order[:10]].tolist()); high=set(ids[order[10:]].tolist())
    if len(low)!=10 or len(high)!=10:raise ValueError('Invalid median split')
    z=np.stack([states[f].detach().numpy() for f in FRAMES])
    standard=np.std(paths['z'][:,list(FRAMES),:],axis=(0,1),ddof=0)
    if np.any(standard<=0):raise ValueError('Degenerate calibration standardization')
    distances={int(i):float(np.mean(((paths['z'][j,list(FRAMES),:]-z)/standard)**2)) for j,i in enumerate(ids)}
    nearest=lambda group:sorted(group,key=lambda i:(distances[i],i))[:5]
    lo=nearest(low); hi=nearest(high)
    directions={}
    for f in FRAMES:
        lv=np.mean([paths['z'][i-60,f] for i in lo],axis=0)
        hv=np.mean([paths['z'][i-60,f] for i in hi],axis=0)
        vector=hv-lv; magnitude=np.linalg.norm(vector)
        if not np.isfinite(magnitude) or magnitude<=0:raise ValueError('Undefined local direction')
        directions[str(f)]=(vector/magnitude).tolist()
    return directions,{'low_ids':lo,'high_ids':hi,'distances':distances,'standard':standard.tolist()}


class Score:
    def __init__(self, arm, sides):
        self.arm=arm; self.sides=sides; self.evaluations=0; self.invalid=0
    def score_edit(self,bundle,sim,atoms,delta,directions):
        self.evaluations+=1
        if self.arm=='direct_p':
            score,diag=physical_prediction(bundle,sim,atoms,delta,self.sides)
            if score is None:
                self.invalid+=1
            return score
        return pilot.score('rollout',bundle,sim,atoms,delta,directions)


def rank_nodes(score,bundle,sim,info,delta,directions):
    if score.arm!='direct_p':return coord.rank_all(bundle,sim,info,delta,directions)
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    q=score.score_edit(bundle,sim,info['atoms'],x,directions)
    if q is None:raise ValueError('Current direct p invalid')
    grad=torch.autograd.grad(q,x)[0].detach().numpy()
    norms=np.linalg.norm(grad,axis=1)
    fixed=info['fixed'].detach().numpy().astype(bool)
    movable=np.flatnonzero(~fixed).tolist()
    return sorted(movable,key=lambda i:(-float(norms[i]),i)),norms


def try_direction(score,bundle,sim,info,delta,qprev,directions,nodes,gradient,rest):
    magnitude=np.linalg.norm(gradient,axis=1)
    if np.any(~np.isfinite(magnitude)) or np.all(magnitude<=0):return None,[]
    unit=np.zeros_like(gradient)
    moving=magnitude>0
    unit[moving]=-gradient[moving]/magnitude[moving,None]
    attempts=[]
    for halve in range(9):
        candidate=delta.copy()
        candidate[nodes]+=(.01*rest/2**halve)*unit
        feasible,reason=base.feasible(info,candidate,delta)
        q=None
        if feasible:
            output=score.score_edit(bundle,sim,info['atoms'],torch.tensor(candidate,dtype=torch.float64),directions)
            if output is not None:q=float(output.detach())
            if q is None:reason='invalid_direct_p'
            elif not math.isfinite(q):raise ValueError('Nonfinite candidate score')
            elif q>=qprev-1e-12:reason='insufficient_decrease'
        accepted=bool(feasible and q is not None and q<qprev-1e-12)
        attempts.append({'halvings':halve,'geometry_feasible':bool(feasible),'accepted':accepted,'reason':reason,'q':q})
        if accepted:return {'delta':candidate,'q':q,'halvings':halve},attempts
    return None,attempts


def update(score,bundle,sim,info,delta,qprev,directions,nodes,rest):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    q=score.score_edit(bundle,sim,info['atoms'],x,directions)
    if q is None:raise ValueError('Current objective invalid')
    grad=torch.autograd.grad(q,x)[0].detach().numpy()[nodes]
    if not np.isfinite(grad).all():raise ValueError('Nonfinite gradient')
    full,full_log=try_direction(score,bundle,sim,info,delta,qprev,directions,nodes,grad,rest)
    axes={}
    if full is None:
        for axis in (0,1):
            partial=np.zeros_like(grad);partial[:,axis]=grad[:,axis]
            axes['xy'[axis]]=try_direction(score,bundle,sim,info,delta,qprev,directions,nodes,partial,rest)
    options=[(full['q'],0,'full',full)] if full is not None else [(v[0]['q'],i+1,k,v[0]) for i,(k,v) in enumerate(axes.items()) if v[0] is not None]
    chosen=min(options,key=lambda row:(row[0],row[1])) if options else None
    return (chosen[3] if chosen else None),{'node_ids':nodes,'gradient':grad.tolist(),'full_attempts':full_log,
        'axis_attempts':{k:v[1] for k,v in axes.items()},'route':chosen[2] if chosen else None,
        'accepted':chosen is not None,'q_before':qprev,'q_after':chosen[0] if chosen else qprev}


def stage(index,arm):
    if index not in IDS or arm not in ARMS:raise ValueError((index,arm))
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    for key,path in [('ae_sha256',base.MODEL),('manifest_sha256',base.MANIFEST),('propagator_sha256',pilot.PROP/'propagator.pt'),('calibration_sha256',pilot.CAL/'calibration.json'),('calibration_paths_sha256',pilot.CAL/'calibration_paths.npz')]:
        if base.sha(path)!=protocol[key]:raise ValueError(f'Frozen input changed: {key}')
    info,bundle,sim,input_audit,_=observed.load_inputs(index,(0,))
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    directions=pilot.directions_for_schedule()
    calibration=json.loads((pilot.CAL/'calibration.json').read_text())
    with np.load(pilot.CAL/'calibration_paths.npz') as saved:paths={key:saved[key] for key in ('ids','z')}
    sides={k:list(map(int,v)) for k,v in directional_side_indices_from_box(sim[0],quantile=.1).items()}
    scorer=Score(arm,sides)
    delta=np.zeros_like(info['atoms']);rest=float(np.mean([r[2] for r in info['coeff'].values()]))
    t0=time.monotonic();trace=[];sweeps=[];discontinuities=[];attempted_slots=0;groups=0;accepted=0
    q0=None;qprev=None;termination=None;local_data=[]
    for sweep in range(1,21):
        if arm=='local_direction':
            directions,selection=local_directions(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),calibration,paths)
            local_data.append({'sweep':sweep,**selection,'directions':directions})
        q_current=scorer.score_edit(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),directions)
        if q_current is None:raise ValueError('Current score invalid')
        qprev=float(q_current.detach())
        if q0 is None:q0=qprev
        elif arm=='local_direction':discontinuities.append({'sweep':sweep,'old_objective_at_current':old_q,'new_objective_at_current':qprev,'jump':qprev-old_q})
        order,norms=rank_nodes(scorer,bundle,sim,info,delta,directions)
        units=[order[i:i+5] for i in range(0,len(order),5)] if arm=='group5' else [[i] for i in order]
        sweep_start=qprev;accepted_sweep=0;complete=True
        for nodes in units:
            if attempted_slots+len(nodes)>3000:termination='attempt_slot_cap';complete=False;break
            chosen,row=update(scorer,bundle,sim,info,delta,qprev,directions,nodes,rest)
            attempted_slots+=len(nodes);groups+=1;row.update(sweep=sweep,attempted_slots=attempted_slots)
            trace.append(row)
            if chosen is not None:
                delta=chosen['delta'];qprev=chosen['q'];accepted+=1;accepted_sweep+=1
        if not complete:break
        sweeps.append({'sweep':sweep,'attempted_node_slots':len(order),'accepted':accepted_sweep,'q_start':sweep_start,'q_end':qprev,'gain':sweep_start-qprev,'objective_evaluations':scorer.evaluations})
        old_q=qprev
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
    if termination is None:termination='sweep_cap'
    nodes=np.flatnonzero(np.any(delta!=0,axis=1)).tolist();vectors=delta[nodes]
    feasible,reason=base.feasible(info,delta,np.zeros_like(delta))
    condition_id=f'node_low_{index:05d}_{arm}_terminal'
    row={'condition_id':condition_id,'trajectory_id':index,'arm':arm,'endpoint':'terminal','kind':'top','trial':-1,
        'node_ids':nodes,'requested_delta_xy':vectors.tolist(),'feasible':bool(feasible),'infeasible_reason':None if feasible else reason,
        'q_initial':q0,'q_final':qprev,'attempted_node_slots':attempted_slots,'group_attempts':groups,'accepted_updates':accepted,
        'completed_sweeps':len(sweeps),'termination':termination,'update_and_acceptance_objective_evaluations':scorer.evaluations,
        'invalid_objective_evaluations':scorer.invalid,'runtime_seconds':time.monotonic()-t0}
    if feasible:
        lines,changes,springs=base.exporter.edited_file(info,list(zip(nodes,vectors)),[])
        actual=np.zeros_like(delta)
        for change in changes:actual[change['node_id']]=change['actual_delta_xy']
        ok,why=base.feasible(info,actual,np.zeros_like(actual))
        if not ok:row.update(feasible=False,infeasible_reason='rounded_'+why)
        else:
            directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
            network=directory/'network.lmp';script=directory/'in.compression'
            network.write_text(''.join(lines))
            script_text=info['script'].read_text()
            if script_text.count('run 299800')!=1:raise ValueError('Thermal script changed')
            script.write_text(script_text.replace('run 299800','run 10000'))
            if any(abs(c['edited_k']-c['original_k'])>1e-10 for c in springs):raise ValueError('K changed')
            row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),node_changes=changes,spring_changes=springs)
    initial_p,initial_diag=physical_prediction(bundle,sim,info['atoms'],torch.tensor(np.zeros_like(delta),dtype=torch.float64),sides)
    final_p,final_diag=physical_prediction(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),sides)
    row.update(predicted_original=initial_diag,predicted_raw_final=final_diag)
    if row['feasible']:
        row['predicted_final']=physical_prediction(bundle,sim,info['atoms'],torch.tensor(actual,dtype=torch.float64),sides)[1]
    else:
        row['predicted_final']=None
    path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
    base.dump(path,{'trajectory_id':index,'arm':arm,'input_audit':input_audit,'source_network_sha256':base.sha(info['network']),
        'source_trajectory_sha256':input_audit['target_trajectory_sha256'],'original_fixed_side_indices':sides,
        'thermal_seed':info['record']['thermal_seed'],'mean_rest':rest,'sweeps':sweeps,'node_trace':trace,
        'local_reference_discontinuities':discontinuities,'local_sweep_references':local_data,
        'condition':row,'termination':termination,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':base.sha(CODE/'protocol.json')})
    base.dump(OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json',{'trajectory_id':index,'arm':arm,'stage_sha256':base.sha(path),'job_id':os.getenv('PBS_JOBID'),'feasible':int(row['feasible']),'total':1})
    print(index,arm,termination,attempted_slots,accepted,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True);parser.add_argument('--arm',choices=ARMS,required=True)
    args=parser.parse_args();stage(args.index,args.arm)
