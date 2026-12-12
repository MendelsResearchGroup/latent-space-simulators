"""Fresh-start matched one-versus-five-frame observation comparison, ML decisions only."""
from __future__ import annotations
import argparse,json,math,os,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_highp_obs1_vs5_v1'
CAL=ROOT/'notebooks/results/ae40_matched_inter_direction_v1'
PARENT=ROOT/'notebooks/results/ae40_matched_inter_exhaust_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),str(ROOT/'tools/analysis')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_coordinate_continue_v1 import prepare as coordinate
from lss.data import normalize_dataset_edges,normalize_dataset_coordinates,tag_simulation_source
from independent_route import latent
from hpc.experiments.ae40_matched_inter_direction_v1.calibration import interpolate

IDS=(85,87,89,94,95,96,102,106,107,113,115,117)
ARMS={'static1':(0,),'early5':(0,1,2,3,4)}


def load_prefix(bundle,manifest,index,frames):
    record=manifest['datasets']['node_low']['records'][index]
    if int(record['source_index'])!=index or base.sha(Path(record['trajectory_path']))!=record['trajectory_sha256']:
        raise ValueError('Target trajectory identity changed')
    raw=torch.load(record['trajectory_path'],map_location='cpu',weights_only=False)
    sim=list(raw[:max(frames)+1])
    del raw  # Never normalize, tag, inspect, or encode target frames beyond this prefix.
    if len(sim)!=max(frames)+1 or [int(g.time) for g in sim]!=list(range(0,200*(max(frames)+1),200)):
        raise ValueError('Unexpected target prefix cadence')
    normalize_dataset_edges([sim],edge_multiplicity=int(bundle['params'].get('edge_multiplicity',1)),
                            edge_vector_dim=int(bundle['params'].get('edge_vector_dim',2)))
    normalize_dataset_coordinates([sim],mode='position_normalization',pos_dim=2)
    tag_simulation_source(sim,'node_low')
    for graph in sim:graph.source_sim_id=index
    return sim,{'max_loaded_target_frame':max(frames),'normalized_target_frames':len(sim),
                'target_trajectory_sha256':record['trajectory_sha256'],
                'discarded_after_deserialization_before_normalization':True}


def load_inputs(index,frames):
    rank=base.old_rank if index<90 else base.new_rank
    manifest=json.loads(base.MANIFEST.read_text())
    if index not in manifest['split']['heldout_development']:raise ValueError('Target outside development split')
    info=rank.read_network(index,manifest)  # Reads original physical frame 0 only.
    recipe=json.loads((base.MODEL.parent/'recipe.json').read_text())
    bundle=rank.old._load_ae_cache(base.MODEL,recipe['config'],device='cpu')
    if (bundle['params']['edge_mode'],bundle['params']['node_feature_mode'])!=('compact_stored','normalized_delta'):
        raise ValueError('Unexpected frozen AE route')
    bundle['ae'].eval().double()
    for parameter in bundle['ae'].parameters():parameter.requires_grad_(False)
    bundle['normalizers']={k:v.double() if isinstance(v,torch.Tensor) else v for k,v in bundle['normalizers'].items()}
    sim,audit=load_prefix(bundle,manifest,index,frames)
    if base.sha(info['network'])!=json.loads((PARENT/'frozen_designs.json').read_text())['networks'][str(index)]['source_network_sha256']:
        raise ValueError('Original network changed')
    return info,bundle,sim,audit,rank


def matched_directions(sim,frames,calibration,paths):
    lx=np.asarray([sim[frame].box.x2-sim[frame].box.x1 for frame in frames],float)
    initial=float(sim[0].box.x2-sim[0].box.x1)
    progress={str(frame):float(1-lx[j]/initial) for j,frame in enumerate(frames)}
    directions={};separations={}
    for frame in frames:
        target=progress[str(frame)]
        low=np.mean([interpolate(paths['progress'][index-60],paths['z'][index-60],target) for index in calibration['low_ids']],axis=0)
        high=np.mean([interpolate(paths['progress'][index-60],paths['z'][index-60],target) for index in calibration['high_ids']],axis=0)
        vector=high-low;magnitude=float(np.linalg.norm(vector))
        if magnitude<=0 or not math.isfinite(magnitude):raise ValueError(f'Undefined matched calibration direction: {frame}')
        directions[str(frame)]=(vector/magnitude).tolist();separations[str(frame)]=magnitude
    return directions,progress,separations


class ScoreRoute:
    def __init__(self,frames):self.frames=frames
    def score_edit(self,bundle,sim,atoms,delta,directions):
        delta=torch.as_tensor(delta,dtype=torch.float64)
        zero_k=torch.zeros(sim[0].edge_index.shape[1],dtype=torch.float64)
        return torch.stack([latent(bundle,sim,atoms,delta,zero_k,frame).dot(
            torch.as_tensor(directions[str(frame)],dtype=torch.float64)) for frame in self.frames]).mean()


def rank_all(bundle,sim,info,delta,directions,frames):
    x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
    zero_k=torch.zeros(sim[0].edge_index.shape[1],dtype=torch.float64)
    gradients=[]
    for frame in frames:
        score=latent(bundle,sim,info['atoms'],x,zero_k,frame).dot(torch.as_tensor(directions[str(frame)],dtype=torch.float64))
        gradients.append(torch.autograd.grad(score,x)[0].detach().numpy())
    norms=np.linalg.norm(np.stack(gradients),axis=2).mean(axis=0)
    movable=np.flatnonzero(~info['fixed'].detach().cpu().numpy().astype(bool)).tolist()
    if not np.isfinite(norms).all():raise ValueError('Nonfinite rank gradient')
    return sorted(movable,key=lambda node:(-float(norms[node]),node)),norms


def arm_stage(index,arm,probe=False):
    if index not in IDS or arm not in ARMS:raise ValueError('Target/arm out of scope')
    torch.set_num_threads(4)
    frames=ARMS[arm];protocol=json.loads((CODE/'protocol.json').read_text())
    if protocol['arms'][arm]['frames']!=list(frames) or protocol['cohort']['ids']!=list(IDS) or \
       base.sha(base.MODEL)!=protocol['model_sha256'] or base.sha(base.MANIFEST)!=protocol['manifest_sha256'] or \
       base.sha(CAL/'calibration.json')!=protocol['calibration_sha256'] or \
       base.sha(CAL/'calibration_paths.npz')!=protocol['calibration_paths_npz_sha256']:
        raise ValueError('Frozen model, calibration, manifest, or arm changed')
    calibration=json.loads((CAL/'calibration.json').read_text())
    if calibration['calibration_ids']!=list(range(60,80)) or len(calibration['low_ids'])!=5 or len(calibration['high_ids'])!=5:
        raise ValueError('Calibration groups changed')
    with np.load(CAL/'calibration_paths.npz') as saved:
        paths={k:saved[k] for k in ('ids','p','progress','z')}
    if paths['ids'].tolist()!=list(range(60,80)) or paths['z'].shape[1]!=51:raise ValueError('Calibration paths changed')
    info,bundle,sim,input_audit,rank=load_inputs(index,frames)
    directions,target_progress,separations=matched_directions(sim,frames,calibration,paths)
    scorer=ScoreRoute(frames)
    delta=np.zeros_like(info['atoms']);rest=float(np.mean([r[2] for r in info['coeff'].values()]))
    q0=float(scorer.score_edit(bundle,sim,info['atoms'],torch.tensor(delta),directions).detach())
    if not math.isfinite(q0):raise ValueError('Nonfinite original objective')
    zero_k=torch.zeros(sim[0].edge_index.shape[1],dtype=torch.float64)
    parity={}
    for frame in frames:
        actual=latent(bundle,sim,info['atoms'],torch.tensor(delta,dtype=torch.float64),zero_k,frame).detach()
        expected=rank.old.standard(bundle,sim,frame)
        parity[str(frame)]=float((actual-expected).abs().max())
        bundle['ae'].double()
    if max(parity.values())>1e-5:raise ValueError(f'Zero-edit encoder parity failed: {parity}')
    order,norms=rank_all(bundle,sim,info,delta,directions,frames)
    if probe:
        chosen,row=coordinate.update_node(scorer,bundle,sim,info,delta,q0,directions,order[0],rest,probe_axis=True)
        if not np.isfinite(row['gradient_xy']).all() or chosen is None or not base.feasible(info,chosen['delta'],delta)[0]:
            raise ValueError('First-node finite/feasible update probe failed')
        base.dump(OUT/f'local_probe_00107_{arm}.json',{'trajectory_id':index,'arm':arm,'frames':frames,
            'input_audit':input_audit,'zero_edit_parity':parity,'q0':q0,'first_node':order[0],
            'first_node_mean_gradient_norm':float(norms[order[0]]),'first_node_update':row,
            'probe_delta_q':q0-chosen['q'],'protocol_sha256':base.sha(CODE/'protocol.json')})
        print(index,arm,'probe parity',max(parity.values()),'node',order[0],'route',row['route'],'gain',q0-chosen['q'],flush=True)
        return
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1 or source_script.count('run 20000')!=1:raise ValueError('Thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')
    qprev=q0;trace=[];sweeps=[];path_budget=0.0;node_attempts=0;accepted_total=0;routes={'full':0,'x':0,'y':0}
    snapshots={};small_sweeps=0;threshold=max(1e-10,1e-6*abs(q0))
    def snapshot(label,reason,carried=False):
        snapshots[label]={'delta':delta.copy(),'q':qprev,'node_attempts':node_attempts,'accepted_total':accepted_total,
                          'completed_sweeps':len(sweeps),'path_budget':path_budget,'accepted_routes':routes.copy(),
                          'termination':reason,'carried_terminal_before_sweep5':carried}
    termination=None
    for sweep in range(1,21):
        order,norms=rank_all(bundle,sim,info,delta,directions,frames)
        start_q=qprev;accepted_sweep=0
        for node in order:
            if node_attempts>=3000:termination='attempt_cap';break
            chosen,row=coordinate.update_node(scorer,bundle,sim,info,delta,qprev,directions,node,rest)
            node_attempts+=1;row['sweep']=sweep;row['attempt']=node_attempts;trace.append(row)
            if chosen is not None:
                delta=chosen['delta'];qprev=chosen['q'];accepted_sweep+=1;accepted_total+=1
                routes[row['route']]+=1;path_budget+=.01*rest/(2**chosen['halvings'])
        if termination=='attempt_cap':break
        gain=start_q-qprev;small_sweeps=small_sweeps+1 if gain<=threshold else 0
        sweeps.append({'sweep':sweep,'nodes_ranked':len(order),'top_ranked_node':order[0],
                       'top_mean_frame_gradient_norm':float(norms[order[0]]),'attempts':len(order),
                       'accepted':accepted_sweep,'q_start':start_q,'q_end':qprev,'gain':gain,'small_gain_streak':small_sweeps})
        if sweep==5:snapshot('sweep5','in_progress')
        if accepted_sweep==0:termination='no_accepted_full_sweep';break
        if small_sweeps>=2:termination='two_small_gain_sweeps';break
    if termination is None:termination='sweep_cap'
    snapshot('terminal',termination)
    if 'sweep5' not in snapshots:
        snapshots['sweep5']=snapshots['terminal'].copy();snapshots['sweep5']['carried_terminal_before_sweep5']=True
    conditions=[]
    for endpoint in ('sweep5','terminal'):
        state=snapshots[endpoint];saved=state['delta'];nodes=np.flatnonzero(np.any(saved!=0,axis=1)).tolist();vectors=saved[nodes].copy()
        condition_id=f'node_low_{index:05d}_{arm}_{endpoint}_top'
        ok,reason=base.feasible(info,saved,np.zeros_like(saved))
        row={'condition_id':condition_id,'trajectory_id':index,'arm':arm,'endpoint':endpoint,'kind':'top','trial':-1,
             'node_ids':nodes,'requested_delta_xy':vectors.tolist(),'feasible':bool(ok),'infeasible_reason':None if ok else reason,
             'q0':q0,'conditional_ae_q':state['q'],'q_gain':q0-state['q'],'node_attempts':state['node_attempts'],
             'accepted_updates':state['accepted_total'],'completed_sweeps':state['completed_sweeps'],
             'termination':state['termination'],'carried_terminal_before_sweep5':state['carried_terminal_before_sweep5'],
             'accepted_routes':state['accepted_routes'],'distinct_moved_count':len(nodes),
             'achieved_max_fraction_mean_rest':float(np.linalg.norm(vectors,axis=1).max()/rest) if nodes else 0.0,
             'achieved_l2_fraction_mean_rest':float(np.linalg.norm(vectors)/rest),
             'path_budget_fraction_mean_rest':float(state['path_budget']/rest)}
        if ok:
            lines,node_changes,spring_changes=base.exporter.edited_file(info,list(zip(nodes,vectors)),[])
            actual=np.zeros_like(saved)
            for change in node_changes:actual[change['node_id']]=change['actual_delta_xy']
            rounded_ok,rounded_reason=base.feasible(info,actual,np.zeros_like(saved))
            if not rounded_ok:row.update(feasible=False,infeasible_reason='rounded_'+rounded_reason)
            else:
                directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
                network=directory/'network.lmp';script=directory/'in.compression'
                network.write_text(''.join(lines));script.write_text(script_text)
                if any(abs(c['edited_k']-c['original_k'])>1e-10 for c in spring_changes):raise ValueError('K changed')
                q_round=float(scorer.score_edit(bundle,sim,info['atoms'],torch.tensor(actual,dtype=torch.float64),directions).detach())
                if not math.isfinite(q_round):raise ValueError('Nonfinite rounded Q')
                row.update(network_path=str(network.relative_to(OUT)),network_sha256=base.sha(network),
                           script_path=str(script.relative_to(OUT)),script_sha256=base.sha(script),
                           node_changes=node_changes,spring_changes=spring_changes,
                           rounded_conditional_ae_q=q_round,rounding_q_difference=q_round-state['q'])
        conditions.append(row)
    stage_path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
    base.dump(stage_path,{'trajectory_id':index,'arm':arm,'frames':frames,'input_audit':input_audit,
        'source_network_sha256':base.sha(info['network']),'source_trajectory_sha256':input_audit['target_trajectory_sha256'],
        'original_fixed_side_indices':json.loads((PARENT/'frozen_designs.json').read_text())['networks'][str(index)]['original_fixed_side_indices'],
        'thermal_seed':info['record']['thermal_seed'],'calibration_sha256':base.sha(CAL/'calibration.json'),
        'calibration_paths_npz_sha256':base.sha(CAL/'calibration_paths.npz'),
        'target_progress':target_progress,'directions':directions,'separations':separations,
        'zero_edit_parity':parity,'mean_rest':rest,'q0':q0,'q_gain_threshold':threshold,
        'sweeps':sweeps,'node_trace':trace,'conditions':conditions,'termination':termination,
        'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':base.sha(CODE/'protocol.json')})
    base.dump(OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json',{'trajectory_id':index,'arm':arm,
        'stage_sha256':base.sha(stage_path),'job_id':os.getenv('PBS_JOBID'),'feasible':sum(c['feasible'] for c in conditions),'total':2})
    print(index,arm,'sweeps',len(sweeps),'attempts',node_attempts,'accepted',accepted_total,'termination',termination,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--arm',choices=tuple(ARMS),required=True);parser.add_argument('--probe-first-node',action='store_true')
    args=parser.parse_args();arm_stage(args.index,args.arm,args.probe_first_node)
