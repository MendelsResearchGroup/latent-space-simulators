"""Freeze regradient node edits and matched final-vector controls, without physics."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_matched_inter_iterative_v1'
DOSE=ROOT/'hpc/experiments/ae40_matched_inter_dose_v1'
sys.path[:0]=[str(CODE),str(DOSE),str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),str(ROOT/'tools/analysis'),str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'),str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_fixedk40'),str(ROOT/'hpc/experiments/ae40_matched_inter_direction_v1')]
from common import sha,dump,load_module,parent_for,MANIFEST,MODEL
old_rank=load_module('iter_rank_old',ROOT/'hpc/experiments/ae40_matched_inter_direction_v1/rank.py')
new_rank=load_module('iter_rank_new',ROOT/'hpc/experiments/ae40_matched_inter_direction_expand30_v1/rank.py')
exporter=load_module('iter_export',ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10/export_design.py')
fixed=load_module('iter_fixed',ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/prepare.py')
from lss.engineering.geometry import model_geometry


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


def stage(index):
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
    support=selection['selected_item_ids']['node']; groups=meta['random_node_groups']
    if len(groups)!=10 or any(len(g)!=len(support) for g in groups):raise ValueError('control groups changed')
    if set(support)&set(np.flatnonzero(info['fixed'].numpy())):raise ValueError('fixed selected')
    rest=float(np.mean([row[2] for row in info['coeff'].values()]))
    delta=np.zeros_like(info['atoms']); q0=float(rank.score_edit(bundle,sim,info['atoms'],torch.tensor(delta),selection['directions']).detach())
    if not np.isfinite(q0):raise ValueError('nonfinite original Q')
    qprev=q0; trace=[]; conditions=[]; stalled=False; fd_check=None
    source_script=info['script'].read_text()
    if source_script.count('run 299800')!=1 or source_script.count('run 20000')!=1:raise ValueError('thermal script changed')
    script_text=source_script.replace('run 299800','run 10000')
    original_gradient=None
    for step in range(1,41):
        if not stalled:
            x=torch.tensor(delta,dtype=torch.float64,requires_grad=True)
            q=rank.score_edit(bundle,sim,info['atoms'],x,selection['directions'])
            gradient=torch.autograd.grad(q,x)[0].detach().numpy()
            if not np.isfinite(float(q)) or not np.isfinite(gradient).all():raise ValueError('nonfinite Q/gradient')
            direction=np.zeros_like(delta);direction[support]=gradient[support]
            maximum=float(np.linalg.norm(direction[support],axis=1).max())
            if maximum<=0 or not np.isfinite(maximum):raise ValueError('undefined gradient')
            direction=-direction/maximum
            if original_gradient is None:original_gradient=gradient.copy()
            cosine=float(np.sum(gradient[support]*original_gradient[support])/(np.linalg.norm(gradient[support])*np.linalg.norm(original_gradient[support])))
            attempts=[]; accepted=False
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
                    delta=candidate;qprev=qc;accepted=True;break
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
                fd_check={'step':step,'cumulative_delta_norm':float(np.linalg.norm(delta)),'feasible':True,'analytic':analytic,'ladder':ladder}
            if not accepted:stalled=True
            trace.append({'step':step,'accepted':accepted,'stalled':stalled,'gradient_cosine_initial':cosine,'attempts':attempts,'q':qprev,'max_node_displacement':float(np.linalg.norm(delta[support],axis=1).max()),'path_length':float(sum(.01*rest/(2**a['halvings']) for row in trace for a in row['attempts'] if a['feasible'])+(.01*rest/(2**halve) if accepted else 0))})
        else:trace.append({'step':step,'accepted':False,'stalled':True,'q':qprev})
        if step not in (10,20,40):continue
        vectors=delta[support].copy()
        for kind,trial,nodes in [('top',-1,support)]+[('random',j,g) for j,g in enumerate(groups)]:
            condition_id=f'node_low_{index:05d}_s{step:02d}_{kind}{trial if trial>=0 else ""}'
            changed=np.zeros_like(delta);changed[nodes]=vectors
            ok,reason=feasible(info,changed,np.zeros_like(delta))
            row={'condition_id':condition_id,'trajectory_id':index,'step':step,'kind':kind,'trial':trial,'node_ids':nodes,'requested_delta_xy':vectors.tolist(),'feasible':bool(ok),'infeasible_reason':None if ok else reason,'conditional_ae_q':qprev if kind=='top' else None,'achieved_max_fraction_mean_rest':float(np.linalg.norm(vectors,axis=1).max()/rest),'stalled':stalled}
            if ok:
                lines,node_changes,spring_changes=exporter.edited_file(info,list(zip(nodes,vectors)),[])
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
                        row['rounded_conditional_ae_q']=q_round
                        row['rounding_q_difference']=q_round-qprev
                    row.update(network_path=str(network.relative_to(OUT)),network_sha256=sha(network),script_path=str(script.relative_to(OUT)),script_sha256=sha(script),node_changes=node_changes, spring_changes=spring_changes)
            conditions.append(row)
    if len(conditions)!=33 or fd_check is None:raise ValueError('matrix incomplete or no feasible FD point')
    stage_path=OUT/'stage'/f'network_{index:05d}.json'
    dump(stage_path,{'trajectory_id':index,'parent_study':name,'source_network_sha256':sha(info['network']),'selection_sha256':sha(selection_path),'original_fixed_side_indices':meta['original_fixed_side_indices'],'thermal_seed':info['record']['thermal_seed'],'support':support,'control_groups':groups,'mean_rest':rest,'q_original':q0,'fd_check':fd_check,'trace':trace,'conditions':conditions,'job_id':os.getenv('PBS_JOBID'),'protocol_sha256':sha(CODE/'protocol.json')})
    dump(OUT/'stage'/f'network_{index:05d}_receipt.json',{'trajectory_id':index,'stage_sha256':sha(stage_path),'job_id':os.getenv('PBS_JOBID'),'feasible':sum(c['feasible'] for c in conditions),'total':33})
    print(index,'feasible',sum(c['feasible'] for c in conditions),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);stage(p.parse_args().index)
