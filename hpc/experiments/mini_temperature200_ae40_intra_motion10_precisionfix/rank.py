"""Frozen AE40 within-path conditional node gradients, stiffness IDs 81–90."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'tools/analysis'),str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(PRIOR)]
import rank_nodes as old
from precision_route import latent
from graph_utils.box import Box

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_intra_motion10_precisionfix'
IDS=tuple(range(81,91))
FRAMES=(1,5,10,20,50)


def main(index: int) -> None:
    if index not in IDS:
        raise ValueError(index)
    target=OUT/'stage1'/f'network_{index:05d}'
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    recipe=json.loads((old.MODEL/'recipe.json').read_text())
    bundle=old._load_ae_cache(old.MODEL/'ae.pt',recipe['config'],device='cpu')
    if bundle['params']['edge_mode']!='compact_stored':
        raise ValueError('Unexpected edge mode')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters():
        parameter.requires_grad_(False)
    manifest=json.loads(old.MANIFEST.read_text())
    record=manifest['datasets']['stiffness_low']['records'][index]
    if old.sha(Path(record['trajectory_path']))!=record['trajectory_sha256']:
        raise ValueError('Original trajectory hash mismatch')
    sim=old.load_one(bundle,manifest,'stiffness_low',index)[:51]
    if len(sim)!=51:
        raise ValueError('Expected 51 observed frames')
    network=old.ORIGINALS/f'network_{index:05d}'/'network.lmp'
    lines=network.read_text().splitlines(keepends=True)
    atoms,_=old.original_atoms(lines,len(sim[0].x))
    coeff,bonds=old.parse_lammps_data(lines)
    pairs=[tuple(sorted(map(int,p))) for p in sim[0].edge_index.T.tolist()]
    if set(pairs)!=set(bonds):
        raise ValueError('Original physical/model topology mismatch')
    physical_k=np.asarray([coeff[bonds[p]][1] for p in pairs])
    physical_rest=np.asarray([coeff[bonds[p]][2] for p in pairs])
    graph_k=sim[0].reference_context_edge_attr[:,3].numpy()
    if np.max(abs(physical_k-graph_k))>5.1e-7:
        raise ValueError('Original physical/model K mismatch')
    original_w=torch.tensor(physical_k*physical_rest,dtype=torch.float32)
    raw=copy.deepcopy(sim[0]);raw.x=sim[0].reference_context_positions.clone()
    raw.edge_attr=sim[0].reference_context_edge_attr.clone()
    half=sim[0].reference_box_half_extent;center=sim[0].reference_box_center
    raw.box=Box(float(center[0]-half[0]),float(center[0]+half[0]),
                float(center[1]-half[1]),float(center[1]+half[1]),-.1,.1)
    _,fixed,_,_=old.boundary_constraints(sim[0],raw)
    if fixed.numel()!=len(atoms):
        raise ValueError('Original fixed-side mask mismatch')
    bundle['ae'].double()
    bundle['normalizers']={key:(value.double() if isinstance(value,torch.Tensor) else value)
                           for key,value in bundle['normalizers'].items()}
    delta=torch.zeros((len(atoms),2),dtype=torch.float64)
    parities={}
    for frame in (0,)+FRAMES:
        measured=latent(bundle,sim,atoms,original_w,delta,frame).detach()
        reference=old.standard(bundle,sim,frame)
        bundle['ae'].double()
        parities[str(frame)]=float((measured-reference).abs().max())
    if max(parities.values())>1e-5:
        raise ValueError(f'Zero-edit AE parity failed: {parities}')
    delta.requires_grad_(True)
    z0=latent(bundle,sim,atoms,original_w,delta,0)
    tangents={};gradients=[]
    for frame in FRAMES:
        z=latent(bundle,sim,atoms,original_w,delta,frame)
        previous=latent(bundle,sim,atoms,original_w,delta,frame-1)
        tangent=z.detach()-previous.detach()
        if float(tangent.norm())<=0:
            raise ValueError(f'Undefined frame-{frame} path tangent')
        tangent=tangent/tangent.norm()
        tangents[frame]=tangent
        gradients.append(torch.autograd.grad((z-z0).dot(tangent),delta,retain_graph=True)[0].detach())
    stacked=torch.stack(gradients)
    score=stacked.norm(dim=2).mean(0)
    signed=stacked.mean(0)
    movable=torch.where(~fixed)[0].tolist()
    count=math.ceil(.05*len(movable))
    order=sorted(movable,key=lambda node:(-float(score[node]),node))
    selected=order[:count]
    if not selected or any(not torch.isfinite(signed[node]).all() or signed[node].norm()<=0 for node in selected):
        raise ValueError('Undefined selected mean signed gradient')
    first=selected[0]
    direction=signed[first]/signed[first].norm()
    mean_rest=float(np.mean(physical_rest))
    analytic=float(gradients[FRAMES.index(10)][first].dot(direction))
    ladder=[]
    for fraction in (.001,.002,.005):
        eps=fraction*mean_rest
        def response(sign):
            trial=torch.zeros_like(delta);trial[first]=sign*eps*direction
            start=latent(bundle,sim,atoms,original_w,trial,0)
            return float((latent(bundle,sim,atoms,original_w,trial,10)-start).dot(tangents[10]))
        numeric=(response(1)-response(-1))/(2*eps)
        ladder.append({'epsilon':eps,'analytic':analytic,'numeric':numeric,
                       'within_tolerance':abs(numeric-analytic)<=max(1e-4,.05*abs(analytic))})
    if sum(row['within_tolerance'] for row in ladder)<2:
        raise ValueError(f'Within-path geometry/K finite difference failed: {ladder}')
    target.mkdir(parents=True)
    pd.DataFrame([{'objective':'intra','node_id':node,'fixed':bool(fixed[node]),
        'selected':node in selected,'score':float(score[node]),
        'signed_gradient_x':float(signed[node,0]),'signed_gradient_y':float(signed[node,1]),
        **{f'frame{frame}_gradient_norm':float(stacked[j,node].norm()) for j,frame in enumerate(FRAMES)}}
        for node in range(len(atoms))]).to_csv(target/'node_gradients.csv',index=False)
    old.dump(target/'selection.json',{'trajectory_id':index,'source':'stiffness_low',
        'model_seed':123,'model_sha256':old.sha(old.MODEL/'ae.pt'),
        'model_recipe_sha256':old.sha(old.MODEL/'recipe.json'),
        'network_sha256':old.sha(network),'trajectory_sha256':record['trajectory_sha256'],
        'frames':FRAMES,'fixed_node_ids':torch.where(fixed)[0].tolist(),
        'nodes_total':len(atoms),'movable_count':len(movable),'top_count':count,
        'mean_original_rest_length':mean_rest,'zero_edit_parity':parities,
        'finite_difference':{'frame':10,'node_id':first,'ladder':ladder},
        'score':'mean over frames of norm of each per-frame conditional gradient',
        'signed_direction':'mean of signed per-frame gradients; not norm of mean for ranking',
        'gradient_route':'anchored float64 conditional AE with float64 normalized_delta/compact_stored packing; observed x_t and reference x0 shifted together; original physical w=K*L0 conserved',
        'script_sha256':old.sha(Path(__file__)),
        'anchored_route_sha256':old.sha(Path(__file__).parent/'precision_route.py'),
        'precision_packer_sha256':old.sha(Path(__file__).parent/'precision_packer.py'),
        'underlying_rank_helper_sha256':old.sha(PRIOR/'rank_nodes.py'),
        'job_id':os.environ.get('PBS_JOBID')})
    print(json.dumps({'index':index,'parity':parities,'finite_difference':ladder,
                      'top_count':count},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
