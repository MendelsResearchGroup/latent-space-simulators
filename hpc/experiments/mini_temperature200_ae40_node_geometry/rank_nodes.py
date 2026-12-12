"""Frozen AE40 conditional node-geometry sensitivity, stiffness family only."""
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

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'src'), str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'tools/analysis'), str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.simulation import batch_delta_graphs
from lss.dynamics.training import encode_frame_latent
from lss.engineering.geometry import boundary_constraints
from run_200md_rc_edge_sensitivity import load_one
from prepare_rc_physical import dump, parse_lammps_data, sha
from select_rc_node_geometry import original_atoms, min_image
from graph_utils.box import Box

OUT = ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry'
MODEL = ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST = ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
ORIGINALS = ROOT.parent/'MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs'
IDS = (80,95,106,115,119)
FRAMES = (1,5,10,20,50)
CAL = tuple(range(60,80))


def latent(bundle, sim, atoms, original_w, delta, frame):
    """Conditional AE response: move reference and observed positions together."""
    ref = sim[0]
    pairs = ref.edge_index.long()
    half = ref.reference_box_half_extent.to(delta)
    box = 2*half
    source = torch.as_tensor(atoms, dtype=delta.dtype)
    original_rest = min_image(source, pairs, box)[1]
    changed_rest = min_image(source+delta, pairs, box)[1]
    if bool((changed_rest <= 0).any()):
        raise ValueError('Collapsed spring')
    # Anchor exact zero-edit serialized K while differentiating physical w/L.
    old_k = ref.reference_context_edge_attr[:,3].to(delta)
    stiffness = old_k + original_w*(1/changed_rest-1/original_rest)
    shifted = []
    for graph in sim[:frame+1]:
        item = copy.copy(graph)
        item.x = graph.x.clone()
        item.x[:,:2] = graph.x[:,:2]+delta/half
        if hasattr(graph,'pos') and isinstance(graph.pos,torch.Tensor):
            item.pos = item.x[:,:2]
        vector,length = min_image(item.x[:,:2],pairs,graph.box_tensor.to(delta))
        item.edge_attr = torch.cat((vector,length[:,None],stiffness[:,None]),dim=1)
        shifted.append(item)
    reference = ref.reference_context_positions[:,:2].to(delta)+delta
    vector,length = min_image(reference,pairs,box)
    shifted[0].reference_context_positions = reference
    shifted[0].reference_context_edge_attr = torch.cat((vector,length[:,None],stiffness[:,None]),dim=1)
    packed = batch_delta_graphs([shifted],[(0,frame)],pos_dim=2,device='cpu',
        node_feature_mode=bundle['params']['node_feature_mode'],edge_mode=bundle['params']['edge_mode'])
    norms = bundle['normalizers']
    # Frozen weights are cast to double solely to stabilize finite differences.
    node = (packed['node_feature'].double()-norms['node_feature_mean'])/norms['node_feature_std']
    edge = (packed['edge_attr'].double()-norms['edge_mean'])/norms['edge_std']
    ref_edge = (packed['ref_edge_attr'].double()-norms['ref_edge_mean'])/norms['ref_edge_std']
    z,_ = bundle['ae'].encode(node,packed['ref_pos'].double(),edge,ref_edge,
                              packed['edge_index'],packed['batch'])
    return z[0]


def standard(bundle,sim,frame):
    return encode_frame_latent(bundle['ae'].float(),sim,frame,pos_dim=2,
        node_feature_mode=bundle['params']['node_feature_mode'],
        normalizers={k:(v.float() if isinstance(v,torch.Tensor) else v)
                     for k,v in bundle['normalizers'].items()},device='cpu').detach().double().reshape(-1)


def main(index):
    if index not in IDS:
        raise ValueError(index)
    target = OUT/'stage1'/f'network_{index:05d}'
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    recipe = json.loads((MODEL/'recipe.json').read_text())
    bundle = _load_ae_cache(MODEL/'ae.pt',recipe['config'],device='cpu')
    if bundle['params']['edge_mode'] != 'compact_stored':
        raise ValueError('Unexpected edge mode')
    bundle['ae'].eval()
    for p in bundle['ae'].parameters():
        p.requires_grad_(False)
    manifest = json.loads(MANIFEST.read_text())
    record = manifest['datasets']['stiffness_low']['records'][index]
    if sha(Path(record['trajectory_path'])) != record['trajectory_sha256']:
        raise ValueError('Trajectory hash mismatch')
    sim = load_one(bundle,manifest,'stiffness_low',index)[:51]
    network = ORIGINALS/f'network_{index:05d}'/'network.lmp'
    lines = network.read_text().splitlines(keepends=True)
    atoms,_ = original_atoms(lines,len(sim[0].x))
    coeff,bonds = parse_lammps_data(lines)
    pairs = [tuple(sorted(map(int,p))) for p in sim[0].edge_index.T.tolist()]
    if set(pairs)!=set(bonds):
        raise ValueError('Topology mismatch')
    physical_k = np.array([coeff[bonds[p]][1] for p in pairs])
    physical_rest = np.array([coeff[bonds[p]][2] for p in pairs])
    graph_k = sim[0].reference_context_edge_attr[:,3].numpy()
    if np.max(abs(physical_k-graph_k))>5.1e-7:
        raise ValueError('Physical/model K mismatch')
    w = torch.tensor(physical_k*physical_rest,dtype=torch.float32)
    raw = copy.deepcopy(sim[0]);raw.x=sim[0].reference_context_positions.clone()
    raw.edge_attr=sim[0].reference_context_edge_attr.clone()
    half=sim[0].reference_box_half_extent;center=sim[0].reference_box_center
    raw.box=Box(float(center[0]-half[0]),float(center[0]+half[0]),
                float(center[1]-half[1]),float(center[1]+half[1]),-.1,.1)
    _,fixed,_,_ = boundary_constraints(sim[0],raw)
    nodes=len(atoms);top_count=math.ceil(.01*nodes)
    partner=[]
    for candidate in CAL:
        other=load_one(bundle,manifest,'stiffness_low',candidate)[:1]
        partner.append((candidate,standard(bundle,other,0)))
    bundle['ae'].double()
    bundle['normalizers']={k:(v.double() if isinstance(v,torch.Tensor) else v)
                           for k,v in bundle['normalizers'].items()}
    delta=torch.zeros((nodes,2),dtype=torch.float32,requires_grad=True)
    z0=latent(bundle,sim,atoms,w,delta,0)
    parities={}
    for frame in (0,)+FRAMES:
        measured=latent(bundle,sim,atoms,w,delta,frame).detach()
        # standard() casts the same AE back to float32, so recast to double.
        reference=standard(bundle,sim,frame)
        bundle['ae'].double()
        parities[str(frame)]=float((measured-reference).abs().max())
    if max(parities.values())>1e-5:
        raise ValueError(f'Zero-edit AE parity failed: {parities}')
    nearest_id,nearest_z=min(partner,key=lambda item:(float((z0.detach()-item[1]).norm()),item[0]))
    between=z0.detach()-nearest_z;between=between/between.norm()
    inter=torch.autograd.grad(z0.dot(between),delta,retain_graph=True)[0].detach()
    tangents={};intra=[]
    for frame in FRAMES:
        z=latent(bundle,sim,atoms,w,delta,frame)
        previous=latent(bundle,sim,atoms,w,delta,frame-1)
        tangent=(z.detach()-previous.detach());tangent=tangent/tangent.norm()
        tangents[frame]=tangent
        intra.append(torch.autograd.grad((z-z0).dot(tangent),delta,retain_graph=True)[0].detach())
    intra=torch.stack(intra)
    scores={'intra':intra.norm(dim=2).mean(0),'inter':inter.norm(dim=1)}
    signed={'intra':intra.mean(0),'inter':inter}
    selected={};rows=[];fd={}
    radius=.01*float(np.mean(list(v[2] for v in coeff.values())))
    for objective in ('intra','inter'):
        order=sorted((i for i in range(nodes) if not fixed[i]),key=lambda i:(-float(scores[objective][i]),i))
        chosen=[]
        for node in order[:top_count]:
            direction=signed[objective][node]
            if float(direction.norm())<1e-12:
                raise ValueError('Zero signed direction')
            chosen.append({'node_id':node,'score':float(scores[objective][node]),
                           'signed_gradient_xy':direction.tolist(),
                           'direction_xy':(direction/direction.norm()).tolist()})
        selected[objective]={'top_nodes':chosen}
        node=chosen[0]['node_id'];direction=torch.tensor(chosen[0]['direction_xy'],dtype=delta.dtype)
        def scalar(amount):
            trial=torch.zeros_like(delta);trial[node]=amount*direction
            start=latent(bundle,sim,atoms,w,trial,0)
            return float(start.dot(between) if objective=='inter' else
                (latent(bundle,sim,atoms,w,trial,10)-start).dot(tangents[10]))
        analytic=float((inter if objective=='inter' else intra[FRAMES.index(10)])[node].dot(direction))
        ladder=[]
        for fraction in (.001,.002,.005):
            eps=fraction*radius/.01
            numeric=(scalar(eps)-scalar(-eps))/(2*eps)
            ladder.append({'epsilon':eps,'analytic':analytic,'numeric':numeric,
                           'within_tolerance':abs(numeric-analytic)<=max(1e-4,.05*abs(analytic))})
        if sum(row['within_tolerance'] for row in ladder)<2:
            raise ValueError(f'{objective} geometry/K finite difference failed: {ladder}')
        fd[objective]={'node_id':node,'ladder':ladder}
        for i in range(nodes):
            rows.append({'objective':objective,'node_id':i,'fixed':bool(fixed[i]),
                         'selected':i in order[:top_count],'score':float(scores[objective][i]),
                         'signed_gradient_x':float(signed[objective][i,0]),
                         'signed_gradient_y':float(signed[objective][i,1]),
                         **{f'frame{frame}_gradient_norm':float(intra[j,i].norm())
                            for j,frame in enumerate(FRAMES)}})
    target.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(target/'node_gradients.csv',index=False)
    dump(target/'selection.json',{'trajectory_id':index,'source':'stiffness_low','model_seed':123,
        'model_sha256':sha(MODEL/'ae.pt'),'model_recipe_sha256':sha(MODEL/'recipe.json'),
        'network_sha256':sha(network),'trajectory_sha256':record['trajectory_sha256'],
        'frames':FRAMES,'calibration_ids':CAL,'nearest_partner_id':nearest_id,
        'fixed_node_ids':torch.where(fixed)[0].tolist(),'nodes_total':nodes,
        'top_count':top_count,'mean_original_rest_length':radius/.01,'candidate_radius':radius,
        'zero_edit_parity':parities,'finite_difference':fd,'objectives':selected,
        'gradient_route':'conditional observed displacement fixed; x0 and xt shifted together; w=original physical K*L0 is fixed while incident K=w/Lnew',
        'gradient_precision':'float32 production feature packing; frozen AE cast to float64 for encoding/FD',
        'script_sha256':sha(Path(__file__)),'job_id':os.environ.get('PBS_JOBID')})
    print(json.dumps({'index':index,'parity':parities,'fd':fd,'top':selected},indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
