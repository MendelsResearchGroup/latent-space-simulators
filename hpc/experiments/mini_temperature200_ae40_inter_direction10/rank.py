"""Frozen AE40 inter-only conditional geometry/K gradients for IDs 81–90."""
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
PRIOR = ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
sys.path[:0] = [str(ROOT/'src'), str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'tools/analysis'), str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
                str(PRIOR)]
import rank_nodes as old
from rank_nodes_v2 import latent
from graph_utils.box import Box

OUT = ROOT/'notebooks/results/mini_temperature200_ae40_inter_direction10'
IDS = tuple(range(81,91))
CAL = tuple(range(60,80))


def main(index: int) -> None:
    if index not in IDS:
        raise ValueError(index)
    target = OUT/'stage1'/f'network_{index:05d}'
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    recipe = json.loads((old.MODEL/'recipe.json').read_text())
    bundle = old._load_ae_cache(old.MODEL/'ae.pt',recipe['config'],device='cpu')
    if bundle['params']['edge_mode'] != 'compact_stored':
        raise ValueError('Unexpected edge mode')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters():
        parameter.requires_grad_(False)
    manifest = json.loads(old.MANIFEST.read_text())
    record = manifest['datasets']['stiffness_low']['records'][index]
    if old.sha(Path(record['trajectory_path'])) != record['trajectory_sha256']:
        raise ValueError('Original trajectory hash mismatch')
    sim = old.load_one(bundle,manifest,'stiffness_low',index)[:1]
    network = old.ORIGINALS/f'network_{index:05d}'/'network.lmp'
    lines = network.read_text().splitlines(keepends=True)
    atoms,_ = old.original_atoms(lines,len(sim[0].x))
    coeff,bonds = old.parse_lammps_data(lines)
    pairs = [tuple(sorted(map(int,p))) for p in sim[0].edge_index.T.tolist()]
    if set(pairs) != set(bonds):
        raise ValueError('Original physical/model topology mismatch')
    physical_k = np.asarray([coeff[bonds[p]][1] for p in pairs])
    physical_rest = np.asarray([coeff[bonds[p]][2] for p in pairs])
    graph_k = sim[0].reference_context_edge_attr[:,3].numpy()
    if np.max(abs(physical_k-graph_k)) > 5.1e-7:
        raise ValueError('Original physical/model K mismatch')
    original_w = torch.tensor(physical_k*physical_rest,dtype=torch.float32)
    raw = copy.deepcopy(sim[0]); raw.x = sim[0].reference_context_positions.clone()
    raw.edge_attr = sim[0].reference_context_edge_attr.clone()
    half = sim[0].reference_box_half_extent; center = sim[0].reference_box_center
    raw.box = Box(float(center[0]-half[0]),float(center[0]+half[0]),
                  float(center[1]-half[1]),float(center[1]+half[1]),-.1,.1)
    _,fixed,_,_ = old.boundary_constraints(sim[0],raw)
    if fixed.numel()!=len(atoms):
        raise ValueError('Original boundary mask mismatch')
    partner=[]
    for candidate in CAL:
        other=old.load_one(bundle,manifest,'stiffness_low',candidate)[:1]
        partner.append((candidate,old.standard(bundle,other,0)))
    bundle['ae'].double()
    bundle['normalizers']={key:(value.double() if isinstance(value,torch.Tensor) else value)
                           for key,value in bundle['normalizers'].items()}
    delta=torch.zeros((len(atoms),2),dtype=torch.float32,requires_grad=True)
    z0=latent(bundle,sim,atoms,original_w,delta,0)
    reference=old.standard(bundle,sim,0)
    bundle['ae'].double()
    parity=float((z0.detach()-reference).abs().max())
    if parity>1e-5:
        raise ValueError(f'Zero-edit AE parity failed: {parity}')
    nearest_id,nearest_z=min(partner,key=lambda pair:(float((z0.detach()-pair[1]).norm()),pair[0]))
    between=z0.detach()-nearest_z
    if float(between.norm())<=0:
        raise ValueError('Undefined nearest-partner direction')
    between=between/between.norm()
    gradient=torch.autograd.grad(z0.dot(between),delta)[0].detach()
    score=gradient.norm(dim=1)
    movable=torch.where(~fixed)[0].tolist()
    count=math.ceil(.05*len(movable))
    order=sorted(movable,key=lambda node:(-float(score[node]),node))
    selected=order[:count]
    if not selected or any(not torch.isfinite(gradient[node]).all() or score[node]<=0 for node in selected):
        raise ValueError('Undefined selected inter gradient')
    first=selected[0]
    direction=gradient[first]/gradient[first].norm()
    mean_rest=float(np.mean(physical_rest))
    analytic=float(gradient[first].dot(direction))
    ladder=[]
    for fraction in (.001,.002,.005):
        eps=fraction*mean_rest
        def response(sign):
            trial=torch.zeros_like(delta); trial[first]=sign*eps*direction
            return float(latent(bundle,sim,atoms,original_w,trial,0).dot(between))
        numeric=(response(1)-response(-1))/(2*eps)
        ladder.append({'epsilon':eps,'analytic':analytic,'numeric':numeric,
                       'within_tolerance':abs(numeric-analytic)<=max(1e-4,.05*abs(analytic))})
    if sum(row['within_tolerance'] for row in ladder)<2:
        raise ValueError(f'Inter geometry/K finite difference failed: {ladder}')
    target.mkdir(parents=True)
    pd.DataFrame([{'objective':'inter','node_id':node,'fixed':bool(fixed[node]),
                   'selected':node in selected,'score':float(score[node]),
                   'signed_gradient_x':float(gradient[node,0]),
                   'signed_gradient_y':float(gradient[node,1])}
                  for node in range(len(atoms))]).to_csv(target/'node_gradients.csv',index=False)
    old.dump(target/'selection.json',{'trajectory_id':index,'source':'stiffness_low',
        'model_seed':123,'model_sha256':old.sha(old.MODEL/'ae.pt'),
        'model_recipe_sha256':old.sha(old.MODEL/'recipe.json'),
        'network_sha256':old.sha(network),'trajectory_sha256':record['trajectory_sha256'],
        'calibration_ids':CAL,'nearest_partner_id':nearest_id,
        'fixed_node_ids':torch.where(fixed)[0].tolist(),'nodes_total':len(atoms),
        'movable_count':len(movable),'top_count':count,'mean_original_rest_length':mean_rest,
        'zero_edit_parity':parity,'finite_difference':{'node_id':first,'ladder':ladder},
        'gradient_route':'anchored float64 conditional AE geometry/K at frame0; original observed displacement held fixed; original physical w=K*L0 conserved',
        'direction':'z0 minus nearest same-family calibration z0; + away, - toward',
        'script_sha256':old.sha(Path(__file__)),
        'anchored_route_sha256':old.sha(PRIOR/'rank_nodes_v2.py'),
        'underlying_rank_helper_sha256':old.sha(PRIOR/'rank_nodes.py'),
        'job_id':os.environ.get('PBS_JOBID')})
    print(json.dumps({'index':index,'partner':nearest_id,'parity':parity,
                      'finite_difference':ladder,'top_count':count},indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
