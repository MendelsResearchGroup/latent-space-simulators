"""Rank the independent AE route while auditing, not assuming, original K*L0."""
from __future__ import annotations
import copy, json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),str(ROOT/'tools/analysis'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR)]
import rank_nodes as old
from independent_route import latent
from graph_utils.box import Box

JOINT_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
IDS=(80,)+tuple(range(91,120));CAL=tuple(range(60,80));FRAMES=(1,5,10,20,50)

def original_path(record,index):
    path=Path(record['trajectory_path']).parent.parent/'runs'/f'network_{index:05d}'/'network.lmp'
    if not path.is_file(): raise FileNotFoundError(path)
    return path

def fd_ladder(delta_pos,delta_k,gradient,direction,first,scale,response,component):
    analytic=float((gradient[first]*direction).sum());ladder=[]
    for fraction in (.001,.002,.005):
        eps=fraction*scale
        plus_pos=torch.zeros_like(delta_pos);plus_k=torch.zeros_like(delta_k)
        minus_pos=torch.zeros_like(delta_pos);minus_k=torch.zeros_like(delta_k)
        if component=='node': plus_pos[first]=eps*direction;minus_pos[first]=-eps*direction
        elif component=='edge': plus_k[first]=eps*direction;minus_k[first]=-eps*direction
        else: raise ValueError(component)
        plus=float(response(plus_pos,plus_k));minus=float(response(minus_pos,minus_k))
        numeric=(plus-minus)/(2*eps)
        ladder.append({'epsilon':eps,'analytic':analytic,'numeric':numeric,
                       'within_tolerance':abs(numeric-analytic)<=max(1e-4,.05*abs(analytic))})
    if sum(row['within_tolerance'] for row in ladder)<2:
        raise ValueError(f'Frozen {component} objective FD failed at {first}: {ladder}')
    return ladder

def main(index:int)->None:
    if index not in IDS: raise ValueError(index)
    target=OUT/'stage1'/f'network_{index:05d}'
    if target.exists(): raise FileExistsError(target)
    torch.set_num_threads(4)
    recipe=json.loads((old.MODEL/'recipe.json').read_text())
    bundle=old._load_ae_cache(old.MODEL/'ae.pt',recipe['config'],device='cpu')
    if (bundle['params']['edge_mode'],bundle['params']['node_feature_mode'])!=('compact_stored','normalized_delta'):
        raise ValueError('Unexpected frozen AE feature route')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters(): parameter.requires_grad_(False)
    manifest=json.loads(old.MANIFEST.read_text());record=manifest['datasets']['node_low']['records'][index]
    if old.sha(Path(record['trajectory_path']))!=record['trajectory_sha256']:
        raise ValueError('Original trajectory hash mismatch')
    sim=old.load_one(bundle,manifest,'node_low',index)[:51]
    if len(sim)!=51: raise ValueError('Expected 51 observed frames')
    network=original_path(record,index);lines=network.read_text().splitlines(keepends=True)
    atoms,_=old.original_atoms(lines,len(sim[0].x));coeff,bonds=old.parse_lammps_data(lines)
    pairs=[tuple(sorted(map(int,p))) for p in sim[0].edge_index.T.tolist()]
    if len(set(pairs))!=len(pairs) or set(pairs)!=set(bonds):
        raise ValueError('Original undirected physical/model topology mismatch')
    physical_k=np.asarray([coeff[bonds[p]][1] for p in pairs]);physical_rest=np.asarray([coeff[bonds[p]][2] for p in pairs])
    if not (np.isfinite(physical_k).all() and np.isfinite(physical_rest).all() and
            np.all(physical_k>0) and np.all(physical_rest>0)):
        raise ValueError('Invalid original physical K or rest length')
    graph_k=sim[0].reference_context_edge_attr[:,3].numpy()
    if np.max(abs(physical_k-graph_k))>5.1e-7: raise ValueError('Original physical/model K mismatch')
    raw=copy.deepcopy(sim[0]);raw.x=sim[0].reference_context_positions.clone();raw.edge_attr=sim[0].reference_context_edge_attr.clone()
    half=sim[0].reference_box_half_extent;center=sim[0].reference_box_center
    raw.box=Box(float(center[0]-half[0]),float(center[0]+half[0]),float(center[1]-half[1]),float(center[1]+half[1]),-.1,.1)
    _,fixed,_,_=old.boundary_constraints(sim[0],raw)
    if fixed.numel()!=len(atoms): raise ValueError('Original fixed-side mask mismatch')
    partners=[]
    for candidate in CAL:
        other=old.load_one(bundle,manifest,'node_low',candidate)[:1]
        partners.append((candidate,old.standard(bundle,other,0)))
    bundle['ae'].double()
    bundle['normalizers']={key:(value.double() if isinstance(value,torch.Tensor) else value)
                           for key,value in bundle['normalizers'].items()}
    delta_pos=torch.zeros((len(atoms),2),dtype=torch.float64)
    delta_k=torch.zeros(len(pairs),dtype=torch.float64);parity={}
    for frame in (0,)+FRAMES:
        measured=latent(bundle,sim,atoms,delta_pos,delta_k,frame).detach()
        reference=old.standard(bundle,sim,frame)
        bundle['ae'].double();parity[str(frame)]=float((measured-reference).abs().max())
    if max(parity.values())>1e-5: raise ValueError(f'Zero-edit AE parity failed: {parity}')
    delta_pos.requires_grad_(True);delta_k.requires_grad_(True)
    z0=latent(bundle,sim,atoms,delta_pos,delta_k,0)
    nearest_id,nearest_z=min(partners,key=lambda row:(float((z0.detach()-row[1]).norm()),row[0]))
    away=z0.detach()-nearest_z
    if float(away.norm())<=0: raise ValueError('Undefined inter latent direction')
    away=away/away.norm()
    inter_pos,inter_k=(part.detach() for part in torch.autograd.grad(z0.dot(away),
        (delta_pos,delta_k),retain_graph=True))
    pos_gradients=[];k_gradients=[];tangents={}
    for frame in FRAMES:
        z=latent(bundle,sim,atoms,delta_pos,delta_k,frame)
        previous=latent(bundle,sim,atoms,delta_pos,delta_k,frame-1)
        tangent=z.detach()-previous.detach()
        if float(tangent.norm())<=0: raise ValueError(f'Undefined frame-{frame} tangent')
        tangent=tangent/tangent.norm();tangents[frame]=tangent
        gpos,gk=torch.autograd.grad((z-z0).dot(tangent),(delta_pos,delta_k),retain_graph=True)
        pos_gradients.append(gpos.detach());k_gradients.append(gk.detach())
    stacked_pos=torch.stack(pos_gradients);stacked_k=torch.stack(k_gradients)
    objectives={'intra':{'node':(stacked_pos.norm(dim=2).mean(0),stacked_pos.mean(0),stacked_pos[FRAMES.index(10)]),
                         'edge':(stacked_k.abs().mean(0),stacked_k.mean(0),stacked_k[FRAMES.index(10)])},
                'inter':{'node':(inter_pos.norm(dim=1),inter_pos,inter_pos),
                         'edge':(inter_k.abs(),inter_k,inter_k)}}
    movable=torch.where(~fixed)[0].tolist();node_count=math.ceil(.05*len(movable))
    edge_count=math.ceil(.05*len(pairs));mean_rest=float(np.mean(physical_rest));mean_k=float(np.mean(physical_k))
    rows=[];selected={};ladders={}
    for objective,components in objectives.items():
        selected[objective]={};ladders[objective]={}
        if objective=='inter':
            response=lambda pos,k:latent(bundle,sim,atoms,pos,k,0).dot(away)
        else:
            response=lambda pos,k:(latent(bundle,sim,atoms,pos,k,10)-
                latent(bundle,sim,atoms,pos,k,0)).dot(tangents[10])
        for component,(score,signed,gate_gradient) in components.items():
            candidates=movable if component=='node' else list(range(len(pairs)))
            count=node_count if component=='node' else edge_count
            top=sorted(candidates,key=lambda item:(-float(score[item]),item))[:count]
            if not top or any(not torch.isfinite(signed[item]).all() or float(signed[item].abs().max())<=0 for item in top):
                raise ValueError(f'Undefined {objective}/{component} selected gradient')
            selected[objective][component]=top
            first=top[0]
            direction=signed[first]/(signed[first].norm() if component=='node' else signed[first].abs())
            ladders[objective][component]={'frame':10 if objective=='intra' else 0,'item_id':first,
                'ladder':fd_ladder(delta_pos,delta_k,gate_gradient,direction,first,
                    mean_rest if component=='node' else mean_k,response,component)}
            for item in range(len(atoms) if component=='node' else len(pairs)):
                row={'objective':objective,'component':component,'item_id':item,
                    'fixed':bool(fixed[item]) if component=='node' else False,
                    'selected':item in top,'score':float(score[item]),
                    'signed_gradient_x':float(signed[item,0]) if component=='node' else float('nan'),
                    'signed_gradient_y':float(signed[item,1]) if component=='node' else float('nan'),
                    'signed_gradient_k':float(signed[item]) if component=='edge' else float('nan')}
                if component=='edge': row.update(node_i=pairs[item][0],node_j=pairs[item][1],
                    bond_type=bonds[pairs[item]],original_k=float(physical_k[item]),
                    original_rest_length=float(physical_rest[item]))
                if objective=='intra':
                    row.update({f'frame{frame}_gradient_magnitude':float(stacked_pos[j,item].norm()
                        if component=='node' else stacked_k[j,item].abs()) for j,frame in enumerate(FRAMES)})
                rows.append(row)
    target.mkdir(parents=True);pd.DataFrame(rows).to_csv(target/'node_gradients.csv',index=False)
    old.dump(target/'selection.json',{'trajectory_id':index,'source':'node_low','model_seed':123,
        'model_sha256':old.sha(old.MODEL/'ae.pt'),'model_recipe_sha256':old.sha(old.MODEL/'recipe.json'),
        'network_sha256':old.sha(network),'trajectory_sha256':record['trajectory_sha256'],
        'calibration_ids':CAL,'nearest_partner_id':nearest_id,'frames':FRAMES,
        'fixed_node_ids':torch.where(fixed)[0].tolist(),'nodes_total':len(atoms),'movable_count':len(movable),
        'top_count':{'node':node_count,'edge':edge_count},'mean_original_rest_length':mean_rest,
        'mean_original_physical_k':mean_k,'original_w_min':float(np.min(physical_k*physical_rest)),
        'original_w_max':float(np.max(physical_k*physical_rest)),'zero_edit_parity':parity,
        'finite_difference':ladders,'selected_item_ids':selected,
        'intra_score':'mean per-frame norm for nodes and mean absolute gradient for springs',
        'intra_signed_direction':'mean signed per-frame gradient independently per component',
        'inter_direction':'source z0 minus nearest node_low calibration z0; positive away',
        'gradient_route':'anchored float64 geometry/feature packing; independent delta_positions and additive physical delta_K; no implicit dK/dx',
        'script_sha256':old.sha(Path(__file__)),'anchored_route_sha256':old.sha(JOINT_CODE/'independent_route.py'),
        'precision_packer_sha256':old.sha(JOINT_CODE/'precision_packer.py'),
        'underlying_rank_helper_sha256':old.sha(PRIOR/'rank_nodes.py'),'job_id':os.environ.get('PBS_JOBID')})
    print(json.dumps({'index':index,'partner':nearest_id,'parity':parity,'finite_difference':ladders,
                      'top_count':{'node':node_count,'edge':edge_count}},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)

