"""Rank both frozen AE40 node interventions on node_low IDs 81–90."""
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
from precision_route import latent
from graph_utils.box import Box

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_full10'
IDS=tuple(range(81,91));CAL=tuple(range(60,80));FRAMES=(1,5,10,20,50)

def original_path(record,index):
    path=Path(record['trajectory_path']).parent.parent/'runs'/f'network_{index:05d}'/'network.lmp'
    if not path.is_file(): raise FileNotFoundError(path)
    return path

def fd_ladder(delta,gradient,direction,first,mean_rest,response):
    analytic=float(gradient[first].dot(direction));ladder=[]
    for fraction in (.001,.002,.005):
        eps=fraction*mean_rest
        trial=torch.zeros_like(delta);trial[first]=eps*direction;plus=float(response(trial))
        trial[first]=-eps*direction;minus=float(response(trial))
        numeric=(plus-minus)/(2*eps)
        ladder.append({'epsilon':eps,'analytic':analytic,'numeric':numeric,
                       'within_tolerance':abs(numeric-analytic)<=max(1e-4,.05*abs(analytic))})
    if sum(row['within_tolerance'] for row in ladder)<2:
        raise ValueError(f'Frozen objective FD failed at node {first}: {ladder}')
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
    if set(pairs)!=set(bonds): raise ValueError('Original physical/model topology mismatch')
    physical_k=np.asarray([coeff[bonds[p]][1] for p in pairs]);physical_rest=np.asarray([coeff[bonds[p]][2] for p in pairs])
    if np.max(np.abs(physical_k*physical_rest-1))>2e-6: raise ValueError('Unexpected node-source spring product')
    graph_k=sim[0].reference_context_edge_attr[:,3].numpy()
    if np.max(abs(physical_k-graph_k))>5.1e-7: raise ValueError('Original physical/model K mismatch')
    w=torch.tensor(physical_k*physical_rest,dtype=torch.float64)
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
    delta=torch.zeros((len(atoms),2),dtype=torch.float64);parity={}
    for frame in (0,)+FRAMES:
        measured=latent(bundle,sim,atoms,w,delta,frame).detach();reference=old.standard(bundle,sim,frame)
        bundle['ae'].double();parity[str(frame)]=float((measured-reference).abs().max())
    if max(parity.values())>1e-5: raise ValueError(f'Zero-edit AE parity failed: {parity}')
    delta.requires_grad_(True);z0=latent(bundle,sim,atoms,w,delta,0)
    nearest_id,nearest_z=min(partners,key=lambda row:(float((z0.detach()-row[1]).norm()),row[0]))
    away=z0.detach()-nearest_z
    if float(away.norm())<=0: raise ValueError('Undefined inter latent direction')
    away=away/away.norm()
    inter_gradient=torch.autograd.grad(z0.dot(away),delta,retain_graph=True)[0].detach()
    gradients=[];tangents={}
    for frame in FRAMES:
        z=latent(bundle,sim,atoms,w,delta,frame);previous=latent(bundle,sim,atoms,w,delta,frame-1)
        tangent=z.detach()-previous.detach()
        if float(tangent.norm())<=0: raise ValueError(f'Undefined frame-{frame} tangent')
        tangent=tangent/tangent.norm();tangents[frame]=tangent
        gradients.append(torch.autograd.grad((z-z0).dot(tangent),delta,retain_graph=True)[0].detach())
    stacked=torch.stack(gradients)
    objectives={'intra':(stacked.norm(dim=2).mean(0),stacked.mean(0),stacked[FRAMES.index(10)]),
                'inter':(inter_gradient.norm(dim=1),inter_gradient,inter_gradient)}
    movable=torch.where(~fixed)[0].tolist();count=math.ceil(.05*len(movable));mean_rest=float(np.mean(physical_rest))
    rows=[];selected={};ladders={}
    for objective,(score,signed,gate_gradient) in objectives.items():
        top=sorted(movable,key=lambda node:(-float(score[node]),node))[:count]
        if not top or any(not torch.isfinite(signed[node]).all() or signed[node].norm()<=0 for node in top):
            raise ValueError(f'Undefined {objective} selected gradient')
        selected[objective]=top;first=top[0];direction=signed[first]/signed[first].norm()
        if objective=='inter': response=lambda trial:latent(bundle,sim,atoms,w,trial,0).dot(away)
        else: response=lambda trial:(latent(bundle,sim,atoms,w,trial,10)-latent(bundle,sim,atoms,w,trial,0)).dot(tangents[10])
        ladders[objective]={'frame':10 if objective=='intra' else 0,'node_id':first,
                            'ladder':fd_ladder(delta,gate_gradient,direction,first,mean_rest,response)}
        rows.extend({'objective':objective,'node_id':node,'fixed':bool(fixed[node]),'selected':node in top,
                     'score':float(score[node]),'signed_gradient_x':float(signed[node,0]),
                     'signed_gradient_y':float(signed[node,1]),
                     **({f'frame{frame}_gradient_norm':float(stacked[j,node].norm())
                         for j,frame in enumerate(FRAMES)} if objective=='intra' else {})}
                    for node in range(len(atoms)))
    target.mkdir(parents=True);pd.DataFrame(rows).to_csv(target/'node_gradients.csv',index=False)
    old.dump(target/'selection.json',{'trajectory_id':index,'source':'node_low','model_seed':123,
        'model_sha256':old.sha(old.MODEL/'ae.pt'),'model_recipe_sha256':old.sha(old.MODEL/'recipe.json'),
        'network_sha256':old.sha(network),'trajectory_sha256':record['trajectory_sha256'],
        'calibration_ids':CAL,'nearest_partner_id':nearest_id,'frames':FRAMES,
        'fixed_node_ids':torch.where(fixed)[0].tolist(),'nodes_total':len(atoms),'movable_count':len(movable),
        'top_count':count,'mean_original_rest_length':mean_rest,'original_w_min':float(w.min()),
        'original_w_max':float(w.max()),'zero_edit_parity':parity,'finite_difference':ladders,
        'selected_node_ids':selected,'intra_score':'mean per-frame conditional gradient norm',
        'intra_signed_direction':'mean signed per-frame gradient',
        'inter_direction':'source z0 minus nearest node_low calibration z0; positive away',
        'gradient_route':'anchored float64 geometry/feature packing; original per-edge w=K*L0 conserved',
        'script_sha256':old.sha(Path(__file__)),'anchored_route_sha256':old.sha(Path(__file__).parent/'precision_route.py'),
        'precision_packer_sha256':old.sha(Path(__file__).parent/'precision_packer.py'),
        'underlying_rank_helper_sha256':old.sha(PRIOR/'rank_nodes.py'),'job_id':os.environ.get('PBS_JOBID')})
    print(json.dumps({'index':index,'partner':nearest_id,'parity':parity,'finite_difference':ladders,
                      'top_count':count},indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
