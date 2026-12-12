"""Focused zero-edit decoder parity and new objective gradient audit."""
from __future__ import annotations
import copy,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_autonomous_improvements_v1 import prepare as p
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import route
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from lss.dynamics._compat.training import decode_latent_positions

def main():
    torch.set_num_threads(4)
    info,bundle,sim,_,_=observed.load_inputs(85,(0,))
    dyn,stats=pilot.load_models();bundle['dyn']=dyn;bundle['latent_stats']=stats
    zero=np.zeros_like(info['atoms']);x=torch.tensor(zero,dtype=torch.float64,requires_grad=True)
    sides={k:list(map(int,v)) for k,v in p.directional_side_indices_from_box(sim[0],quantile=.1).items()}
    score,diag=p.physical_prediction(bundle,sim,info['atoms'],x,sides)
    if score is None:raise ValueError(f'Original direct p invalid: {diag}')
    item=route.edited_frame_zero(sim,info['atoms'],x)
    _,_,states=route.rollout_latents(bundle,sim,info['atoms'],x,(10,))
    item32=item.clone()
    item32.apply(lambda value:value.detach().float() if value.is_floating_point() else value.detach())
    canonical=decode_latent_positions(copy.deepcopy(bundle['ae']).float(),[item32],states[10].float(),0,pos_dim=2,
        ae_target_mode='normalized_delta',normalizers={k:v.float() if isinstance(v,torch.Tensor) else v for k,v in bundle['normalizers'].items()},device='cpu').double()
    edge=(item.reference_context_edge_attr.double()-bundle['normalizers']['ref_edge_mean'])/bundle['normalizers']['ref_edge_std']
    h0=bundle['ae'].encode_reference_graph(item.reference_context_positions.double(),edge,item.edge_index.long())
    batch=torch.zeros(item.x.shape[0],dtype=torch.long)
    target=bundle['ae'].decode(states[10].unsqueeze(0),h0,batch)*bundle['normalizers']['target_std']+bundle['normalizers']['target_mean']
    ref=item.x[:,:2].double();span=(ref.max(0).values-ref.min(0).values).clamp_min(1e-6)
    ours=ref+target[:,:2]*span
    parity=float((ours-canonical).abs().max())
    if parity>1e-3:raise ValueError(f'Canonical zero-edit decoder mismatch: {parity}')
    gradient=torch.autograd.grad(score,x)[0].detach().numpy()
    node=int(np.argmax(np.linalg.norm(gradient,axis=1)*(~info['fixed'].detach().numpy().astype(bool))))
    axis=int(np.argmax(np.abs(gradient[node])));eps=1e-5
    probes=[]
    for sign in (-1,1):
        proposal=zero.copy();proposal[node,axis]=sign*eps
        value,_=p.physical_prediction(bundle,sim,info['atoms'],torch.tensor(proposal,dtype=torch.float64),sides)
        if value is None:raise ValueError('FD probe invalid')
        probes.append(float(value.detach()))
    fd=(probes[1]-probes[0])/(2*eps)
    relative=abs(fd-gradient[node,axis])/max(1e-8,abs(fd),abs(gradient[node,axis]))
    if relative>1e-2:raise ValueError(f'Direct p gradient mismatch: {relative}')
    calibration=json.loads((pilot.CAL/'calibration.json').read_text())
    with np.load(pilot.CAL/'calibration_paths.npz') as saved:paths={key:saved[key] for key in ('ids','z')}
    directions,selection=p.local_directions(bundle,sim,info['atoms'],torch.tensor(zero,dtype=torch.float64),calibration,paths)
    local=float(p.Score('local_direction',sides).score_edit(bundle,sim,info['atoms'],torch.tensor(zero,dtype=torch.float64),directions).detach())
    parity_local=abs(local-float(pilot.score('rollout',bundle,sim,info['atoms'],torch.tensor(zero,dtype=torch.float64),directions).detach()))
    if parity_local>1e-12:raise ValueError('Local frozen-direction score mismatch')
    domains={'85':diag}
    for other in (107,115):
        other_info,other_bundle,other_sim,_,_=observed.load_inputs(other,(0,))
        other_bundle['dyn']=dyn;other_bundle['latent_stats']=stats
        other_sides={k:list(map(int,v)) for k,v in p.directional_side_indices_from_box(other_sim[0],quantile=.1).items()}
        _,other_diag=p.physical_prediction(other_bundle,other_sim,other_info['atoms'],torch.tensor(np.zeros_like(other_info['atoms']),dtype=torch.float64),other_sides)
        if not other_diag['valid']:raise ValueError(f'Original direct p invalid: {other}, {other_diag}')
        domains[str(other)]=other_diag
    out={'decoder_zero_edit_max_normalized_error':parity,'direct_p_original_by_id':domains,'finite_difference':fd,
        'autograd':float(gradient[node,axis]),'gradient_relative_error':relative,'gradient_node':node,'gradient_axis':axis,
        'local_direction_score_parity_error':parity_local,'local_selection':selection,'protocol_sha256':p.base.sha(p.CODE/'protocol.json')}
    p.base.dump(p.OUT/'focused_audit.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='local_selection'},indent=2),flush=True)

if __name__=='__main__':main()
