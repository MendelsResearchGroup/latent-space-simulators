"""Shared representation, inputs, and frozen inference."""
import json
from pathlib import Path
import torch
from hpc.experiments.lens_edge_v1 import gpu_ae as A
from lss.dynamics.periodic_encoder import PeriodicReferenceAE
J=A.J
ROOT=J.ROOT/'notebooks/results/lens_invariant_v1'
CODE=Path(__file__).parent
PARAMS=dict(pos_dim=2,node_feature_dim=2,edge_dim=4,hidden_size=96,latent_dim=2,
            latent_tokens=32,reconstruction_dim=2,message_passing_steps=2)
KEYS='node_feature_mean node_feature_std edge_mean edge_std ref_edge_mean ref_edge_std target_mean target_std'.split()

def build(norm):
    m=PeriodicReferenceAE(**PARAMS)
    m.set_edge_normalization(norm['edge_mean'],norm['edge_std'],norm['ref_edge_mean'],norm['ref_edge_std'])
    m.edge_mode='compact_stored'
    m.message_chunk_size=131072
    return m

def prepare(sim,norm):
    # The stored coordinates are in reference half-box units. Use the fixed
    # initial cell width, independent of the extreme nodes after a translation.
    _,target,v,r,u,e=A.prepare(sim,norm)
    x=torch.stack([g.x[:,:2].float() for g in sim]).cuda()
    d=(x-x[0])/2
    d=d-d.round()
    return (d-norm['node_feature_mean'])/norm['node_feature_std'],target,v,r,u,e

def load(seed):
    folder=ROOT/f's{seed}'
    receipt=json.loads((folder/'selected.json').read_text())
    J.checked(folder/'ae.pt',receipt['ae_sha256'])
    J.checked(folder/'recipe.json',receipt['recipe_sha256'])
    chk=torch.load(folder/'ae.pt',map_location='cpu',weights_only=False)
    assert chk['seed']==seed and chk['params']==PARAMS
    norm=chk['stats']
    m=build(norm)
    m.load_state_dict(chk['ae_state_dict'],strict=True)
    return m.eval().requires_grad_(False),norm,receipt

class FrozenDesign:
    def __init__(self,seed):
        ae,norm,_=load(seed)
        self.ae=ae.double()
        self.norm={k:v.double() for k,v in norm.items()}

    def latent(self,r,dx,logk):
        pos=torch.from_numpy(r['ref'])+dx
        cell=torch.from_numpy(r['box'])
        ij=torch.from_numpy(r['edges'])
        i,j=ij
        v=pos[j]-pos[i]
        v=v-cell*(v/cell).round()
        edge=torch.cat((v,v.norm(dim=1,keepdim=True),(torch.from_numpy(r['k'])*logk.exp())[:,None]),1)
        n=self.norm
        h=self.ae.encode_reference_graph(pos,(edge-n['ref_edge_mean'])/n['ref_edge_std'],ij)
        nodes=(-n['node_feature_mean']/n['node_feature_std']).expand(len(pos),2)
        delta=(-n['edge_mean']/n['edge_std']).expand(len(i),4)
        return self.ae.encode_latent_graph(nodes,h,delta,ij).reshape(-1)

def load_opt(seed):
    return FrozenDesign(seed)
