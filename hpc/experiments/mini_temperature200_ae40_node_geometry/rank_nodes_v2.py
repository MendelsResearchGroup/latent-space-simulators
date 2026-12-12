"""Precision repair: anchored double geometry differences for AE40 attribution.

V1 production float32 feature assembly passed ID95 but failed ID80's bounded
finite-difference gate. This route preserves each serialized zero-edit feature,
then adds geometry and K changes calculated in float64. It is a new frozen
stage; V1 artifacts are retained and never reused for this cohort.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
import rank_nodes as original
from lss.dynamics.simulation import batch_delta_graphs


def anchored(vector,stored_vector,stored_length,edge_index,box):
    """Return exact zero-edit stored values plus smooth double differences."""
    baseline,length0=original.min_image(vector,edge_index,box)
    return baseline,length0


def latent(bundle,sim,atoms,original_w,delta,frame):
    ref=sim[0];pairs=ref.edge_index.long()
    half=ref.reference_box_half_extent.double()
    box=2*half
    move=delta.double()
    source=torch.as_tensor(atoms,dtype=torch.float64)
    _,rest0=original.min_image(source,pairs,box)
    _,rest=original.min_image(source+move,pairs,box)
    if bool((rest<=0).any()):
        raise ValueError('Collapsed spring')
    kchange=original_w.double()*(1/rest-1/rest0)
    shifted=[]
    for graph in sim[:frame+1]:
        item=copy.copy(graph)
        baseline_x=graph.x.double()
        item.x=baseline_x.clone()
        item.x[:,:2]=baseline_x[:,:2]+move/half
        if hasattr(graph,'pos') and isinstance(graph.pos,torch.Tensor):
            item.pos=item.x[:,:2]
        image_box=graph.box_tensor.double()
        vector0,length0=original.min_image(baseline_x[:,:2],pairs,image_box)
        vector,length=original.min_image(item.x[:,:2],pairs,image_box)
        stored=graph.edge_attr.double()
        item.edge_attr=torch.cat((stored[:,:2]+vector-vector0,
                                  (stored[:,2]+length-length0)[:,None],
                                  (stored[:,3]+kchange)[:,None]),dim=1)
        shifted.append(item)
    stored_ref=ref.reference_context_edge_attr.double()
    vector0,length0=original.min_image(ref.reference_context_positions[:,:2].double(),pairs,box)
    reference=ref.reference_context_positions[:,:2].double()+move
    vector,length=original.min_image(reference,pairs,box)
    shifted[0].reference_context_positions=reference
    shifted[0].reference_context_edge_attr=torch.cat((stored_ref[:,:2]+vector-vector0,
        (stored_ref[:,2]+length-length0)[:,None],(stored_ref[:,3]+kchange)[:,None]),dim=1)
    packed=batch_delta_graphs([shifted],[(0,frame)],pos_dim=2,device='cpu',
        node_feature_mode=bundle['params']['node_feature_mode'],edge_mode=bundle['params']['edge_mode'])
    norm=bundle['normalizers']
    node=(packed['node_feature'].double()-norm['node_feature_mean'])/norm['node_feature_std']
    edge=(packed['edge_attr'].double()-norm['edge_mean'])/norm['edge_std']
    ref_edge=(packed['ref_edge_attr'].double()-norm['ref_edge_mean'])/norm['ref_edge_std']
    z,_=bundle['ae'].encode(node,packed['ref_pos'].double(),edge,ref_edge,
                            packed['edge_index'],packed['batch'])
    return z[0]


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    args=parser.parse_args()
    original.OUT=original.OUT/'v2'
    original.latent=latent
    original.main(args.index)
    selection=original.OUT/'stage1'/f'network_{args.index:05d}'/'selection.json'
    record=json.loads(selection.read_text())
    record['precision_driver_sha256']=original.sha(Path(__file__))
    record['precision_route']='float64 geometry/K differences anchored to exact stored zero-edit edge channels; frozen double encoder'
    original.dump(selection,record)
