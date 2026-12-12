"""Local data and exact spatial-JEPA architecture for the unified paper tests."""
from __future__ import annotations
import copy, hashlib, json, os, platform, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault('LSS_PROJECT_ROOT', str(ROOT))
sys.path[:0] = [str(ROOT/'src'), str(ROOT), str(ROOT.parent/'lss-dependencies/MetaForge/src')]
from lss.dynamics import spatial_jepa_lowt as S
from lss.dynamics.canonical import make_canonical_autoencoder
from lss.dynamics.simulation import compact_reference_edge_features, reference_positions_for_model
from hpc.experiments.ml_only_engineering.thermal_metric import frame_time_ols_p_ratio
from legacy_graph_utils import directional_side_indices_from_box
from lss.dynamics.position_evaluation import physical
from hpc.experiments.paper_jepa_2d_v1 import run_v3 as J
CODE = Path(__file__).resolve().parent
OUT = ROOT/'notebooks/results/paper_jepa_unified_v1'
P = json.loads((CODE/'protocol.json').read_text())
SOURCES = tuple(P['sources'])
sha, dump, save = J.sha, J.dump, J.save


def load_case(source, ident):
    path = J.source_dir(source)/f'network_{ident:05d}.pt'
    sim = torch.load(path, map_location='cpu', weights_only=False)[:500]
    if len(sim)!=500 or any(int(g.time)!=200*t for t,g in enumerate(sim)):
        raise ValueError(f'Wrong frames/cadence: {source}/{ident}')
    J.data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    J.data.normalize_dataset_coordinates(sim, mode='position_normalization', pos_dim=2)
    J.data.tag_simulation_source(sim, source)
    for g in sim:g.source_sim_id=ident
    return sim, {'path':str(path), 'sha256':sha(path), 'temperature_K':float(sim[0].temperature_K)}


def make_ae(norm, device):
    ae=make_canonical_autoencoder(pos_dim=2,node_feature_dim=2,edge_feature_dim=4,reconstruction_dim=2)
    S.S.widen_node_input(ae)
    ae.set_edge_normalization(norm['edge_mean'],norm['edge_std'],norm['ref_edge_mean'],norm['ref_edge_std'])
    return ae.to(device)


def fit_normalizers(train):
    totals={k:[] for k in ('node_feature','edge_attr','ref_edge_attr')}
    for i in range(len(train)):
        for start in range(0,500,32):
            b=S.pack(train,[(i,t) for t in range(start,min(start+32,500))],'cpu')
            for k in totals:totals[k].append(b[k])
    norm={}
    for key,prefix in [('node_feature','node_feature'),('edge_attr','edge'),('ref_edge_attr','ref_edge')]:
        x=torch.cat(totals[key]).double()
        norm[prefix+'_mean']=x.mean(0,keepdim=True).float()
        norm[prefix+'_std']=x.std(0,keepdim=True).clamp_min(1e-6).float()
    norm['target_mean']=norm['node_feature_mean'].clone()
    norm['target_std']=norm['node_feature_std'].clone()
    return norm


def reference(ae,norm,sim):
    ref=sim[0];dev=next(ae.parameters()).device
    return ae.encode_reference_graph(reference_positions_for_model(ref,pos_dim=2,device=dev),
        (compact_reference_edge_features(ref,pos_dim=2,device=dev)-norm['ref_edge_mean'])/norm['ref_edge_std'],ref.edge_index.to(dev))


def encode_decode(ae,norm,sims,rows,h0):
    dev=next(ae.parameters()).device;b=S.pack(sims,rows,dev)
    node=(b['node_feature']-norm['node_feature_mean'])/norm['node_feature_std']
    edge=(b['edge_attr']-norm['edge_mean'])/norm['edge_std']
    h=torch.cat([h0[i] for i,_ in rows])
    z,_=S.B.encode(ae,torch.cat([node,torch.zeros_like(node[:,:1])],-1),h,edge,b['edge_index'],b['batch'],len(rows))
    decoded=ae.decode(z,h,b['batch'])
    target=(b['node_feature']-norm['target_mean'])/norm['target_std']
    loss=S.B.per_graph_hidden_mse(decoded,target,torch.ones(len(node),dtype=torch.bool,device=dev),b['batch'],len(rows))
    return z,decoded,b,loss


def physical_path(sim):
    ref=sim[0];half=ref.reference_box_half_extent.double();center=ref.reference_box_center.double()
    path=torch.stack([g.x[:,:2].double() for g in sim])*half+center
    path[0]=ref.reference_context_positions[:,:2].double()
    return path.numpy()


def response(sim,path):
    ref=physical(sim[0],sim[0]);ref.x[:,:2]=sim[0].reference_context_positions[:,:2].double()
    sides=directional_side_indices_from_box(ref,quantile=.1)
    p200=frame_time_ols_p_ratio(path[:201],sides)['p_ratio']
    width=path[:,sides['right'],0].mean(1)-path[:,sides['left'],0].mean(1)
    height=path[:,sides['top'],1].mean(1)-path[:,sides['bottom'],1].mean(1)
    dx,dy=width[-1]-width[0],height[-1]-height[0]
    endpoint=min((-dy/dx,-dx/dy),key=abs) if abs(dx)>1e-12 and abs(dy)>1e-12 else np.nan
    return {'p200_ols':float(p200),'p499_endpoint':float(endpoint)}


def provenance():
    return {'host':platform.node(),'python':sys.executable,'torch':torch.__version__,
            'protocol_sha256':sha(CODE/'protocol.json'),
            'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [*CODE.glob('*.py'),ROOT/'src/lss/dynamics/jepa_representation.py',ROOT/'src/lss/dynamics/spatial_jepa_lowt.py']}}
