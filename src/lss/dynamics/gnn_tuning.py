"""Differentiable short-horizon training for the direct normalized GNN."""
from __future__ import annotations
import torch
from .latent_influence_gnn import NormalizedAccelerationGNN
from .paper_matched_gnn import edge_features,node_features,step as acceleration_step,one_step_acceleration_loss


def velocity_statistics(records):
    """Train-only population moments of next normalized-coordinate velocity."""
    total=torch.zeros(2,dtype=torch.float64);squared=torch.zeros(2,dtype=torch.float64);count=0
    for record in records:
        position=record['positions']
        velocity=(position[3:500]-position[2:499]).reshape(-1,2).double()
        total+=velocity.sum(0);squared+=velocity.square().sum(0);count+=len(velocity)
    mean=total/count
    std=(squared/count-mean.square()).clamp_min(1e-12).sqrt()
    return {'velocity_mean':mean.float(),'velocity_std':std.float(),'velocity_count':count}


def velocity_step(model,records,examples,windows,stats):
    nodes,edges,indices,sizes=[],[],[],[];offset=0
    for (i,_),(penultimate,previous,current) in zip(examples,windows,strict=True):
        record=records[i]
        node=(node_features(record,penultimate,previous,current)-stats['node_mean'])/stats['node_std']
        edge=(edge_features(record,current)-stats['edge_mean'])/stats['edge_std']
        nodes.append(node);edges.append(edge);indices.append(record['edge_index']+offset)
        sizes.append(len(node));offset+=len(node)
    normalized=model(torch.cat(nodes),torch.cat(edges),torch.cat(indices,1))
    velocity=normalized*stats['velocity_std']+stats['velocity_mean']
    return [current+part for (_,_,current),part in zip(windows,velocity.split(sizes),strict=True)]


def advance(model,records,examples,windows,stats,mode):
    if mode=='acceleration':return acceleration_step(model,records,examples,windows,stats)
    if mode=='velocity':return velocity_step(model,records,examples,windows,stats)
    raise ValueError(mode)


def autonomous_position_loss(model,records,examples,stats,mode,horizon=8):
    """Mean squared predicted-position error, equal per graph and horizon.

    Only the first three true positions seed each window. Subsequent edge and
    node features use predicted positions and retain the computation graph.
    """
    if horizon<1:raise ValueError(horizon)
    windows=[]
    for i,t in examples:
        position=records[i]['positions']
        if t<2 or t+horizon>=len(position):raise ValueError('Incomplete training window')
        windows.append((position[t-2],position[t-1],position[t]))
    scale=stats['acc_std'] if mode=='acceleration' else stats['velocity_std']
    loss=[]
    for offset in range(1,horizon+1):
        following=advance(model,records,examples,windows,stats,mode)
        for (i,t),predicted in zip(examples,following,strict=True):
            target=records[i]['positions'][t+offset]
            loss.append(((predicted-target)/scale).square().mean())
        windows=[(previous,current,predicted) for (_,previous,current),predicted in zip(windows,following,strict=True)]
    return torch.stack(loss).mean()


def training_loss(model,records,examples,stats,mode,horizon):
    if mode=='acceleration' and horizon==1:
        return one_step_acceleration_loss(model,records,examples,stats)
    return autonomous_position_loss(model,records,examples,stats,mode,horizon)


@torch.no_grad()
def rollout_many(model,records,stats,mode,horizon=200):
    seeds=[{**record,'positions':record['positions'][:3]} for record in records]
    paths=[[record['positions'][j] for j in range(3)] for record in seeds]
    examples=[(i,2) for i in range(len(seeds))]
    for step_index in range(2,horizon):
        windows=[(path[-3],path[-2],path[-1]) for path in paths]
        following=advance(model,seeds,examples,windows,stats,mode)
        for path,next_position in zip(paths,following,strict=True):path.append(next_position)
    return [torch.stack(path) for path in paths]


def load_tuned(checkpoint_path):
    """Load a tuned model from its persisted architecture and dynamics mode."""
    bundle=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    architecture=bundle['architecture']
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,
                                    hidden_dim=architecture['hidden_dim'],steps=architecture['steps'])
    model.load_state_dict(bundle['model_state_dict'],strict=True)
    model.eval().requires_grad_(False)
    return model,bundle['stats'],bundle['mode']
