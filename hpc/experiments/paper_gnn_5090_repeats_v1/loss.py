"""Training-only three-frame history noise for autonomous position loss."""
from __future__ import annotations
import torch
from lss.dynamics.gnn_tuning import advance,autonomous_position_loss


def stability_loss(model,records,examples,stats,horizon,noise_factor,noise_draws=None):
    if noise_factor==0:
        return autonomous_position_loss(model,records,examples,stats,'acceleration',horizon)
    if noise_factor not in (.1,.3) or horizon!=8:
        raise ValueError((horizon,noise_factor))
    scale=stats['velocity_std']*noise_factor
    windows=[]
    for window_index,(i,t) in enumerate(examples):
        position=records[i]['positions']
        if t<2 or t+horizon>=len(position):raise ValueError('Incomplete training window')
        first=position[t-2]
        if noise_draws is None:
            eta1=torch.randn_like(first)*scale
            eta2=torch.randn_like(first)*scale
        else:
            eta1=noise_draws[window_index][0]*scale
            eta2=noise_draws[window_index][1]*scale
        windows.append((first,position[t-1]+eta1,position[t]+eta1+eta2))
    losses=[]
    for offset in range(1,horizon+1):
        following=advance(model,records,examples,windows,stats,'acceleration')
        for (i,t),predicted in zip(examples,following,strict=True):
            target=records[i]['positions'][t+offset]
            losses.append(((predicted-target)/stats['acc_std']).square().mean())
        windows=[(previous,current,predicted) for (_,previous,current),predicted in zip(windows,following,strict=True)]
    return torch.stack(losses).mean()
