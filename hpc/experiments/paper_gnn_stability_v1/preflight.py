"""Actual-graph H16 microbatch-eight memory and gradient check."""
from __future__ import annotations
import json,resource,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from hpc.experiments.paper_gnn_stability_v1 import run
from hpc.experiments.paper_gnn_stability_v1.loss import stability_loss
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
from lss.dynamics.gnn_tuning import velocity_statistics
OUT=ROOT/'notebooks/results/paper_gnn_stability_v1'

def main():
    torch.set_num_threads(8)
    train,_,stats,_=run.verify_inputs();stats={**stats,**velocity_statistics(train)}
    examples=[(i,2) for i in range(8)]
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=64,steps=4)
    start=time.monotonic();loss=stability_loss(model,train,examples,stats,16,0.0)
    if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite H16 loss')
    loss.backward()
    gradient=float(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None))
    if not gradient>0:raise ValueError('Zero H16 gradient')
    h16_wall=time.monotonic()-start
    original=[train[i]['positions'].clone() for i in range(2)]
    model.zero_grad(set_to_none=True)
    noisy=stability_loss(model,train,examples[:2],stats,8,.3)
    if not bool(torch.isfinite(noisy)):raise ValueError('Nonfinite noisy H8 loss')
    noisy.backward()
    noisy_gradient=float(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None))
    if not noisy_gradient>0:raise ValueError('Zero noisy H8 gradient')
    if any(not torch.equal(train[i]['positions'],original[i]) for i in range(2)):
        raise ValueError('Noise mutated clean training positions')
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak>=16*1024*1024:raise MemoryError(f'H16 micro8 peak exceeded 16GB: {peak}KiB')
    run.dump(OUT/'preflight.json',{'status':'passed','protocol_sha256':run.sha(run.CODE/'protocol.json'),
        'actual_training_graph_ids':[train[i]['trajectory_id'] for i in range(8)],
        'horizon':16,'microbatch_graph_windows':8,'loss':float(loss.detach()),
        'gradient_l1':gradient,'noisy_h8_loss':float(noisy.detach()),
        'noisy_h8_gradient_l1':noisy_gradient,'clean_training_positions_unchanged':True,
        'microbatch_wall_seconds':h16_wall,'peak_rss_kib':peak})
    print(json.dumps({'loss':float(loss.detach()),'gradient_l1':gradient,'peak_rss_kib':peak}),flush=True)

if __name__=='__main__':main()
