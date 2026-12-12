"""Bounded same-initialization CPU/RTX 5090 numerical and resource audit."""
from __future__ import annotations
import copy,json,platform,statistics,subprocess,time
import numpy as np
import pandas as pd
import torch
from hpc.experiments.paper_gnn_5090_repeats_v1 import run
from hpc.experiments.paper_gnn_5090_repeats_v1.loss import stability_loss
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN


def timed_loss(model,records,stats,horizon,repeats,device):
    examples=[(i,2) for i in range(8)]
    elapsed=[];losses=[]
    for _ in range(repeats+1):
        model.zero_grad(set_to_none=True)
        if device.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        loss=stability_loss(model,records,examples,stats,horizon,0.0)
        loss.backward()
        if device.type=='cuda':torch.cuda.synchronize()
        wall=time.perf_counter()-start
        losses.append(float(loss.detach().cpu()))
        if len(losses)>1:elapsed.append(wall)
    return {'wall_seconds':elapsed,'losses':losses}


def main():
    torch.set_num_threads(6)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable on RTX 5090 server')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    cpu=torch.device('cpu')
    train,val,stats,_=run.verify_inputs()
    reference=pd.read_csv(run.FROZEN/'h16_clean_w64_d4_lr3e4_s123/validation/epoch_000/per_network.csv')
    truth_paths=[(record,run.old.M.physical_truth(record),run.old.M.physical_truth(record)) for record in val]
    truth_rows,_=run.old.S.score_physical_paths(truth_paths,(100,150,200))
    columns=['source','trajectory_id','horizon']
    truth_rows=truth_rows.sort_values(columns).reset_index(drop=True)
    reference=reference.sort_values(columns).reset_index(drop=True)
    if not truth_rows[columns].equals(reference[columns]):raise ValueError('Validation identity mismatch')
    truth_error=float(np.nanmax(np.abs(truth_rows.true_p_ratio.to_numpy()-reference.true_p_ratio.to_numpy())))
    if truth_error>1e-10:raise ValueError(f'Frozen validation truth p-ratio changed: {truth_error}')
    stats={**stats,**run.velocity_statistics(train)}
    examples=[(i,2) for i in range(8)]
    gpu_train=run.on_device(train[:8],device)
    gpu_stats=run.on_device(stats,device)
    torch.manual_seed(99017)
    results=[];failures=[]
    for horizon,noise_factor in ((8,0.0),(16,0.0),(8,0.1)):
        base=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=64,steps=4)
        cpu_model=copy.deepcopy(base)
        gpu_model=copy.deepcopy(base).to(device)
        cpu_model.zero_grad(set_to_none=True)
        gpu_model.zero_grad(set_to_none=True)
        noise_draws=None
        if noise_factor:
            noise_draws=[(torch.randn_like(train[i]['positions'][0]),
                          torch.randn_like(train[i]['positions'][0])) for i in range(8)]
        cpu_loss=stability_loss(cpu_model,train,examples,stats,horizon,noise_factor,noise_draws)
        gpu_loss=stability_loss(gpu_model,gpu_train,examples,gpu_stats,horizon,noise_factor,
                               run.on_device(noise_draws,device))
        cpu_loss.backward();gpu_loss.backward();torch.cuda.synchronize()
        cpu_grads=torch.cat([p.grad.detach().flatten() for p in cpu_model.parameters()])
        gpu_grads=torch.cat([p.grad.detach().cpu().flatten() for p in gpu_model.parameters()])
        grad_relative=float(torch.linalg.vector_norm(gpu_grads-cpu_grads)/torch.linalg.vector_norm(cpu_grads).clamp_min(1e-12))
        loss_relative=abs(float(cpu_loss)-float(gpu_loss.detach().cpu()))/max(abs(float(cpu_loss)),1e-12)
        with torch.no_grad():
            cp=run.rollout_many(cpu_model,train[:8],stats,'acceleration',horizon=horizon)
            gp=run.rollout_many(gpu_model,gpu_train,gpu_stats,'acceleration',horizon=horizon)
        if horizon==16 and noise_factor==0:
            if run.state_hash(cpu_model)!=run.state_hash(gpu_model):
                failures.append('same-initialization CPU/GPU model hash mismatch')
            sample_physical=run.old.M.physical_xy(train[0],gp[0])
            if sample_physical.shape!=(horizon+1,len(train[0]['positions'][0]),2):
                failures.append('GPU rollout physical-coordinate conversion shape mismatch')
        position_absolute=max(float((a-b.cpu()).abs().max()) for a,b in zip(cp,gp,strict=True))
        timing_cpu=timed_loss(cpu_model,train,stats,horizon,3,cpu) if noise_factor==0 else None
        timing_gpu=timed_loss(gpu_model,gpu_train,gpu_stats,horizon,3,device) if noise_factor==0 else None
        result={'horizon':horizon,'noise_factor':noise_factor,'loss_relative':loss_relative,'position_absolute':position_absolute,
                'gradient_relative_l2':grad_relative,'cpu_timing':timing_cpu,'gpu_timing':timing_gpu}
        results.append(result)
        if loss_relative>2e-4 or position_absolute>2e-4 or grad_relative>2e-3:
            failures.append(f'numerical parity horizon={horizon} noise={noise_factor}')
        if timing_cpu is not None and statistics.median(timing_gpu['wall_seconds'])>=statistics.median(timing_cpu['wall_seconds']):
            failures.append(f'no GPU speedup horizon={horizon}')
    peak=torch.cuda.max_memory_reserved(device)
    if peak>=30*1024**3:failures.append('GPU reserved memory exceeded 30 GiB')
    smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
                       capture_output=True,text=True,check=False)
    status=('passed' if not failures else
            'numerical_pass_no_speedup' if all(item.startswith('no GPU speedup') for item in failures) else 'failed')
    artifact={'status':status,'failures':failures,'device_name':torch.cuda.get_device_name(0),
        'device_capability':torch.cuda.get_device_capability(0),'torch_version':torch.__version__,
        'torch_cuda_runtime':torch.version.cuda,'nvidia_smi':smi.stdout.strip() if smi.returncode==0 else smi.stderr.strip(),
        'host':platform.node(),'tf32':False,'amp':False,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(device),
        'peak_cuda_reserved_bytes':peak,
        'protocol_sha256':run.sha(run.CODE/'protocol.json'),
        'frozen_graph_utils_path':run.graph_utils.__file__,
        'validation_truth_max_abs_error':truth_error,'validation_truth_count':len(truth_rows),
        'results':results}
    run.dump(run.OUT/'audit.json',artifact)
    print(json.dumps(artifact,default=str),flush=True)
    if failures:raise RuntimeError('; '.join(failures))


if __name__=='__main__':main()
