"""One matched autonomous vs observed spring edit per original and arm."""
from pathlib import Path
from unittest.mock import patch
import os
import platform
import sys
import time
import traceback
import numpy as np
import torch
from hpc.experiments.lens_motion_k_v1 import design as motion
from hpc.experiments.lens_spring_v1 import pipeline as spring
from hpc.experiments.paper_jepa_lowt_rollout_v1 import propagate as R
from . import readout as A
from .readout import OUT, P, CODE, FOLDER, base

C, F = spring.C, spring.F
FREEZE = OUT/'freeze.json'
INDEX = C.ROOT/'notebooks/latent_space/experiment_results_index.md'


def status(stage, **kw):
    item = dict(stage=stage,pid=os.getpid(),time=time.time(),**kw)
    C.dump(OUT/'status.json',item)
    print(item,flush=True)


def predicted_motion(ae,norm,model,stats,ref,k):
    # No query graph is accessible here. Both z0 and c0 depend on edited K.
    ref_edge = torch.cat((ref.reference_context_edge_attr[:,:3].double(),k[:,None]),1)
    edge = (ref_edge-norm['ref_edge_mean'])/norm['ref_edge_std']
    index = ref.edge_index.long()
    h0 = ae.encode_reference_graph(ref.reference_context_positions[:,:2].double(),edge,index)
    node = (-norm['node_feature_mean']/norm['node_feature_std']).reshape(1,-1).expand(len(h0),-1)
    delta = (-norm['edge_mean']/norm['edge_std']).reshape(1,-1).expand(len(k),-1)
    features = torch.cat((node,node.new_zeros((len(node),1))),-1)
    states = C.J.SPATIAL.S.encode_nodes(ae,features,h0,delta,index)
    z0 = ae.pool(states).reshape(1,2)
    context = (h0.mean(0,keepdim=True)-stats['context_mean'])/stats['context_std']
    z = z0
    for _ in range(50):
        step = model((z-stats['z_mean'])/stats['z_std'],context)
        z = z + step*stats['dz_std'] + stats['dz_mean']
    return z0.flatten(), z.flatten()


def prepare():
    torch.set_num_threads(1)
    if OUT.exists():
        raise FileExistsError(OUT)
    status('locking')
    ae,norm,receipt = R.C.load_selected('twenty',123)
    model,stats,selection = R._load_frozen_propagator('cpu',receipt)
    ae.double().requires_grad_(False)
    model.double().requires_grad_(False)
    norm = {key:v.double() for key,v in norm.items()}
    stats = {key:v.double() for key,v in stats.items()}
    C.J.checked(spring.FREEZE,motion.P['parent_freeze_sha256'])
    parent = spring.read(spring.FREEZE)
    code = dict(parent['code'])
    for path in [CODE/'pipeline.py',CODE/'protocol.json',CODE/'readout.py',A.CAL,A.RAW,
                 FOLDER/'selected_ae.pt',FOLDER/'propagator/selected_propagator.pt',
                 FOLDER/'propagator/prop_selected_frozen.json',FOLDER/'ae_selected_frozen.json',
                 FOLDER/'warm/ae.pt',Path(motion.__file__),Path(R.__file__),Path(R.C.__file__),
                 R.C.CODE/'protocol.json',Path(sys.modules[type(model).__module__].__file__),
                 Path(C.J.SPATIAL.__file__),spring.FREEZE]:
        code[str(path.relative_to(C.ROOT))] = C.sha(path)
    for path,digest in code.items():
        C.J.checked(C.ROOT/path,digest)
    axes = A.axes()
    meta = dict(job=P['job'],protocol=P,code=code,lammps=C.sha(C.LMP),axes=axes,
                host=platform.node(),python=sys.executable,torch=torch.__version__,numpy=np.__version__,
                seed=123,ae=receipt,propagator=selection,workers=P['workers'],pid=os.getpid(),start=time.time())
    C.dump(OUT/'recipe.json',meta)
    status('loading originals')
    C.J.load_split('forty','evaluation')
    networks = parent['networks']
    designs, states = [], []
    def bundle():
        return dict(ae=ae,normalizers=norm),receipt
    with patch.object(C,'model_bundle',bundle):
        for name,net in sorted(networks.items(),key=lambda item:(item[1]['source']!='stiffness_low',item[1]['index'])):
            src,i = net['source'],net['index']
            info = motion.physical.read_network(src,i)
            if motion.physical.verification_info(info)!=net['verification']:
                raise ValueError(name)
            np.testing.assert_array_equal(info['k'],net['k'])
            k = torch.tensor(info['k'],dtype=torch.float64,requires_grad=True)
            ref = info['sim'][0]
            direction = torch.tensor(axes[src],dtype=torch.float64)
            z0, z50 = predicted_motion(ae,norm,model,stats,ref,k)
            def submit(arm,start,end):
                score = direction.dot(end-start)
                g, = torch.autograd.grad(score,k)
                proposal = motion.spring_steps.projected_step(k.detach(),-g,P['step']*float(k.detach().mean()))
                data = motion.export(OUT,info,name,arm,proposal.numpy(),1)
                designs.append(dict(data,score=float(score.detach()),gradient_max=float(g.abs().max())))
            submit('rollout',z0,z50)
            z,_ = motion.encoder(info)
            a0,a50 = z(k,0),z(k,50)
            torch.testing.assert_close(a0,z0,rtol=1e-8,atol=1e-8)
            submit('observed',a0,a50)
            states.append(dict(source=src,index=i,initial=z0.detach().tolist(),
                               rollout=z50.detach().tolist(),observed=a50.detach().tolist()))
            if len(designs)==2 or len(designs)%40==0:
                status('designing',prepared=len(designs),total=160)
    expected = {f'{s}_{i:05d}_{a}' for s in motion.SOURCES for i in range(80,120) for a in ['rollout','observed']}
    if len(designs)!=160 or {r['label'] for r in designs}!=expected:
        raise ValueError('Incomplete matrix')
    C.dump(FREEZE,dict(meta,networks=networks,designs=designs,states=states,end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))
    # Compare only after sealing. Archive uses float32 and rounded cached K.
    archive = A.paths(80,119)
    errors = {}
    for key,t,m in [('initial',0,'ae'),('rollout',50,'rollout'),('observed',50,'ae')]:
        errors[key] = float(max(np.max(np.abs(r[key]-archive[r['source'],r['index'],t,m])) for r in states))
    C.dump(OUT/'parity.json',dict(max_abs=errors,n=len(states),archive_correlations=A.summary()))
    if max(errors.values())>0.001:
        raise ValueError(errors)


def collect():
    batch,verification = spring.read(FREEZE),spring.read(OUT/'verification.json')
    digest = C.sha(FREEZE)
    lookup = {r['label']:r for r in verification['rows']}
    if verification['freeze']!=digest or len(lookup)!=160 or verification['total']!=160:
        raise ValueError('Verification mismatch')
    originals = base.parent_rows()
    rows,summary = [],[]
    for d in batch['designs']:
        r = lookup[d['label']]
        if r['freeze']!=digest or r['network_sha256']!=d['graph'] or r['script_sha256']!=d['script']:
            raise ValueError(d['label'])
        original = originals[d['name'],'f100']
        row = dict(name=d['name'],source=batch['networks'][d['name']]['source'],arm=d['arm'],
                   valid=r['valid'],status=r['status'],zero_count=d['zero_count'])
        for estimator in ['boundary','box']:
            if r['valid']:
                row[estimator] = r[f'p_{estimator}_fit_10_50']-original[f'{estimator}_original']
        rows.append(row)
    lines = ['### Predicted vs observed motion for K edits, lens_roll_k_v1','',
             'Frozen AE20 and MLP seed 123, one 0.5% step. Boundary OLS10–50, box check in linked file.']
    for src in motion.SOURCES:
        for arm in ('rollout','observed'):
            group = [r for r in rows if r['arm']==arm and r['source']==src]
            for metric in ('boundary','box'):
                x = [r[metric] for r in group if r['valid']]
                wins = sum(v<0 for v in x)
                median = float(np.median(x)) if x else None
                summary.append(dict(source=src,arm=arm,metric=metric,valid=len(x),total=len(group),lower=wins,median=median))
                if metric=='boundary':
                    lines.append(f'- {src} {arm} valid {len(x)}/40, lower {wins}/40, median Δp {median}.')
    C.dump(OUT/'summary.json',dict(summary=summary,changes=rows,freeze=digest,verification=C.sha(OUT/'verification.json')))
    lines.append('[Per-network changes](../results/lens_roll_k_v1/summary.json) · [Verification](../results/lens_roll_k_v1/verification.json).')
    with INDEX.open('a') as f:
        f.write('\n\n'+'\n'.join(lines)+'\n')


if __name__=='__main__':
    try:
        prepare()
        with patch.multiple(F,OUT=OUT,FREEZE=FREEZE,WORKERS=P['workers'],status=status):
            F.verify()
        collect()
        status('completed')
    except Exception:
        status('failed',error=traceback.format_exc())
        raise
