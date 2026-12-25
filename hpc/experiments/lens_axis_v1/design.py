"""Align original-network embeddings, then freeze every gradient edit before verification."""
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import sys
import time
from threading import local
from unittest.mock import patch

import numpy as np
import torch
from hpc.experiments.lens_transfer_v1 import design as T
from hpc.experiments.lens_reference_grad_v1.design import C, parent, physical, read
from hpc.experiments.lens_local_cv_v1 import gradients as G
from .models import fresh, J
from .warm import CODE, OUT, P, ROOT

FREEZE = OUT/'freeze.json'
current = local()


def load(seed):
    if seed == P['reference']:
        return C.model_bundle()
    with fresh(seed):
        ae,norm,receipt = J.load_selected('forty',seed)
    return dict(ae=ae.double().eval().requires_grad_(False),
                normalizers={k:v.double() for k,v in norm.items()},
                params=dict(node_feature_mode='normalized_delta',edge_mode='compact_stored')),receipt


def alignment(x,y):
    # Rows are latent points. A column direction d in reference coordinates
    # gives a score (x Q) d, hence the native direction is Q d.
    a,b = (z-z.mean(axis=1,keepdims=True) for z in (x,y))
    a,b = a.reshape(-1,2),b.reshape(-1,2)
    u,s,vh = np.linalg.svd(a.T@b)
    q = u@vh
    np.testing.assert_allclose(q.T@q,np.eye(2),atol=1e-12)
    return dict(Q=q.tolist(),singular_values=s.tolist(),det=float(np.linalg.det(q)),
                relative_residual=float(np.linalg.norm(a@q-b)/np.linalg.norm(b)),
                directions={k:(q@d).tolist() for k,d in P['arms'].items()})


def latent(info,model,grad):
    x = torch.zeros((len(info['atoms']),2),dtype=torch.float64,requires_grad=grad)
    z = C.conditional_latent(info,x,0)
    baseline = J.unmasked_latent(model['ae'],model['normalizers'],info['sim'],0).reshape(-1)
    torch.testing.assert_close(z.detach(),baseline.double(),atol=1e-5,rtol=0)
    point = z.detach().numpy().copy()
    if not grad:
        return point
    jac = np.stack([torch.autograd.grad(z[k],x,retain_graph=(k==0))[0].numpy() for k in range(2)])
    return point,jac


def landmarks(model):
    rows = J.load_split('forty','calibration')
    points = []
    for src,tag in [('node_low','mini_node'),('stiffness_low','mini_stiff')]:
        sims = {int(s[0].source_sim_id):s for s in rows if s[0].source_dataset.startswith(tag)}
        if sorted(sims)!=list(C.CAL):
            raise ValueError(src)
        points.append([latent(G.info_for(src,i,sims),model,False) for i in C.CAL])
    return np.array(points)


def cosine(a,b):
    return float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def network(name,row,models,maps):
    src,i = row['source'],row['index']
    info = physical.read_network(src,i)
    path = parent.OUT/'gradients'/f'{name}.npz'
    if (C.sha(path)!=row['gradient'] or physical.verification_info(info)!=row['verification']
            or info['source_network_sha256']!=row['original']):
        raise ValueError(name)
    with np.load(path) as ref:
        ref_jac,ref_z = ref['Jx0'],ref['z0']
    graph = G.info_for(src,i,{i:info['sim']})
    free = np.array(row['free'])
    radius = .05*info['mean_rest']
    count = int(np.ceil(.05*len(free)))
    designs,diagnostics = [],[]
    for seed,(model,receipt) in models.items():
        # The original encoder obtains its parameters via a module-level provider.
        # Bind it in the caller's thread-local model context.
        current.bundle = (model,receipt)
        z,jac = latent(graph,model,True)
        if seed==P['reference']:
            np.testing.assert_allclose(z,ref_z,atol=1e-8,rtol=1e-7)
            np.testing.assert_allclose(jac,ref_jac,atol=1e-8,rtol=1e-7)
            continue
        diag = dict(name=name,source=src,index=i,seed=seed,z=z.tolist(),reference=ref_z.tolist())
        for arm,d in maps[seed]['directions'].items():
            g = np.einsum('d,dni->ni',d,jac)
            diag[arm+'_gradient_cosine'] = cosine(g[free],np.einsum('d,dni->ni',P['arms'][arm],ref_jac)[free])
            sites = free[np.argsort(-np.linalg.norm(g[free],axis=1),kind='stable')[:count]]
            step = T.scaled(g[sites],radius)
            move,log,ok = T.propose(info,sites,np.zeros_like(step),step,3)
            item = T.export(info,name,f's{seed}_{arm}',sites,move,[log],ok,radius)
            designs.append(dict(item,seed=seed,arm=arm))
        diagnostics.append(diag)
    return designs,diagnostics


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    base = read(parent.FREEZE)
    J.checked(parent.FREEZE,read(parent.OUT/'seal.json')['sha256'])
    inputs = {**base['code'],**read(OUT/'queue.json')['code']}
    models = {s:load(s) for s in [P['reference'],*P['seeds']]}
    weights = {s:r['selected_ae_sha256'] for s,(_,r) in models.items()}
    if len(set(weights.values()))!=4 or weights[123]!=base['checkpoint']:
        raise ValueError('Expected four distinct checkpoints')
    for seed,digest in weights.items():
        folder = (J.OUT if seed==123 else OUT)/f'forty_s{seed}'
        inputs[str((folder/'selected_ae.pt').relative_to(ROOT))] = digest
    for path,digest in inputs.items():
        J.checked(ROOT/path,digest)
    points = {}
    for seed,pair in models.items():
        with patch.object(C,'model_bundle',return_value=pair):
            points[seed] = landmarks(pair[0])
    maps = {s:alignment(points[s],points[123]) for s in P['seeds']}
    C.dump(OUT/'alignment.json',dict(landmarks={s:z.tolist() for s,z in points.items()},
                                    ids=list(C.CAL),sources=list(J.SOURCES),maps=maps,weights=weights))
    inputs[str((OUT/'alignment.json').relative_to(ROOT))] = C.sha(OUT/'alignment.json')
    print('Alignment frozen',maps,flush=True)
    J.load_split('forty','evaluation')
    designs,diagnostics = [],[]
    with patch.object(T,'OUT',OUT),patch.object(C,'model_bundle',lambda:current.bundle):
        with ThreadPoolExecutor(max_workers=5) as pool:
            jobs = [pool.submit(network,n,r,models,maps) for n,r in base['networks'].items()]
            for job in jobs:
                edits,diags = job.result()
                designs.extend(edits)
                diagnostics.extend(diags)
                print('Prepared',len(designs),flush=True)
    if len(designs)!=960 or len({d['label'] for d in designs})!=960:
        raise ValueError('Incomplete design matrix')
    checks = []
    for seed in P['seeds']:
        for j,src in enumerate(J.SOURCES):
            rows = [d for d in diagnostics if d['source']==src and d['seed']==seed]
            x = np.array([d['z'] for d in rows])-points[seed][j].mean(0)
            y = np.array([d['reference'] for d in rows])-points[123][j].mean(0)
            aligned = x@np.array(maps[seed]['Q'])
            checks.append(dict(seed=seed,source=src,count=len(rows),cosine=cosine(aligned,y),
                relative_residual=float(np.linalg.norm(aligned-y)/np.linalg.norm(y)),
                y_gradient_cosine_median=float(np.median([d['yminus_gradient_cosine'] for d in rows]))))
    C.dump(OUT/'diagnostics.json',dict(summary=checks,rows=diagnostics))
    for path,digest in inputs.items():
        J.checked(ROOT/path,digest)
    C.dump(FREEZE,dict(code=inputs,networks=base['networks'],designs=designs,weights=weights,
                       maps=maps,host=platform.node(),python=sys.executable,pid=os.getpid(),end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))
