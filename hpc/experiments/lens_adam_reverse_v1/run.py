"""Matched negative-axis Adam from the original unedited networks."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import platform
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from hpc.experiments.lens_position_v1 import run as forward
from hpc.experiments.lens_position_v1.run import C, pilot, dump, read, report

JOB = 'lens_adam_reverse_v1'
OUT = forward.OUT.parent / JOB
SOURCE = forward.OUT / 'manifest.json'
SEED = 123
STEPS = 10
RATE = .05
PERCENT = 100
WORKERS = 3


def design(folder, name, direction):
    """Differentiate the reversed projection afresh at each edited structure."""
    info = forward.NETS[name]
    axis = torch.tensor(direction, dtype=torch.float64)
    x = np.zeros_like(info['atoms'])
    pair = pilot.model(SEED, 'edge')
    with patch.object(C, 'model_bundle', return_value=pair):
        for step in range(STEPS):
            delta = torch.from_numpy(x).requires_grad_()
            score = C.conditional_latent(info, delta, 0).dot(axis)
            gradient, = torch.autograd.grad(score, delta)
            g = gradient.numpy()
            if not np.isfinite(g).all() or not torch.isfinite(score):
                raise ValueError(f'Invalid gradient {name} {step}')
            if step == 0:
                state = forward.PathState(name, 'adam', PERCENT, RATE, g)
            move = state.update.step(g)
            state.accept(float(score.detach()), forward.project(name, x, move))
            if state.failed:
                break
            x = state.x
    state.tag['method'] = 'adam_reverse'
    return state.endpoint(folder, STEPS)


def verify(folder, designs, digest, pool, base):
    C.J.checked(folder/'freeze.json', digest)
    C.J.checked(C.LMP, read(folder/'freeze.json')['lammps_sha256'])
    jobs = {}
    for d in designs:
        if d['status'] == 'frozen':
            jobs[d['label']] = pool.submit(pilot._verify, d, folder, digest)
    rows = []
    for d in designs:
        row = {key:d[key] for key in ('label','seed','method','source','index','steps','percent','rate')}
        valid = False
        status, error = 'geometry_failed', d.get('failure','')
        if d['status'] == 'frozen':
            r = jobs[d['label']].result()
            if (r['freeze'],r['network_sha256'],r['script_sha256']) != (digest,d['graph'],d['script']):
                raise ValueError('Verification mismatch')
            valid = r['valid'] is True
            if valid and (not r['geometry_valid'] or r['geometry_frames_checked'] != 51
                          or r['frames_valid'] != 51 or r['frames_total'] != 51):
                raise ValueError('Incomplete geometry verification')
            status = 'completed' if valid else 'physical_failed'
            error = '' if valid else r.get('error', r.get('geometry_first_bad',r['status']))
        row.update(valid=valid, status=status, error=error, freeze_sha256=digest)
        for key in ('boundary','box'):
            p = float(base[d['name'],'f100'][key+'_original'])
            edited = float(r['p_'+key+'_fit_10_50']) if valid else None
            if valid and (r[key+'_fit_valid_frames'] != 41 or r[key+'_fit_total_frames'] != 41
                          or not np.isfinite(edited)):
                raise ValueError('Invalid boundary or box estimate')
            row.update({key+'_original':p, key+'_edited':edited, key+'_delta':edited-p if valid else None})
        rows.append(row)
    dump(folder/'changes.json', rows)
    return rows


def main():
    started = time.time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=False)
    C.J.checked(SOURCE, '6bdcc93824c24b2ac8a4e2d75494f38809ea8a3cb77e0cf9044ec03dfb2c4819')
    source = read(SOURCE)
    for rel, sha in source['code'].items():
        C.J.checked(C.ROOT/rel, sha)
    pair = pilot.model(SEED, 'edge')
    if pair[1] != source['model'] or pair[1]['masked_training']:
        raise ValueError('Wrong frozen model')
    axis = [-v for v in source['axis']]
    C.J.checked(pilot.MOTION, 'c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    (OUT/'run.py').write_bytes(Path(__file__).read_bytes())
    dump(OUT/'manifest.json',dict(job=JOB,parent_sha256=C.sha(SOURCE),parent=source,
         code_sha256=C.sha(OUT/'run.py'),pid=os.getpid(),host=platform.node(),python=sys.executable,
         torch=torch.__version__,device='cpu',workers=WORKERS,started=started,axis=axis,
         protocol='Original starts, reverse the frozen response-calibrated d0 before every Adam gradient. '
         'Inherit model, split, constraints, and verification from parent. All 40 development originals '
         'per family, IDs 80–119. Consecutive batches of 5 per family sealed before verification. '
         'No feedback, no restarts, no response-based selection. Only the declared endpoint per original.',
         steps=STEPS,rate=RATE,percent=PERCENT,seed=SEED,planned=80))
    print(time.ctime(),'Loading original networks, reverse axis',axis,flush=True)
    originals = read(pilot.MOTION)
    base = pilot.dense.parent_rows()
    for i in range(80,120):
        for src in forward.P['sources']:
            info,_ = pilot.original(src,i,originals)
            forward.NETS[f'{src}_{i:05d}'] = info
    C.J.load_split.cache_clear()
    print(time.ctime(),'Loaded',len(forward.NETS),flush=True)
    rows = []
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        for first in range(80,120,5):
            folder = OUT/f'b{first}'
            names = [f'{src}_{i:05d}' for i in range(first,first+5) for src in forward.P['sources']]
            jobs = [pool.submit(design, folder, name, axis) for name in names]
            designs = [job.result() for job in jobs]
            if [d['name'] for d in designs] != names:
                raise ValueError('Incomplete batch')
            dump(folder/'freeze.json',dict(manifest=C.sha(OUT/'manifest.json'),designs=designs,
                 lammps_sha256=C.sha(C.LMP),sealed_at=time.time()))
            digest = C.sha(folder/'freeze.json')
            dump(folder/'seal.json',dict(sha256=digest, time=time.time()))
            print(time.ctime(),'sealed',folder.name,digest,flush=True)
            rows.extend(verify(folder,designs,digest,pool,base))
            summary = report.summarize(rows)
            pilot.write_csv(OUT/'summary.pending',summary)
            (OUT/'summary.pending').replace(OUT/'summary.csv')
            print(time.ctime(),'verified',len(rows),'/80',summary,flush=True)
    if len(rows)!=80:
        raise ValueError('Incomplete paired reverse grid')
    pilot.write_csv(OUT/'changes.csv',rows)
    dump(OUT/'completion.json',dict(start=started,end=time.time(),planned=80,
         valid=sum(r['valid'] for r in rows),changes=C.sha(OUT/'changes.csv'),summary=C.sha(OUT/'summary.csv')))


if __name__ == '__main__':
    main()
