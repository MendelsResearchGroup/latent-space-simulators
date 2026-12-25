"""Detached fixed-grid position edits. Only sealed endpoints enter verification."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from multiprocessing import get_context
import os
import platform
import sys
import time
import numpy as np
import torch
from hpc.experiments.lens_edge_v1 import pilot as pilot
from hpc.experiments.lens_length_hold_v1 import steps as holds
from lss.engineering import position_updates, length_holds, planarity, geometry
from . import gradients, report

C, wide, read, dump = pilot.C, pilot.wide, pilot.read, pilot.dump
CODE = Path(__file__).resolve().parent
P = read(CODE/'protocol.json')
OUT = C.ROOT/'notebooks/results'/P['job']
NETS = {}
PILOT = pilot.OUT/'s123/first/freeze.json'


def snapshot():
    hashes = pilot.code_hashes()
    files = [*CODE.glob('*.py'), CODE/'protocol.json', pilot.dense.PARENT/'changes.csv',
             C.ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py']
    for module in (position_updates, length_holds, planarity, geometry, holds, holds.T,
                   holds.T.parent.GEOMETRY, holds.dense, C.J, C.J.SPATIAL.B, C.J.SPATIAL):
        files.append(Path(module.__file__))
    for path in files:
        hashes[str(path.relative_to(C.ROOT))] = C.sha(path)
    for rel, sha in hashes.items():
        copy = OUT/'source'/rel
        copy.parent.mkdir(exist_ok=True, parents=True)
        if not copy.exists():
            copy.write_bytes((C.ROOT/rel).read_bytes())
        C.J.checked(copy, sha)
    return hashes


def warm():
    torch.set_num_threads(1)
    return os.getpid()


def project(name, x, move):
    return wide.geometry.advance(NETS[name], x, move, 'standard')


class PathState:
    def __init__(self, name, method, percent, rate, g):
        self.info = NETS[name]
        self.x = np.zeros_like(self.info['atoms'])
        self.cap = rate*self.info['mean_rest']
        self.update = position_updates.PositionUpdate(g, np.flatnonzero(~self.info['fixed']),
                                                       percent, method, self.cap)
        self.tag = dict(name=name, source=self.info['source'], index=self.info['index'],
                        rate=rate, percent=percent, method=method, seed=P['seed'])
        self.failed = False
        self.log = []

    def accept(self, score, result):
        new, log = result
        distance = np.linalg.norm(new-self.x, axis=1)
        if (not np.isfinite(new).all() or distance.max() > self.cap+1.e-10 or
                np.any(new[self.info['fixed']]) or
                np.count_nonzero(new.any(axis=1)) > len(self.update.sites)):
            raise ValueError('Projection violated position budget')
        self.x = new
        self.failed = not log['success']
        self.log.append(dict(log, score_before=float(score), moved=int(np.count_nonzero(distance)),
                             max_distance=float(distance.max()), mean_selected=float(distance[self.update.sites].mean())))

    def endpoint(self, directory, step):
        label = f"{self.tag['method']}_{self.tag['name']}"
        row = dict(self.tag, label=label, steps=step, selected=self.update.sites.tolist(),
                   attempts=list(self.log), cap=float(self.cap), delta=self.x.tolist(),
                   verification=wide.physical.verification_info(self.info))
        if self.failed:
            return dict(row, status='geometry_failed', failure=f"blocked at step {len(self.log)}")
        if len(self.log) != step:
            raise ValueError('Incorrect number of steps')
        return dict(row, status='frozen', **wide.export(directory/'physics'/label, self.info,
                                                        self.x, self.info['k']))


def seal(folder, paths, step, manifest):
    rows = [path.endpoint(folder, step) for path in paths]
    if len({r['label'] for r in rows}) != 30:
        raise ValueError('Incomplete paired block')
    receipt = dict(manifest=manifest, step=step, designs=rows, lammps_sha256=C.sha(C.LMP),
                   sealed_at=time.time())
    dump(folder/'freeze.json', receipt)
    digest = C.sha(folder/'freeze.json')
    dump(folder/'seal.json', dict(sha256=digest, time=time.time()))
    print(time.ctime(), 'sealed', folder.name, sum(r['status']=='frozen' for r in rows), '/30', flush=True)
    return digest


def verify(folder, digest, physical, original, cumulative):
    C.J.checked(folder/'freeze.json', digest)
    receipt = read(folder/'freeze.json')
    C.J.checked(C.LMP, receipt['lammps_sha256'])
    if digest != read(folder/'seal.json')['sha256']:
        raise ValueError('Invalid endpoint seal')
    jobs = {}
    for row in receipt['designs']:
        if row['status'] == 'frozen':
            jobs[row['label']] = physical.submit(pilot._verify, row, folder, digest)
    results = {label: job.result() for label,job in jobs.items()}
    rows = []
    for d in receipt['designs']:
        result = results.get(d['label'])
        valid = result is not None and result['valid'] is True
        if result is not None:
            if (result['freeze'],result['network_sha256'],result['script_sha256']) != (digest,d['graph'],d['script']):
                raise ValueError('Verification hash mismatch')
            if valid and (not result['geometry_valid'] or result['frames_valid'] != 51
                          or result['frames_total'] != 51 or result['geometry_frames_checked'] != 51):
                raise ValueError('Missing verified frames')
        row = {k:d[k] for k in ('seed','source','index','percent','rate','method','steps','label')}
        row.update(block=folder.name, valid=valid, freeze_sha256=digest, graph_sha256=d.get('graph'),
                   script_sha256=d.get('script'), status='completed' if valid else
                   'physical_failed' if result is not None else 'geometry_failed',
                   error='' if valid else d['failure'] if result is None else
                   result.get('error', result.get('geometry_first_bad',result['status'])))
        for key in ('boundary','box'):
            base = float(original[d['name'],'f100'][key+'_original'])
            after = float(result['p_'+key+'_fit_10_50']) if valid else None
            if valid and (result[key+'_fit_valid_frames'] != 41 or
                          result[key+'_fit_total_frames'] != 41 or not np.isfinite(after)):
                raise ValueError('Invalid physical response')
            row.update({key+'_original':base, key+'_edited':after, key+'_delta':after-base if valid else None})
        rows.append(row)
    dump(folder/'changes.json', rows)
    cumulative.extend(rows)
    summary = report.summarize(cumulative)
    pilot.write_csv(OUT/'summary.pending',summary)
    (OUT/'summary.pending').replace(OUT/'summary.csv')
    dump(OUT/'verification_status.json', dict(time=time.time(), block=folder.name,
         endpoints=len(cumulative), valid=sum(r['valid'] for r in cumulative), planned=7200))
    print(time.ctime(), 'verified',folder.name, sum(r['valid'] for r in rows),'/30',len(cumulative),'/7200',flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.time()
    OUT.mkdir(exist_ok=False)
    C.J.checked(PILOT,P['pilot_freeze_sha256'])
    frozen = read(PILOT)
    pair = pilot.model(P['seed'],'edge')
    if frozen['models']['edge'] != pair[1] or pair[1]['masked_training']:
        raise ValueError('Pilot model mismatch')
    axis = frozen['axes']['edge']['d0']
    hashes = snapshot()
    original = pilot.dense.parent_rows()
    C.J.checked(pilot.MOTION,'c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    prior = read(pilot.MOTION)
    print(time.ctime(),'loading original networks',flush=True)
    for index in range(80,120):
        for source in P['sources']:
            info, _ = pilot.original(source,index,prior)
            NETS[f'{source}_{index:05d}'] = info
    C.J.load_split.cache_clear()
    print(time.ctime(), 'loaded',len(NETS),flush=True)
    # Fork CPU workers with the read-only inputs shared before touching CUDA.
    with ProcessPoolExecutor(P['geometry_workers'],mp_context=get_context('fork')) as geo, \
         ProcessPoolExecutor(P['verification_workers'],mp_context=get_context('fork')) as physics, \
         ThreadPoolExecutor(1) as collector:
        geo.submit(warm).result()
        physics.submit(warm).result()
        model = gradients.encoder(pair,axis)
        check_infos = [NETS[f'{s}_{i:05d}'] for s in P['sources'] for i in (80,81)]
        errors = gradients.check(gradients.Batch(check_infos,*model),pair,check_infos,axis)
        print(time.ctime(),'CUDA vs pilot max gradient errors',errors,flush=True)
        dump(OUT/'manifest.json',dict(protocol=P,model=pair[1],code=hashes,axis=axis,
             gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__,
             pid=os.getpid(),host=platform.node(),python=sys.executable,start=start,
             parity_errors=errors, lammps_sha256=C.sha(C.LMP)))
        manifest = C.sha(OUT/'manifest.json')
        cumulative, jobs = [], []
        for percent,rate in P['groups']:
            for first in range(80,120,5):
                tag = f"p{percent}_r{round(rate*1000):03d}_b{first}"
                names = [f'{s}_{i:05d}' for i in range(first,first+5) for s in P['sources']]
                specs = [(name,method) for name in names for method in P['methods']]
                infos = [NETS[name] for name,_ in specs]
                batch = gradients.Batch(infos,*model)
                scores,g = batch.evaluate([np.zeros_like(i['atoms']) for i in infos])
                paths = [PathState(name,method,percent,rate,grad)
                         for (name,method),grad in zip(specs,g)]
                for t in range(1,max(P['steps'])+1):
                    if t > 1 and any(not p.failed for p in paths):
                        scores,g = batch.evaluate([p.x for p in paths])
                    proposals = [(p,s,geo.submit(project,p.tag['name'],p.x,p.update.step(grad)))
                                 for p,s,grad in zip(paths,scores,g) if not p.failed]
                    for path,score,future in proposals:
                        path.accept(score,future.result())
                    if t in P['steps']:
                        for job in jobs:
                            if job.done():
                                job.result()
                        folder = OUT/f'{tag}_t{t:03d}'
                        digest = seal(folder, paths, t, manifest)
                        jobs.append(collector.submit(verify,folder,digest,physics,original,cumulative))
                        dump(OUT/'design_status.json',dict(block=folder.name,time=time.time(),
                             blocks=len(jobs),planned=240,step=t,paths_active=sum(not p.failed for p in paths)))
        for job in jobs:
            job.result()
    if len(cumulative)!=7200 or len(report.summarize(cumulative))!=180:
        raise ValueError('Incomplete grid')
    pilot.write_csv(OUT/'changes.csv',cumulative)
    dump(OUT/'completion.json',dict(start=start,end=time.time(),planned=7200,
        valid=sum(r['valid'] for r in cumulative),changes=C.sha(OUT/'changes.csv'),
        summary=C.sha(OUT/'summary.csv'),manifest=manifest))


if __name__ == '__main__':
    main()
