"""Validate the sealed physical designs using matching original low-T trajectories."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import subprocess
import sys
import time

from .design import C, CODE, FREEZE, OUT, physical, read


def main():
    digest = C.sha(FREEZE)
    batch = read(FREEZE)
    if digest != read(OUT/'seal.json')['sha256']:
        raise ValueError('Design seal mismatch')
    if any(C.sha(C.ROOT/f)!=h for f,h in batch['code'].items()):
        raise ValueError('Inputs changed after seal')
    pending = [d for d in batch['designs'] if d['status']=='frozen']
    for d in pending:
        folder = OUT/'physics'/d['label']
        if C.sha(folder/'network.lmp')!=d['graph'] or C.sha(folder/'in.compression')!=d['script']:
            raise ValueError(d['label'])
    receipt = dict(freeze=digest,pid=os.getpid(),host=platform.node(),python=sys.executable,
                   start=time.time(),script=C.sha(CODE/'verify.py'),lammps=C.sha(C.LMP),workers=16,
                   counts=dict(Counter(d['status'] for d in batch['designs'])))
    print(receipt,flush=True)
    C.dump(OUT/f"launch_{int(receipt['start'])}.json",receipt)

    def run(d):
        dest = OUT/'results'/(d['label']+'.json')
        if dest.exists():
            row = read(dest)
            if row['freeze']!=digest or row['label']!=d['label']:
                raise ValueError(dest)
            return row
        info = dict(batch['networks'][d['name']]['verification'],
                    network_sha256=d['graph'],script_sha256=d['script'])
        try:
            result = physical.verify(OUT/'physics'/d['label'],info)
        except (RuntimeError,OSError,ValueError,subprocess.TimeoutExpired) as err:
            result = dict(status='failed',valid=False,error=f'{type(err).__name__}: {err}')
        row = dict(**result,freeze=digest,label=d['label'])
        C.dump(dest,row)
        return row

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = []
        for row in pool.map(run,pending):
            results.append(row)
            if not row['valid']:
                print(row['label'],row.get('error'),flush=True)
            if len(results)%40==0:
                print(len(results),round(time.time()-receipt['start'],2),flush=True)
    C.dump(OUT/'verification.json',dict(**receipt,end=time.time(),total=len(results),
                                       valid=sum(r['valid'] for r in results),rows=results))


if __name__=='__main__':
    main()
