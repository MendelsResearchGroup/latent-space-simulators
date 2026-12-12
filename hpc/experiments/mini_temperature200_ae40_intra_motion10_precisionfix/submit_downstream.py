"""Queue dependent global freeze, ten physical jobs, and final collector."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_intra_motion10_precisionfix'
IDS=tuple(range(81,91))

def main():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    if set(state['rank'])!={str(i) for i in IDS} or 'prepare' in state:
        raise ValueError('Incomplete rank jobs or downstream already submitted')
    snapshot=OUT/'source_snapshot'/'downstream'
    snapshot.mkdir(parents=True,exist_ok=False)
    paths=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[ROOT/'hpc/submission.py']
    for directory in ('mini_temperature200_ae40_node_geometry',
                      'mini_temperature200_ae40_node_geometry_larger',
                      'mini_temperature200_ae40_node_geometry_fixed_boundary_v2',
                      'mini_temperature200_frames500','mini_temperature200_rc40_early'):
        paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
    paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
    hashes={}
    for path in paths:
        relative=path.relative_to(ROOT);target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    state['downstream_source_sha256']=hashes
    state['physical']={}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    dependency='afterok:'+':'.join(state['rank'][str(i)] for i in IDS)
    prepare=submit_qsub(['-W',f'depend={dependency}',str(CODE/'prepare.pbs')],host='zeus',timeout=60)
    state['prepare']=prepare;save()
    print('prepare',prepare,flush=True)
    for index in IDS:
        job=submit_qsub(['-W',f'depend=afterok:{prepare}','-v',f'INDEX={index}',
                         str(CODE/'physical.pbs')],host='zeus',timeout=60)
        state['physical'][str(index)]=job;save()
        print('physical',index,job,flush=True)
    dependency='afterany:'+':'.join(state['physical'][str(i)] for i in IDS)
    collector=submit_qsub(['-W',f'depend={dependency}',str(CODE/'collect.pbs')],host='zeus',timeout=60)
    state['collector']=collector;save()
    print('collector',collector,flush=True)

if __name__=='__main__':
    main()
