"""Submit global freeze, ten three-network physical batches, and pooled audit."""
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
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
OLD=ROOT/'notebooks/results/mini_temperature200_ae40_node_joint10'
FRESH=(80,)+tuple(range(91,120))
BATCHES=tuple(FRESH[n:n+3] for n in range(0,len(FRESH),3))

def main():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    labels={':'.join(map(str,batch)) for batch in BATCHES}
    retry=state.get('rank_retry',{})
    failed_labels={'80:91:92','102:103:104','108:109:110'}
    if state['fresh_cohort']!=list(FRESH) or set(state['rank_batches'])!=labels or \
       set(retry.get('jobs',{}))!={'91:92','102:103:104','108:109:110'} or 'prepare' in state:
        raise ValueError('Rank batch ledger incomplete or downstream already submitted')
    old_ledger=json.loads((OLD/'job_ledger.json').read_text())
    old_collector=old_ledger['collector']
    snapshot=OUT/'source_snapshot'/'downstream'
    snapshot.mkdir(parents=True,exist_ok=False)
    paths=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[ROOT/'hpc/submission.py']
    paths.extend((ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10').glob('*.py'))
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
    state['reused_joint10_collector_job']=old_collector
    state['physical_batches']={}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    rank_jobs=[state['rank_batches'][label] for label in sorted(labels-failed_labels)]
    rank_jobs.extend(retry['jobs'][label] for label in ('91:92','102:103:104','108:109:110'))
    rank_dependency='afterok:'+':'.join(rank_jobs)
    prepare=submit_qsub(['-W',f'depend={rank_dependency}',str(CODE/'prepare.pbs')],host='zeus',timeout=60)
    state['prepare']=prepare;save()
    print('prepare',prepare,flush=True)
    for batch in BATCHES:
        label=':'.join(map(str,batch))
        job=submit_qsub(['-W',f'depend=afterok:{prepare}','-v',f'BATCH={label}',
                         str(CODE/'physical.pbs')],host='zeus',timeout=60)
        state['physical_batches'][label]=job;save()
        print('physical',label,job,flush=True)
    phys_dependency='afterany:'+':'.join(state['physical_batches'][':'.join(map(str,batch))] for batch in BATCHES)
    collector=submit_qsub(['-W',f'depend={phys_dependency},afterok:{old_collector}',
                           str(CODE/'collect.pbs')],host='zeus',timeout=60)
    state['collector']=collector;save()
    print('collector',collector,flush=True)

if __name__=='__main__':
    main()
