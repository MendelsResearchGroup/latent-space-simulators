"""Retry only eight rankings blocked by the obsolete original K*L0 gate."""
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
MISSING=(91,92,102,103,104,108,109,110)
BATCHES=((91,92),(102,103,104),(108,109,110))
SUCCEEDED=(80,93,94,95,96,97,98,99,100,101,105,106,107,111,112,113,114,115,116,117,118,119)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    if 'rank_retry' in state or len(state['rank_batches'])!=10:
        raise ValueError('Original rank ledger incomplete or retry already submitted')
    first=OUT/'source_snapshot'/'rank'
    for relative,expected in state['rank_source_sha256'].items():
        if digest(first/relative)!=expected:
            raise ValueError(f'Original frozen rank snapshot changed: {relative}')
    found={int(path.parent.name.split('_')[-1]) for path in (OUT/'stage1').glob('network_*/selection.json')}
    if found!=set(SUCCEEDED) or found&set(MISSING):
        raise ValueError(f'Unexpected existing stage-1 selection IDs: {sorted(found)}')
    snapshot=OUT/'source_snapshot'/'rank_retry'
    snapshot.mkdir(parents=True,exist_ok=False)
    paths=[CODE/name for name in ('rank.py','rank_independent.py','source_independent.py',
                                  'rank.pbs','submit_rank_retry.py')]
    paths += list((ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10').glob('*.py'))
    paths += [ROOT/'hpc/submission.py']
    for directory in ('mini_temperature200_ae40_node_geometry','mini_temperature200_frames500'):
        paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
    paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
    hashes={}
    for path in paths:
        relative=path.relative_to(ROOT)
        target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)]=digest(path)
    state['rank_retry']={'reason':'Original K*L0 identity audit rounded just above 2e-6 for IDs91,102,108; independent fixed-K experiment requires finite positive original K/rest, not unit product',
        'original_failed_batches':{label:state['rank_batches'][label] for label in ('80:91:92','102:103:104','108:109:110')},
        'original_succeeded_ids':SUCCEEDED,'retry_ids':MISSING,
        'source_sha256':hashes,'jobs':{}}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    for batch in BATCHES:
        label=':'.join(map(str,batch))
        job=submit_qsub(['-v',f'BATCH={label}',str(CODE/'rank.pbs')],host='zeus',timeout=60)
        state['rank_retry']['jobs'][label]=job
        save()
        print('rank_retry',label,job,flush=True)

if __name__=='__main__':
    main()
