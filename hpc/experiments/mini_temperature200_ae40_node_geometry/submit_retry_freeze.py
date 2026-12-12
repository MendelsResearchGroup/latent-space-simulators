"""Retry only the failed pre-physics freeze and its dependent verification."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
sys.path.insert(0,str(ROOT/'hpc/experiments/mini_temperature200_frames500'))
from prepare_rc_physical import dump,sha

CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry/v2'
IDS=(80,95,106,115,119)


def main():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    if 'retry1' in state or (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Retry already submitted or designs already frozen')
    if set(state['rank'])!={str(i) for i in IDS}:
        raise ValueError('Incomplete rank ledger')
    if sha(CODE/'rank_nodes_v2.py')!=state['rank_script_sha256']:
        raise ValueError('Validated rank source changed')
    for index in IDS:
        record=json.loads((OUT/'stage1'/f'network_{index:05d}'/'selection.json').read_text())
        if record['precision_driver_sha256']!=sha(CODE/'rank_nodes_v2.py'):
            raise ValueError(f'V2 rank provenance mismatch {index}')
        if max(record['zero_edit_parity'].values())>1e-5 or any(
            sum(row['within_tolerance'] for row in record['finite_difference'][objective]['ladder'])<2
            for objective in ('intra','inter')):
            raise ValueError(f'V2 gate failed {index}')
    retry={'reason':'Initial freeze job 4748100 failed before creating designs because historical control helper required ten distinct controls per slot; exact-degree group matching corrected to allow reuse across ten unique groups.',
           'old_freeze':'4748100.zeus-master',
           'prepare_sha256':sha(CODE/'prepare.py'),'pbs_sha256':sha(CODE/'freeze.pbs'),
           'physical':{}}
    freeze=submit_qsub([str(CODE/'freeze.pbs')],host='zeus')
    retry['freeze']=freeze;state['retry1']=retry;dump(ledger,state)
    print(f'freeze {freeze}',flush=True)
    for index in IDS:
        job=submit_qsub(['-W',f'depend=afterok:{freeze}','-v',f'INDEX={index}',
                         str(CODE/'physical.pbs')],host='zeus')
        retry['physical'][str(index)]=job
        retry['physical_runner_sha256']=sha(CODE/'run_physical.py')
        retry['physical_pbs_sha256']=sha(CODE/'physical.pbs')
        dump(ledger,state)
        print(f'physical {index} {job}',flush=True)
    dependency='afterany:'+':'.join(retry['physical'][str(i)] for i in IDS)
    collector=submit_qsub(['-W',f'depend={dependency}',str(CODE/'collect.pbs')],host='zeus')
    retry['collector']=collector
    retry['collector_script_sha256']=sha(CODE/'collect.py')
    retry['collector_pbs_sha256']=sha(CODE/'collect.pbs')
    dump(ledger,state)
    print(f'collector {collector}',flush=True)


if __name__=='__main__':
    main()
