"""Submit the declared AE40 node-geometry dependency chain through zeus."""
from __future__ import annotations

import argparse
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


def submit_stage(index):
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text()) if ledger.exists() else {'rank':{},'physical':{}}
    if str(index) in state['rank']:
        raise FileExistsError(f'Rank job already recorded for {index}')
    job=submit_qsub(['-v',f'INDEX={index}',str(CODE/'rank.pbs')],host='zeus')
    state['rank'][str(index)]=job
    state['rank_script_sha256']=sha(CODE/'rank_nodes_v2.py')
    state['rank_pbs_sha256']=sha(CODE/'rank.pbs')
    dump(ledger,state)
    print(f'rank {index} {job}',flush=True)


def submit_remainder():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    if set(state['rank'])!={str(i) for i in IDS}:
        raise ValueError('All five rank jobs must be recorded')
    if 'freeze' in state:
        raise FileExistsError('Freeze already submitted')
    if sha(CODE/'rank_nodes_v2.py')!=state['rank_script_sha256'] or sha(CODE/'rank.pbs')!=state['rank_pbs_sha256']:
        raise ValueError('Rank source changed after submission')
    dependency='afterok:'+':'.join(state['rank'][str(i)] for i in IDS if state['rank'][str(i)]!='local_validated')
    freeze=submit_qsub(['-W',f'depend={dependency}',str(CODE/'freeze.pbs')],host='zeus')
    state['freeze']=freeze
    state['freeze_script_sha256']=sha(CODE/'prepare.py')
    state['freeze_pbs_sha256']=sha(CODE/'freeze.pbs')
    dump(ledger,state)
    print(f'freeze {freeze}',flush=True)
    for index in IDS:
        job=submit_qsub(['-W',f'depend=afterok:{freeze}','-v',f'INDEX={index}',
                         str(CODE/'physical.pbs')],host='zeus')
        state['physical'][str(index)]=job
        state['physical_script_sha256']=sha(CODE/'run_physical.py')
        state['physical_pbs_sha256']=sha(CODE/'physical.pbs')
        dump(ledger,state)
        print(f'physical {index} {job}',flush=True)
    dependency='afterany:'+':'.join(state['physical'][str(i)] for i in IDS)
    collector=submit_qsub(['-W',f'depend={dependency}',str(CODE/'collect.pbs')],host='zeus')
    state['collector']=collector
    state['collector_script_sha256']=sha(CODE/'collect.py')
    state['collector_pbs_sha256']=sha(CODE/'collect.pbs')
    dump(ledger,state)
    print(f'collector {collector}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--index',type=int,choices=IDS)
    parser.add_argument('--remainder',action='store_true')
    args=parser.parse_args()
    if args.remainder:
        submit_remainder()
    elif args.index is not None:
        submit_stage(args.index)
    else:
        parser.error('Choose --index or --remainder')
