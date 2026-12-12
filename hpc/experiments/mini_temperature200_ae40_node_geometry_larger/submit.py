"""Queue the larger-node freeze and gated physics through normal zeus."""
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
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry_larger'
IDS=(80,95,106,115,119)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ledger=OUT/'job_ledger.json'
    if ledger.exists() or (OUT/'frozen_designs.json').exists():
        raise FileExistsError('Larger-node study already submitted or frozen')
    state={'precheck':'5% movable counts 5/6/6/6/4 and ten distinct collision-free exact-degree control groups confirmed locally before submission',
           'source_gradients':str(ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry/v2/stage1'),
           'prepare_script_sha256':sha(CODE/'prepare.py'),
           'prepare_pbs_sha256':sha(CODE/'prepare.pbs'),'physical':{}}
    prepare=submit_qsub([str(CODE/'prepare.pbs')],host='zeus')
    state['prepare']=prepare;dump(ledger,state)
    print(f'prepare {prepare}',flush=True)
    for index in IDS:
        job=submit_qsub(['-W',f'depend=afterok:{prepare}','-v',f'INDEX={index}',
                         str(CODE/'physical.pbs')],host='zeus')
        state['physical'][str(index)]=job
        state['physical_script_sha256']=sha(CODE/'run_physical.py')
        state['physical_pbs_sha256']=sha(CODE/'physical.pbs')
        dump(ledger,state)
        print(f'physical {index} {job}',flush=True)
    dep='afterany:'+':'.join(state['physical'][str(index)] for index in IDS)
    collector=submit_qsub(['-W',f'depend={dep}',str(CODE/'collect.pbs')],host='zeus')
    state['collector']=collector
    state['collector_script_sha256']=sha(CODE/'collect.py')
    state['collector_pbs_sha256']=sha(CODE/'collect.pbs')
    dump(ledger,state)
    print(f'collector {collector}',flush=True)


if __name__=='__main__':
    main()
