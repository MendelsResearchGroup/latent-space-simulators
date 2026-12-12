"""Run a frozen network's 51-frame node-geometry designs."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_rc40_early')]
import run_physical as shared
from graph_utils import directional_side_indices_from_box
from prepare_rc_physical import dump,sha
from rank_nodes import OUT as BASE,MANIFEST,MODEL,IDS

OUT=BASE/'v2'

shared.OUT=OUT
shared.RUNS=OUT/'runs'


def main(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    if protocol['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json'):
        raise ValueError('Unfrozen protocol')
    if protocol['selection_sha256']!=sha(OUT/'frozen_selection.json'):
        raise ValueError('Frozen selection changed')
    if sha(MODEL/'ae.pt')!=json.loads((OUT/'frozen_selection.json').read_text())['model_sha256']:
        raise ValueError('Frozen AE changed')
    if sha(shared.LMP)!=protocol['lammps_wrapper_sha256'] or sha(shared.BINARY)!=protocol['lammps_binary_sha256']:
        raise ValueError('Pinned LAMMPS changed')
    if len(frozen['designs'])!=225 or len(frozen['conditions'])!=230:
        raise ValueError('Incomplete frozen cohort')
    for design in frozen['designs']:
        if sha(OUT/design['network_path'])!=design['network_sha256'] or sha(OUT/design['script_path'])!=design['script_sha256']:
            raise ValueError(f'Frozen input changed: {design["design_id"]}')
    selected=[d for d in frozen['designs'] if d['trajectory_id']==index]
    if len(selected)!=45:
        raise ValueError('Expected exactly 45 designs per network')
    manifest=json.loads(MANIFEST.read_text())
    source=manifest['datasets']['stiffness_low']['records'][index]
    if sha(Path(source['trajectory_path']))!=protocol['source_hashes'][str(index)]['trajectory']:
        raise ValueError('Original trajectory changed')
    original=torch.load(source['trajectory_path'],map_location='cpu',weights_only=False)[0]
    sides=directional_side_indices_from_box(original,quantile=.10)
    shared.RUNS.mkdir(exist_ok=True)
    batch=OUT/f'run_batch_{index:05d}.json'
    if batch.exists():
        raise FileExistsError(batch)
    dump(batch,{'job_id':os.environ.get('PBS_JOBID'),'trajectory_id':index,
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),
        'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'runner_sha256':sha(Path(__file__)),'shared_runner_sha256':sha(Path(shared.__file__)),
        'fixed_side_indices':{k:v.tolist() for k,v in sides.items()},
        'planned_design_ids':[d['design_id'] for d in selected],'started_at_unix':time.time()})
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(shared.run_one,d,sides):d['design_id'] for d in selected}
        for future in concurrent.futures.as_completed(futures):
            try:
                row=future.result()
            except Exception as error:
                row={'design_id':futures[future],'status':'failed','valid':False,
                     'error':f'Uncaught {type(error).__name__}: {error}'}
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/f'design_progress_{index:05d}.csv',index=False)
            print(row['design_id'],row['status'],flush=True)
    dump(OUT/f'run_complete_{index:05d}.json',{'job_id':os.environ.get('PBS_JOBID'),
        'trajectory_id':index,'designs_total':len(rows),
        'designs_valid':sum(bool(row.get('valid')) for row in rows),
        'designs_failed':sum(not row.get('valid') for row in rows),
        'finished_at_unix':time.time()})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
