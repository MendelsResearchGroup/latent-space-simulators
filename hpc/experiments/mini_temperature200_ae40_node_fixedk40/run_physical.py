"""Run only the 30 newly frozen fixed-K node interventions."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR)]
from graph_utils import directional_side_indices_from_box
from prepare_rc_physical import dump,sha

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
LMP=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
BINARY=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
FRESH=(80,)+tuple(range(91,120))

def prior_runner():
    spec=importlib.util.spec_from_file_location('fixedk40_prior_runner',PRIOR/'run_physical.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT=OUT
    module.RUNS=OUT/'runs'
    return module

def main(indices):
    if not indices or len(set(indices))!=len(indices) or not set(indices).issubset(set(FRESH)):
        raise ValueError('Batch must contain distinct approved additional IDs')
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    selection=json.loads((OUT/'frozen_selection.json').read_text())
    if protocol['status']!='frozen_before_lammps' or \
       frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json') or \
       protocol['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
       protocol['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json') or \
       protocol['reused_joint10_sha256']!=sha(OUT/'reused_joint10.json') or \
       selection['model_sha256']!=sha(MODEL) or \
       len(frozen['fresh_designs'])!=1350 or len(frozen['fresh_conditions'])!=1380 or \
       set(selection['fresh_ids'])!=set(FRESH):
        raise ValueError('Incomplete or changed global pre-physical freeze')
    if sha(LMP)!=protocol['lammps_wrapper_sha256'] or sha(BINARY)!=protocol['lammps_binary_sha256']:
        raise ValueError('Pinned LAMMPS changed')
    if frozen['design_hash_aliases_sha256']!=sha(OUT/'design_hash_aliases.json'):
        raise ValueError('Graph alias audit changed')
    for design in frozen['fresh_designs']:
        if sha(OUT/design['network_path'])!=design['network_sha256'] or \
           sha(OUT/design['script_path'])!=design['script_sha256']:
            raise ValueError(f'Frozen design changed {design["design_id"]}')
    manifest=json.loads(MANIFEST.read_text())
    prior=prior_runner()
    prior.RUNS.mkdir(exist_ok=True)
    for index in indices:
        selected=[design for design in frozen['fresh_designs'] if design['trajectory_id']==index]
        if len(selected)!=45:
            raise ValueError(f'Expected 45 frozen designs for {index}')
        record=manifest['datasets']['node_low']['records'][index]
        if sha(Path(record['trajectory_path']))!=protocol['source_hashes'][str(index)]['trajectory'] or \
           record['thermal_seed']!=protocol['original_thermal_seed'][str(index)]:
            raise ValueError(f'Original source/seed changed {index}')
        graph=torch.load(record['trajectory_path'],map_location='cpu',weights_only=False)[0]
        sides=directional_side_indices_from_box(graph,quantile=.1)
        expected=selection['original_fixed_side_indices'][str(index)]
        if any(sorted(map(int,sides[name]))!=sorted(expected[name]) for name in expected):
            raise ValueError(f'Original fixed sides changed {index}')
        batch=OUT/f'run_batch_{index:05d}.json'
        if batch.exists():
            raise FileExistsError(batch)
        dump(batch,{'job_id':os.environ.get('PBS_JOBID'),'trajectory_id':index,
            'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),
            'protocol_sha256':sha(OUT/'physical_protocol.json'),
            'selection_sha256':sha(OUT/'frozen_selection.json'),
            'direction_expectation_sha256':sha(OUT/'direction_expectation.json'),
            'runner_sha256':sha(Path(__file__)),'prior_runner_sha256':sha(PRIOR/'run_physical.py'),
            'fixed_side_indices':{name:values.tolist() for name,values in sides.items()},
            'planned_design_ids':[design['design_id'] for design in selected],
            'max_workers':8,'started_at_unix':time.time()})
        rows=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures={pool.submit(prior.run_one,design,sides):design['design_id'] for design in selected}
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
    parser=argparse.ArgumentParser()
    parser.add_argument('--indices',required=True)
    args=parser.parse_args()
    main(tuple(int(part) for part in args.indices.split(':')))
