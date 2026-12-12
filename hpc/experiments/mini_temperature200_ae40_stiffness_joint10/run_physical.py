"""Verify every pre-frozen stiffness_low design under its raw thermal script."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box
from prepare_rc_physical import dump,sha

EARLY=ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py'
spec=importlib.util.spec_from_file_location('ae40_intra_early_measure',EARLY)
early=importlib.util.module_from_spec(spec);spec.loader.exec_module(early)
measure=early.measure
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_stiffness_joint10'
RUNS=OUT/'runs'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt'
LMP=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
BINARY=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
IDS=tuple(range(81,91))


def run_one(design,sides):
    design_id=design['design_id'];directory=RUNS/design_id
    directory.mkdir()
    result={'design_id':design_id,'source':design['source'],'trajectory_id':design['trajectory_id'],
        'status':'failed','valid':False,'run_dir':str(directory.relative_to(OUT)),
        'error':None,'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time()}
    try:
        network=OUT/design['network_path'];script=OUT/design['script_path']
        if sha(network)!=design['network_sha256'] or sha(script)!=design['script_sha256']:
            raise ValueError('Frozen input hash mismatch')
        shutil.copyfile(network,directory/'network.lmp')
        shutil.copyfile(script,directory/'in.compression')
        if sha(directory/'network.lmp')!=design['network_sha256'] or sha(directory/'in.compression')!=design['script_sha256']:
            raise ValueError('Copied input hash mismatch')
        with (directory/'stdout.log').open('w') as stdout,(directory/'stderr.log').open('w') as stderr:
            completed=subprocess.run([str(LMP),'-screen','none','-in','in.compression'],cwd=directory,
                stdout=stdout,stderr=stderr,check=False,timeout=600)
        result['lammps_returncode']=completed.returncode
        if completed.returncode:
            raise RuntimeError(f'LAMMPS exited {completed.returncode}')
        metrics,curve,positions,boxes=measure(read_lammps_dump(directory/'trajectory.lammpstrj'),sides)
        curve.to_csv(directory/'curve_0_50.csv',index=False)
        np.savez_compressed(directory/'trajectory_0_50.npz',positions=positions,boxes=boxes,
                            steps=np.arange(51)*200)
        result.update(metrics)
        result.update(status='completed',valid=True,
            curve_path=str((directory/'curve_0_50.csv').relative_to(OUT)),
            trajectory_sha256=sha(directory/'trajectory.lammpstrj'),
            curve_sha256=sha(directory/'curve_0_50.csv'))
    except Exception as error:
        result['error']=f'{type(error).__name__}: {error}'
        log=directory/'log.lammps'
        result['log_tail']=log.read_text(errors='replace')[-2400:] if log.exists() else ''
    result['finished_at_unix']=time.time()
    dump(directory/'result.json',result)
    return result


def main(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    selection=json.loads((OUT/'frozen_selection.json').read_text())
    if protocol['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json') or \
       protocol['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
       protocol['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json') or \
       selection['model_sha256']!=sha(MODEL):
        raise ValueError('Incomplete/changed all-cohort freeze')
    if sha(LMP)!=protocol['lammps_wrapper_sha256'] or sha(BINARY)!=protocol['lammps_binary_sha256']:
        raise ValueError('Pinned LAMMPS changed')
    if frozen['design_hash_aliases_sha256']!=sha(OUT/'design_hash_aliases.json') or \
       len(frozen['designs'])!=1330 or len(frozen['conditions'])!=1380 or set(selection['ids'])!=set(IDS):
        raise ValueError('Incomplete ten-network design matrix')
    for design in frozen['designs']:
        if sha(OUT/design['network_path'])!=design['network_sha256'] or \
           sha(OUT/design['script_path'])!=design['script_sha256']:
            raise ValueError(f'Frozen design/script changed: {design["design_id"]}')
    selected=[design for design in frozen['designs'] if design['trajectory_id']==index]
    if len(selected)!=133:
        raise ValueError(f'Expected 133 designs for {index}')
    manifest=json.loads(MANIFEST.read_text())
    source=manifest['datasets']['stiffness_low']['records'][index]
    if sha(Path(source['trajectory_path']))!=protocol['source_hashes'][str(index)]['trajectory']:
        raise ValueError('Original trajectory hash changed')
    if source['thermal_seed']!=protocol['original_thermal_seed'][str(index)]:
        raise ValueError('Raw thermal seed changed')
    graph=torch.load(source['trajectory_path'],map_location='cpu',weights_only=False)[0]
    sides=directional_side_indices_from_box(graph,quantile=.1)
    expected=selection['original_fixed_side_indices'][str(index)]
    if any(sorted(map(int,sides[name]))!=sorted(expected[name]) for name in expected):
        raise ValueError('Original fixed measurement sides changed')
    RUNS.mkdir(exist_ok=True)
    batch=OUT/f'run_batch_{index:05d}.json'
    if batch.exists():
        raise FileExistsError(batch)
    dump(batch,{'job_id':os.environ.get('PBS_JOBID'),'trajectory_id':index,
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),
        'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'direction_expectation_sha256':sha(OUT/'direction_expectation.json'),
        'runner_sha256':sha(Path(__file__)),'measure_source_sha256':sha(EARLY),
        'fixed_side_indices':{name:values.tolist() for name,values in sides.items()},
        'planned_design_ids':[design['design_id'] for design in selected],
        'max_workers':8,'started_at_unix':time.time()})
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(run_one,design,sides):design['design_id'] for design in selected}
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
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    main(parser.parse_args().index)
