"""Run every frozen active-spring intervention once, including the baseline."""
from __future__ import annotations

import concurrent.futures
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

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from auxetic.thermal import read_lammps_dump
from graph_utils import directional_side_indices_from_box
from prepare_rc_physical import dump,sha
from hpc.experiments.mini_temperature200_rc40_early.run_physical import measure

OUT = ROOT/'notebooks/results/mini_temperature200_active_pruning'
RUNS = OUT/'runs'
MANIFEST = ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
AE = ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt'
LMP = ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
BINARY = ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'


def run_one(design,sides):
    design_id = design['design_id']
    directory = RUNS/design_id
    directory.mkdir()
    result = {'design_id':design_id,'status':'failed','valid':False,'error':None,
        'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time()}
    try:
        network,script = OUT/design['network_path'],OUT/design['script_path']
        if sha(network)!=design['network_sha256'] or sha(script)!=design['script_sha256']:
            raise ValueError('Frozen input hash mismatch')
        shutil.copyfile(network,directory/'network.lmp')
        shutil.copyfile(script,directory/'in.compression')
        with (directory/'stdout.log').open('w') as stdout,(directory/'stderr.log').open('w') as stderr:
            completed = subprocess.run([str(LMP),'-screen','none','-in','in.compression'],
                cwd=directory,stdout=stdout,stderr=stderr,check=False,timeout=600)
        result['lammps_returncode'] = completed.returncode
        if completed.returncode:
            raise RuntimeError(f'LAMMPS exited {completed.returncode}')
        physical,curve,pos,boxes = measure(read_lammps_dump(directory/'trajectory.lammpstrj'),sides)
        curve.to_csv(directory/'curve_0_50.csv',index=False)
        np.savez_compressed(directory/'trajectory_0_50.npz',positions=pos,boxes=boxes,
            steps=np.arange(51)*200)
        result.update(physical)
        result.update(status='completed',valid=True,
            curve_path=str((directory/'curve_0_50.csv').relative_to(OUT)),
            trajectory_sha256=sha(directory/'trajectory.lammpstrj'),
            curve_sha256=sha(directory/'curve_0_50.csv'))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        log = directory/'log.lammps'
        result['log_tail'] = log.read_text(errors='replace')[-2400:] if log.exists() else ''
    result['finished_at_unix'] = time.time()
    dump(directory/'result.json',result)
    return result


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT/'frozen_designs.json').read_text())
    protocol = json.loads((OUT/'physical_protocol.json').read_text())
    if frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json') or protocol['selection_sha256']!=sha(OUT/'selection.json'):
        raise ValueError('Frozen selection/protocol hash changed')
    if protocol['model_sha256']!=sha(AE) or sha(LMP)!=protocol['lammps_wrapper_sha256'] or sha(BINARY)!=protocol['lammps_binary_sha256']:
        raise ValueError('Pinned model or runtime changed')
    if len(frozen['designs'])!=23 or len(frozen['conditions'])!=24 or RUNS.exists():
        raise ValueError('Frozen matrix count changed or runs already exist')
    for design in frozen['designs']:
        if sha(OUT/design['network_path'])!=design['network_sha256'] or sha(OUT/design['script_path'])!=design['script_sha256']:
            raise ValueError('Frozen graph/script changed')
    manifest = json.loads(MANIFEST.read_text())
    record = manifest['datasets']['stiffness_low']['records'][119]
    path = Path(record['trajectory_path'])
    if sha(path)!=protocol['original_trajectory_sha256']:
        raise ValueError('Cached original trajectory changed')
    graph = torch.load(path,map_location='cpu',weights_only=False)[0]
    sides = directional_side_indices_from_box(graph,quantile=.10)
    RUNS.mkdir()
    dump(OUT/'run_batch.json',{'job_id':os.environ.get('PBS_JOBID'),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),
        'protocol_sha256':sha(OUT/'physical_protocol.json'),'runner_sha256':sha(Path(__file__)),
        'fixed_side_indices':{key:value.tolist() for key,value in sides.items()},
        'planned_design_ids':[row['design_id'] for row in frozen['designs']],
        'max_workers':8,'started_at_unix':time.time()})
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run_one,design,sides):design['design_id'] for design in frozen['designs']}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except Exception as error:
                row = {'design_id':futures[future],'status':'failed','valid':False,
                    'error':f'Uncaught {type(error).__name__}: {error}'}
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/'design_progress.csv',index=False)
            print(row['design_id'],row['status'],flush=True)
    dump(OUT/'run_complete.json',{'job_id':os.environ.get('PBS_JOBID'),
        'designs_total':len(rows),'designs_valid':sum(bool(r.get('valid')) for r in rows),
        'designs_failed':sum(not r.get('valid') for r in rows),'finished_at_unix':time.time()})


if __name__=='__main__':
    main()
