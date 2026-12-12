"""Verify thirty frozen direct edits after six independent baseline compatibility gates."""
from __future__ import annotations
import argparse, concurrent.futures, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(os.environ['LSS_PROJECT_ROOT']).resolve()
OUT=ROOT/'notebooks/results/mini_temperature200_early_direction_cohort'
PRIOR=ROOT/'notebooks/results/mini_temperature200_early_path'
FROZEN_SRC=Path(os.environ['LSS_FROZEN_SRC']).resolve()
sys.path.insert(0,str(FROZEN_SRC))
spec=importlib.util.spec_from_file_location('frozen_early_run',PRIOR/'code_snapshot/run.py')
prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
physical=prior.physical

def load_reference(path,frame_count,node_count):
    reference=tuple(value[:101].copy() for value in prior.read_dump(path,frame_count))
    pos,vel,box,steps=reference
    if pos.shape!=(101,node_count,2) or vel.shape!=pos.shape or box.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):
        raise ValueError(f'Full-precision reference shape/cadence changed: {path}')
    return reference

def preflight(out):
    paths=[out/name for name in ('protocol.json','frozen_designs.json','source_manifest.json','selection.json')]
    protocol,frozen,manifest,selection=[json.loads(path.read_text()) for path in paths]
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=physical.sha(paths[0]) or frozen['selection_sha256']!=physical.sha(paths[3]) or frozen['source_manifest_sha256']!=physical.sha(paths[2]) or manifest['protocol_sha256']!=physical.sha(paths[0]) or manifest['selection_sha256']!=physical.sha(paths[3]) or FROZEN_SRC!=(out/manifest['snapshot_root']/'src').resolve():raise ValueError('Frozen direct cohort identity changed')
    if len(protocol['new_networks'])!=6 or len(frozen['designs'])!=30 or len(set(d['design_id'] for d in frozen['designs']))!=30:raise ValueError('Frozen direct cohort count changed')
    if manifest['prior_source_manifest_sha256']!=physical.sha(PRIOR/'source_manifest.json') or protocol['dependencies']['prior_run_sha256']!=physical.sha(PRIOR/'code_snapshot/run.py') or manifest['lammps_wrapper_sha256']!=physical.sha(physical.LMP) or manifest['lammps_binary_sha256']!=physical.sha(physical.BINARY):raise ValueError('Frozen physical dependencies changed')
    physical_source=next(row for row in manifest['files'] if row['path']=='run_physical.py')
    if physical.sha(Path(physical.__file__))!=physical_source['sha256']:
        raise ValueError('Executed physical helper differs from frozen copy')
    for entry in manifest['files']:
        if physical.sha(out/manifest['snapshot_root']/entry['path'])!=entry['sha256']:raise ValueError(f'Frozen source changed {entry["path"]}')
    for entry in protocol['common_inputs'].values():
        if physical.sha(entry['path'])!=entry['sha256']:raise ValueError('Common input hash changed')
    if physical.sha(protocol['cohort_selection']['path'])!=protocol['cohort_selection']['sha256']:
        raise ValueError('Frozen cohort selection changed')
    prior_reuse=Path(protocol['reuse']['prior_study_root'])
    for name,value in protocol['reuse']['sha256'].items():
        if physical.sha(prior_reuse/name)!=value:raise ValueError(f'Frozen previous result changed: {name}')
    for key,n in protocol['new_networks'].items():
        group=[d for d in frozen['designs'] if d['network_key']==key]
        if len(group)!=5 or sum(d['arm']=='baseline' for d in group)!=1 or {d['orientation'] for d in group if d['arm']=='target'}!={'forward','reverse'}:raise ValueError(f'Direct design matrix changed {key}')
        for entry in n['inputs'].values():
            if physical.sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared network input changed {key}')
        for d in group:
            if d['network_sha256']!=n['inputs']['original_network']['sha256']:raise ValueError(f'Original network changed {d["design_id"]}')
            for kind in ('network','script'):
                if physical.sha(out/d[f'{kind}_path'])!=d[f'{kind}_sha256']:raise ValueError(f'Frozen design changed {d["design_id"]}/{kind}')
    if (out/'runs').exists():raise FileExistsError('Direct physical runs already exist')
    return protocol,frozen,manifest

def failed_unrun(out,design,reason):
    did=design['design_id'];directory=out/'runs'/did;directory.mkdir()
    row={'design_id':did,'network_key':design['network_key'],'trajectory_id':design['trajectory_id'],'source':design['source'],'arm':design['arm'],'amplitude':design['amplitude'],'orientation':design['orientation'],'status':'not_run','valid':False,'error':reason,'job_id':os.environ.get('PBS_JOBID'),'frames_total':101,'frames_valid':0,'network_sha256':design['network_sha256'],'script_sha256':design['script_sha256']}
    physical.dump(directory/'result.json',row);return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);out=parser.parse_args().output_root.resolve()
    if out!=OUT:raise ValueError('Unexpected direct study root')
    protocol,frozen,manifest=preflight(out);designs=frozen['designs'];(out/'runs').mkdir()
    physical.dump(out/'run_batch.json',{'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time(),'protocol_sha256':physical.sha(out/'protocol.json'),'frozen_designs_sha256':physical.sha(out/'frozen_designs.json'),'source_manifest_sha256':physical.sha(out/'source_manifest.json'),'runner_sha256':physical.sha(Path(__file__)),'prior_physical_runner_sha256':physical.sha(PRIOR/'code_snapshot/run.py'),'lammps_wrapper_sha256':physical.sha(physical.LMP),'lammps_binary_sha256':physical.sha(physical.BINARY),'planned_design_ids':[d['design_id'] for d in designs],'planned_design_input_sha256':{d['design_id']:{'network':d['network_sha256'],'script':d['script_sha256']} for d in designs},'max_workers':4})
    rows=[]
    for key,n in protocol['new_networks'].items():
        group=[d for d in designs if d['network_key']==key]
        geometry=physical.original_geometry(Path(n['inputs']['original_network']['path']))
        reference=load_reference(Path(n['inputs']['physical_reference_dump']['path']),n['reference_dump_frames'],len(geometry[0]))
        baseline=next(d for d in group if d['arm']=='baseline')
        row=prior.run_one(out,baseline,geometry,reference);row['network_key']=key;row['source']=n['source'];rows.append(row)
        pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False);print(did_status(row),flush=True)
        if not row['valid']:
            for d in group:
                if d['arm']=='baseline':continue
                failed=failed_unrun(out,d,f'Baseline compatibility gate failed: {row["error"]}');rows.append(failed);print(did_status(failed),flush=True)
            pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False)
            continue
        with np.load(out/'runs'/baseline['design_id']/'trajectory.npz') as replay:
            common=tuple(replay[name].copy() for name in ('positions','velocities','boxes','steps'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(prior.run_one,out,d,geometry,common):d for d in group if d['arm']!='baseline'}
            for future in concurrent.futures.as_completed(futures):
                d=futures[future]
                try:row=future.result();row['network_key']=key;row['source']=n['source']
                except Exception as error:
                    row=failed_unrun(out,d,f'Uncaught {type(error).__name__}: {error}')
                rows.append(row);pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False);print(did_status(row),flush=True)
    physical.dump(out/'run_complete.json',{'job_id':os.environ.get('PBS_JOBID'),'status':'completed','designs_run':len(rows),'designs_planned':30,'designs_valid':sum(bool(r['valid']) for r in rows),'designs_invalid':sum(not r['valid'] for r in rows),'finished_at_unix':time.time()})

def did_status(row):return f"{row['design_id']} {row['status']}"
if __name__=='__main__':main()
