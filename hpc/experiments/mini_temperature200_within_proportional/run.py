"""Within-trajectory exact gradient-proportional and matched sign-control study."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(os.environ['LSS_PROJECT_ROOT']).resolve();OUT=ROOT/'notebooks/results/mini_temperature200_within_proportional'
DIRECT=ROOT/'notebooks/results/mini_temperature200_early_direction_cohort';FROZEN_SRC=Path(os.environ['LSS_FROZEN_SRC']).resolve()
sys.path.insert(0,str(FROZEN_SRC))
spec=importlib.util.spec_from_file_location('frozen_direct_run',DIRECT/'code_snapshot/prior_run.py')
prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
physical=prior.physical

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def preflight(out):
    paths=[out/name for name in ('protocol.json','selection.json','source_manifest.json','frozen_designs.json')]
    protocol,selection,manifest,frozen=[json.loads(path.read_text()) for path in paths]
    if frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[1]) or frozen['source_manifest_sha256']!=sha(paths[2]) or manifest['protocol_sha256']!=sha(paths[0]) or manifest['selection_sha256']!=sha(paths[1]) or FROZEN_SRC!=(out/manifest['snapshot_root']/'src').resolve():raise ValueError('Frozen proportional study identity changed')
    if len(frozen['logical_conditions'])!=128:raise ValueError('Frozen design count changed')
    for item in manifest['files']:
        if sha(out/manifest['snapshot_root']/item['path'])!=item['sha256']:raise ValueError(f'Frozen source changed {item["path"]}')
    if sha(Path(physical.__file__))!=next(item['sha256'] for item in manifest['files'] if item['path']=='run_physical.py'):raise ValueError('Executed physical helper differs from frozen copy')
    for entry in list(protocol['common_inputs'].values())+list(protocol['dependencies'].values()):
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common/dependency changed')
    for n in protocol['networks'].values():
        for key in ('prior_protocol','prior_selection','prior_reference','prior_physical_results','prior_summary'):
            if sha(n[key]['path'])!=n[key]['sha256']:raise ValueError(f'Prior input changed {key}')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Original input changed')
        for item in [n['baseline'],*n['filtered_forward'].values(),*n.get('prior_reverse_reuse',{}).values()]:
            for entry in item['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError('Reused physical artifact changed')
    for design in frozen['designs']:
        if design['reused_prior']:
            for entry in design['reused_prior']['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError('Exact reused physical artifact changed')
        if design['network_sha256']!=sha(design['network_path'] if Path(design['network_path']).is_absolute() else out/design['network_path']):raise ValueError(f'Network hash changed {design["design_id"]}')
        if design['script_sha256']!=sha(design['script_path'] if Path(design['script_path']).is_absolute() else out/design['script_path']):raise ValueError(f'Script hash changed {design["design_id"]}')
    if (out/'runs').exists():raise FileExistsError('New proportional runs already exist')
    return protocol,frozen,manifest

def load_baseline(n):
    path=n['baseline']['artifacts']['trajectory.npz']['path']
    with np.load(path,allow_pickle=False) as source:
        reference=tuple(source[name].copy() for name in ('positions','velocities','boxes','steps'))
    pos,vel,box,steps=reference
    if pos.ndim!=3 or pos.shape[0]!=101 or pos.shape[-1]!=2 or vel.shape!=pos.shape or box.shape!=(101,4) or not np.array_equal(steps,np.arange(101)*200):raise ValueError('Hash-pinned prior baseline trajectory malformed')
    return reference

def failed_result(out,design,error):
    did=design['design_id'];directory=out/'runs'/did;directory.mkdir(exist_ok=True)
    row={'design_id':did,'trajectory_id':design['trajectory_id'],'arm':design['arm'],'top_count':design['top_count'],'amplitude':design['amplitude'],'orientation':design['orientation'],'trial':-1,'status':'failed','valid':False,'error':f'Uncaught {type(error).__name__}: {error}','job_id':os.environ.get('PBS_JOBID'),'frames_valid':0,'frames_total':101,'network_sha256':design['network_sha256'],'script_sha256':design['script_sha256']}
    physical.dump(directory/'result.json',row);return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);out=parser.parse_args().output_root.resolve()
    if out!=OUT:raise ValueError('Unexpected proportional output root')
    protocol,frozen,manifest=preflight(out);new=[d for d in frozen['designs'] if d['reused_prior'] is None];(out/'runs').mkdir()
    context={}
    for key,n in protocol['networks'].items():
        geometry=physical.original_geometry(Path(n['inputs']['original_network']['path']))
        baseline=load_baseline(n)
        if baseline[0].shape[1]!=len(geometry[0]):raise ValueError('Baseline/original node count changed')
        context[int(key)]=(geometry,baseline)
    physical.dump(out/'run_batch.json',{'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time(),'protocol_sha256':sha(out/'protocol.json'),'selection_sha256':sha(out/'selection.json'),'source_manifest_sha256':sha(out/'source_manifest.json'),'frozen_designs_sha256':sha(out/'frozen_designs.json'),'runner_sha256':sha(Path(__file__)),'prior_physical_runner_sha256':sha(DIRECT/'code_snapshot/prior_run.py'),'lammps_wrapper_sha256':sha(physical.LMP),'lammps_binary_sha256':sha(physical.BINARY),'planned_design_ids':[d['design_id'] for d in new],'max_workers':4})
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(prior.run_one,out,d,*context[d['trajectory_id']]):d for d in new}
        for future in concurrent.futures.as_completed(futures):
            design=futures[future]
            try:row=future.result()
            except Exception as error:row=failed_result(out,design,error)
            rows.append(row);pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False);print(row['design_id'],row['status'],flush=True)
    physical.dump(out/'run_complete.json',{'job_id':os.environ.get('PBS_JOBID'),'status':'completed','designs_run':len(rows),'designs_planned':len(new),'designs_valid':sum(bool(row['valid']) for row in rows),'designs_invalid':sum(not row['valid'] for row in rows),'finished_at_unix':time.time()})
if __name__=='__main__':main()
