"""Within-trajectory exact gradient-proportional and matched sign-control study."""
from __future__ import annotations
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__import__('os').environ['LSS_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
OUT=ROOT/'notebooks/results/mini_temperature200_within_proportional'

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main():
    paths=[OUT/name for name in ('protocol.json','selection.json','source_manifest.json','frozen_designs.json')]
    protocol,selection,manifest,frozen=[json.loads(path.read_text()) for path in paths]
    if frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[1]) or frozen['source_manifest_sha256']!=sha(paths[2]) or manifest['protocol_sha256']!=sha(paths[0]) or manifest['selection_sha256']!=sha(paths[1]):raise ValueError('Frozen proportional identity changed')
    if len(frozen['logical_conditions'])!=128:raise ValueError('Frozen matrix count changed')
    expected={'cpus':4,'memory_gb':4,'place':'free:shared','queue':'mendels_q','threads_per_lammps':1,'walltime':'00:30:00','workers':4}
    if protocol['physics']['resources']!=expected:raise ValueError('PBS resource declaration changed')
    snapshot=OUT/manifest['snapshot_root']
    if snapshot.resolve()!=(OUT/'code_snapshot').resolve():raise ValueError('Unexpected frozen source root')
    for item in manifest['files']:
        if sha(snapshot/item['path'])!=item['sha256']:raise ValueError(f'Frozen source changed {item["path"]}')
    for entry in list(protocol['common_inputs'].values())+list(protocol['dependencies'].values()):
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common/dependency changed')
    for n in protocol['networks'].values():
        for key in ('prior_protocol','prior_selection','prior_reference','prior_physical_results','prior_summary'):
            if sha(n[key]['path'])!=n[key]['sha256']:raise ValueError('Prior selection/input changed')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Original input changed')
        for item in [n['baseline'],*n['filtered_forward'].values(),*n.get('prior_reverse_reuse',{}).values()]:
            for entry in item['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError('Reused physical artifact changed')
    for design in frozen['designs']:
        if design['reused_prior']:
            for entry in design['reused_prior']['artifacts'].values():
                if sha(entry['path'])!=entry['sha256']:raise ValueError('Exact reused physical artifact changed')
        for kind in ('network','script'):
            path=Path(design[f'{kind}_path']);path=path if path.is_absolute() else OUT/path
            if sha(path)!=design[f'{kind}_sha256']:raise ValueError(f'Frozen design changed {design["design_id"]}/{kind}')
    pbs=snapshot/'proportional.pbs';ledger_path=OUT/'job_ledger.json'
    if ledger_path.exists() or (OUT/'runs').exists() or (OUT/'run_batch.json').exists():raise FileExistsError('Unfiltered physics already submitted or run')
    ledger={'status':'prepared','job_id':None,'host':'zeus','submission_attempts':[],'protocol_sha256':sha(paths[0]),'selection_sha256':sha(paths[1]),'source_manifest_sha256':sha(paths[2]),'frozen_designs_sha256':sha(paths[3]),'pbs_sha256':sha(pbs),'runner_sha256':sha(snapshot/'run.py'),'resources':protocol['physics']['resources']}
    dump(ledger_path,ledger)
    try:job=submit_qsub([str(pbs)],host='zeus')
    except subprocess.CalledProcessError as error:
        ledger['submission_attempts'].append({'host':'zeus','status':'failed','exit_code':error.returncode,'stderr':error.stderr});dump(ledger_path,ledger);raise
    ledger['submission_attempts'].append({'host':'zeus','status':'accepted','job_id':job});ledger.update(status='submitted',job_id=job);dump(ledger_path,ledger);print(job,flush=True)
if __name__=='__main__':main()
