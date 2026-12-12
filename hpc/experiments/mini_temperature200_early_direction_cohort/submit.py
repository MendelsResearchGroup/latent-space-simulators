"""Submit the frozen thirty-condition direct direction study through normal zeus."""
from __future__ import annotations
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
OUT=ROOT/'notebooks/results/mini_temperature200_early_direction_cohort'

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main():
    paths=[OUT/name for name in ('protocol.json','selection.json','frozen_designs.json','source_manifest.json')]
    protocol,selection,frozen,manifest=[json.loads(path.read_text()) for path in paths]
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or protocol['physics']['unique_conditions_total']!=30 or len(protocol['new_networks'])!=6 or frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(paths[0]) or frozen['selection_sha256']!=sha(paths[1]) or frozen['source_manifest_sha256']!=sha(paths[3]) or manifest['protocol_sha256']!=sha(paths[0]) or manifest['selection_sha256']!=sha(paths[1]):raise ValueError('Direct study freeze changed')
    expected={'cpus':4,'memory_gb':4,'place':'free:shared','queue':'mendels_q','threads_per_lammps':1,'walltime':'00:30:00','workers':4}
    if protocol['resources']!=expected:raise ValueError('PBS resource declaration changed')
    snapshot=OUT/manifest['snapshot_root']
    if snapshot.resolve()!=(OUT/'code_snapshot').resolve():raise ValueError('Unexpected frozen source root')
    for row in manifest['files']:
        if sha(snapshot/row['path'])!=row['sha256']:raise ValueError(f'Frozen source changed {row["path"]}')
    for entry in protocol['common_inputs'].values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Common input changed')
    if sha(protocol['cohort_selection']['path'])!=protocol['cohort_selection']['sha256']:
        raise ValueError('Predeclared cohort selection changed')
    prior=Path(protocol['reuse']['prior_study_root'])
    for name,value in protocol['reuse']['sha256'].items():
        if sha(prior/name)!=value:raise ValueError(f'Frozen previous result changed: {name}')
    for item in protocol['reuse']['artifacts']:
        if sha(prior/item['path'])!=item['sha256']:raise ValueError(f'Frozen previous design artifact changed: {item["path"]}')
    designs=frozen['designs']
    if len(designs)!=30 or len(set(d['design_id'] for d in designs))!=30:raise ValueError('Direct design count changed')
    for key,n in protocol['new_networks'].items():
        group=[d for d in designs if d['network_key']==key]
        if len(group)!=5 or sum(d['arm']=='baseline' for d in group)!=1:raise ValueError(f'Direct condition matrix changed {key}')
        for entry in n['inputs'].values():
            if sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared original changed {key}')
        for d in group:
            if d['network_sha256']!=n['inputs']['original_network']['sha256']:raise ValueError('Network input changed')
            for kind in ('network','script'):
                if sha(OUT/d[f'{kind}_path'])!=d[f'{kind}_sha256']:raise ValueError(f'Frozen design changed {d["design_id"]}/{kind}')
    pbs=snapshot/'direct_path.pbs';ledger_path=OUT/'job_ledger.json'
    if ledger_path.exists() or (OUT/'runs').exists() or (OUT/'run_batch.json').exists():raise FileExistsError('Direct study already submitted or run')
    ledger={'status':'prepared','job_id':None,'host':'zeus','submission_attempts':[],'protocol_sha256':sha(paths[0]),'selection_sha256':sha(paths[1]),'frozen_designs_sha256':sha(paths[2]),'source_manifest_sha256':sha(paths[3]),'pbs_sha256':sha(pbs),'runner_sha256':sha(snapshot/'run.py'),'collector_sha256':sha(snapshot/'collect.py'),'resources':protocol['resources']}
    dump(ledger_path,ledger)
    try:job=submit_qsub([str(pbs)],host='zeus')
    except subprocess.CalledProcessError as error:
        ledger['submission_attempts'].append({'host':'zeus','status':'failed','exit_code':error.returncode,'stderr':error.stderr});dump(ledger_path,ledger);raise
    ledger['submission_attempts'].append({'host':'zeus','status':'accepted','job_id':job});ledger.update(status='submitted',job_id=job);dump(ledger_path,ledger);print(job,flush=True)
if __name__=='__main__':main()
