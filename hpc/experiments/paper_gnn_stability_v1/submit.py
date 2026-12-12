"""Freeze the isolated direct-GNN stability code and submit three screens."""
from __future__ import annotations
import argparse,hashlib,json,re,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/paper_gnn_stability_v1'
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
JOB=re.compile(r'\d+(?:\[\d*\])?\.[\w.-]+')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def snapshot():
    target=OUT/'source_snapshot'
    if not target.exists():
        target.mkdir(parents=True)
        files=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[CODE/'protocol.json',CODE/'REVIEW.md',ROOT/'hpc/submission.py']
        files.extend(ROOT/'src/lss/dynamics'/name for name in
                     ('gnn_tuning.py','latent_influence_gnn.py','paper_matched_gnn.py','experiment.py'))
        hashes={}
        for source in sorted(set(files)):
            relative=source.relative_to(ROOT);saved=target/relative
            saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,saved)
            hashes[str(relative)]=sha(source)
        dump(target/'hashes.json',hashes)
    hashes=json.loads((target/'hashes.json').read_text())
    for relative,expected in hashes.items():
        if sha(ROOT/relative)!=expected or sha(target/relative)!=expected:
            raise ValueError(f'Frozen source changed: {relative}')
    return sha(target/'hashes.json')

def submit(state,key,name,args):
    if key in state['jobs']:return state['jobs'][key]
    if any(item['key']==key for item in state['attempts']):
        raise RuntimeError(f'Ambiguous prior submission for {key}; reconcile queue first')
    item={'key':key,'name':name,'args':args,'started_at_unix':time.time(),'status':'attempting'}
    state['attempts'].append(item);dump(OUT/'job_ledger.json',state)
    try:job=submit_qsub(['-N',name,*args],host='zeus',timeout=120)
    except Exception as error:
        item.update(status='ambiguous_after_attempt',error=f'{type(error).__name__}: {error}')
        dump(OUT/'job_ledger.json',state);raise
    if not JOB.fullmatch(job):raise ValueError(f'Invalid job ID {job}')
    item.update(status='accepted',job_id=job);state['jobs'][key]=job
    dump(OUT/'job_ledger.json',state);print(key,job,flush=True)
    return job

def main():
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--snapshot-only',action='store_true')
    mode.add_argument('--screen',action='store_true')
    args=parser.parse_args()
    protocol=json.loads((CODE/'protocol.json').read_text())
    if protocol['study']!='paper_gnn_stability_v1' or len(protocol['configs'])!=3 or protocol['screen_seed']!=123:
        raise ValueError('Stability matrix changed')
    old=ROOT/'notebooks/results/paper_matched_gnn60_v1'
    for key,path in (('old_code_manifest_sha256',old/'code_v1/manifest.json'),
                     ('old_cache_receipt_sha256',old/'cache/receipt.json'),
                     ('old_gnn_run_sha256',old/'code_v1/run.py'),
                     ('baseline_seed123_selected_sha256',old/'gnn_s123/selected_frozen.json'),
                     ('baseline_seed456_selected_sha256',old/'gnn_s456/selected_frozen.json')):
        if sha(path)!=protocol[key]:raise ValueError(f'Pinned input changed: {key}')
    for name,expected in protocol['old_cache_files_sha256'].items():
        if sha(old/'cache'/f'{name}.pt')!=expected:raise ValueError(f'Cache changed: {name}')
    prior=ROOT/'notebooks/results/paper_gnn_tuning_v1'
    for key,path in (('prior_tuning_protocol_sha256',ROOT/'hpc/experiments/paper_gnn_tuning_v1/protocol.json'),
                     ('prior_tuning_snapshot_hashes_sha256',prior/'source_snapshot/hashes.json'),
                     ('prior_tuning_job_ledger_sha256',prior/'job_ledger.json'),
                     ('diagnostic_sha256',OUT/'diagnostic.json')):
        if sha(path)!=protocol[key]:raise ValueError(f'Pinned study input changed: {key}')
    frozen=snapshot();print('source_snapshot_hashes_sha256',frozen,flush=True)
    if args.snapshot_only:return
    review=json.loads((OUT/'primary_review.json').read_text())
    if review.get('status')!='approved' or review.get('protocol_sha256')!=sha(CODE/'protocol.json') or \
       review.get('source_snapshot_hashes_sha256')!=frozen:
        raise ValueError('Primary review receipt mismatch')
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text()) if ledger.exists() else {'study':protocol['study'],
        'protocol_sha256':sha(CODE/'protocol.json'),'source_snapshot_hashes_sha256':frozen,
        'primary_review_sha256':sha(OUT/'primary_review.json'),'attempts':[],'jobs':{}}
    if state['study']!=protocol['study'] or state['protocol_sha256']!=sha(CODE/'protocol.json') or \
       state['source_snapshot_hashes_sha256']!=frozen or state['primary_review_sha256']!=sha(OUT/'primary_review.json'):
        raise ValueError('Submission receipt mismatch')
    dump(ledger,state)
    check=submit(state,'preflight','gnn_stab_check',[str(CODE/'preflight.pbs')])
    for config_id in protocol['config_order']:
        submit(state,f'screen_{config_id}','gnn_'+config_id[:10],
            ['-W',f'depend=afterok:{check}','-v',f'CONFIG={config_id},SEED=123',str(CODE/'fit.pbs')])

if __name__=='__main__':main()
