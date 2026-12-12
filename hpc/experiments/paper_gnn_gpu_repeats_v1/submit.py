"""Freeze GPU-repeat sources and submit audit plus four guarded fits."""
from __future__ import annotations
import argparse,hashlib,json,re,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/paper_gnn_gpu_repeats_v1'
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
JOB=re.compile(r'\d+(?:\[\d*\])?\.[\w.-]+')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def verify_pins(protocol):
    old=ROOT/'notebooks/results/paper_matched_gnn60_v1'
    for key,path in (('old_code_manifest_sha256',old/'code_v1/manifest.json'),
                     ('old_cache_receipt_sha256',old/'cache/receipt.json'),
                     ('old_gnn_run_sha256',old/'code_v1/run.py'),
                     ('stability_protocol_sha256',ROOT/'hpc/experiments/paper_gnn_stability_v1/protocol.json')):
        if sha(path)!=protocol[key]:raise ValueError(f'Pinned input changed: {key}')
    for name,expected in protocol['old_cache_files_sha256'].items():
        if sha(old/'cache'/f'{name}.pt')!=expected:raise ValueError(f'Cache changed: {name}')
    if len(protocol['configs'])!=2 or protocol['repeat_seeds']!=[456,786]:
        raise ValueError('GPU repeat matrix changed')

def snapshot():
    target=OUT/'source_snapshot'
    files=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[CODE/'protocol.json',ROOT/'hpc/submission.py']
    files.extend(ROOT/'src/lss/dynamics'/name for name in
                 ('gnn_tuning.py','latent_influence_gnn.py','paper_matched_gnn.py','experiment.py'))
    if not target.exists():
        target.mkdir(parents=True)
        hashes={}
        for source in sorted(set(files)):
            relative=source.relative_to(ROOT);saved=target/relative
            saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,saved)
            hashes[str(relative)]=sha(source)
        dump(target/'hashes.json',hashes)
    hashes=json.loads((target/'hashes.json').read_text())
    if set(hashes)!={str(path.relative_to(ROOT)) for path in files}:
        raise ValueError('Frozen file set differs')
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
    mode.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    protocol=json.loads((CODE/'protocol.json').read_text())
    verify_pins(protocol)
    frozen=snapshot();print('source_snapshot_hashes_sha256',frozen,flush=True)
    if args.snapshot_only:return
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text()) if ledger.exists() else {'study':protocol['study'],
        'protocol_sha256':sha(CODE/'protocol.json'),'source_snapshot_hashes_sha256':frozen,
        'attempts':[],'jobs':{}}
    if state['study']!=protocol['study'] or state['protocol_sha256']!=sha(CODE/'protocol.json') or \
       state['source_snapshot_hashes_sha256']!=frozen:
        raise ValueError('Submission receipt mismatch')
    dump(ledger,state)
    audit=submit(state,'audit','gnn_gpu_audit',[str(CODE/'audit.pbs')])
    for config in protocol['config_order']:
        for seed in protocol['repeat_seeds']:
            key=f'{config}_s{seed}'
            submit(state,key,'gnn_gpu_'+('h16' if config.startswith('h16') else 'h8n'),
                   ['-W',f'depend=afterok:{audit}','-v',f'CONFIG={config},SEED={seed}',str(CODE/'fit.pbs')])

if __name__=='__main__':main()
