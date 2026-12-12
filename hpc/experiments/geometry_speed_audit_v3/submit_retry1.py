"""Freeze benchmark sources and submit one shared PBS audit via normal Zeus."""
from __future__ import annotations
import hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/geometry_speed_audit_v3'
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

def snapshot():
    target=OUT/'source_snapshot_retry1'
    if not target.exists():
        target.mkdir(parents=True)
        files=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[CODE/'protocol_retry1.json',CODE/'cache_proof.md',ROOT/'hpc/submission.py']
        for name in ('ae40_matched_inter_exhaust_v1','ae40_matched_inter_dose_v1','ae40_matched_inter_direction_v1',
                     'ae40_matched_inter_direction_expand30_v1','mini_temperature200_ae40_node_geometry_fixed_boundary_v2',
                     'mini_temperature200_ae40_node_geometry_larger','mini_temperature200_ae40_node_geometry',
                     'mini_temperature200_ae40_node_joint10','mini_temperature200_ae40_node_fixedk40',
                     'mini_temperature200_frames500','geometry_speed_audit_v2'):
            files.extend((ROOT/'hpc/experiments'/name).glob('*.py'))
        files.extend((ROOT/'src/lss').rglob('*.py'))
        hashes={}
        for source in sorted(set(files)):
            relative=source.relative_to(ROOT);saved=target/relative
            saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,saved)
            hashes[str(relative)]=sha(source)
        dump(target/'hashes.json',hashes)
    hashes=json.loads((target/'hashes.json').read_text())
    for relative,expected in hashes.items():
        if sha(ROOT/relative)!=expected or sha(target/relative)!=expected:raise ValueError(f'Frozen source changed: {relative}')
    return sha(target/'hashes.json')

def main():
    protocol=json.loads((CODE/'protocol_retry1.json').read_text())
    if protocol['study']!='geometry_speed_audit_v3_retry1' or protocol['ids']!=[85,107,115]:raise ValueError('Protocol changed')
    frozen_hash=snapshot();ledger=OUT/'job_ledger_retry1.json'
    if ledger.exists():
        state=json.loads(ledger.read_text())
        if state['protocol_sha256']!=sha(CODE/'protocol_retry1.json') or state['source_snapshot_sha256']!=frozen_hash:
            raise ValueError('Submission ledger mismatch')
        if state['status']!='prepared':raise RuntimeError('Prior submission attempt exists; reconcile scheduler before retrying')
    else:
        state={'study':protocol['study'],'protocol_sha256':sha(CODE/'protocol_retry1.json'),
               'source_snapshot_sha256':frozen_hash,'status':'prepared','created_at_unix':time.time()}
        dump(ledger,state)
    state['status']='attempting';dump(ledger,state)
    try:
        job=submit_qsub(['-N','geometry_speed_audit_v3r1',str(CODE/'benchmark_retry1.pbs')],host='zeus',timeout=120)
    except Exception as error:
        state.update(status='ambiguous_after_attempt',error=f'{type(error).__name__}: {error}');dump(ledger,state)
        raise
    state.update(status='submitted',job_id=job);dump(ledger,state)
    print(job,flush=True)

if __name__=='__main__':main()
