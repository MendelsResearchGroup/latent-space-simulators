#!/usr/bin/env python3
"""Freeze corrected training/evaluation snapshot after the pre-fit config failure."""
from __future__ import annotations
import hashlib,json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators');HERE=ROOT/'hpc/experiments/mini_temperature200_decorrelation';OUT=ROOT/'notebooks/results/mini_temperature200_decorrelation';CODE=OUT/'code_v2'
sys.path.insert(0,str(ROOT/'hpc'));from submission import submit_qsub
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def schedule():
 rng=np.random.default_rng(123);epochs=[]
 for epoch in range(12):
  order=rng.permutation(40).tolist();b=[]
  for start in range(0,40,4):b.append({'trajectory_indices':order[start:start+4],'nonzero_frames':[rng.choice(np.arange(1,200),8,replace=False).tolist() for _ in range(4)]})
  epochs.append({'epoch':epoch+1,'batches':b})
 return {'seed':123,'epochs':epochs,'validation_frames':np.linspace(0,199,20,dtype=int).tolist()}
def main():
 if CODE.exists():raise RuntimeError(f'immutable snapshot exists: {CODE}')
 CODE.mkdir();shutil.copytree(ROOT/'src/lss',CODE/'src/lss',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for name in ('protocol.json','train.py','evaluate.py','fit.pbs','evaluate.pbs','resubmit_v2.py'):shutil.copy2(HERE/name,CODE/name)
 (CODE/'frame_schedule.json').write_text(json.dumps(schedule(),indent=2,sort_keys=True)+'\n')
 files={str(p.relative_to(CODE)):sha(p) for p in sorted(CODE.rglob('*')) if p.is_file()};(CODE/'manifest.json').write_text(json.dumps({'files':files},indent=2,sort_keys=True)+'\n')
 env=dict(os.environ,LSS_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS='1',PYTHONPATH=f'{CODE}:{CODE/"src"}:/rg/mendels_prj/alexander.z/MetaForge/src',MPLCONFIGDIR='/tmp/decor-v2-submit')
 py='/rg/mendels_prj/alexander.z/DL-course-project/.venv/bin/python';subprocess.run([py,str(CODE/'train.py'),'--penalty-guard'],check=True,env=env)
 jobs={}
 for arm in ('control','decorrelated'):
  fit=submit_qsub(['-N',f'm2dec2_{arm[:6]}','-v',f'LSS_CODE_ROOT={CODE},LSS_ARM={arm}',str(CODE/'fit.pbs')],host='zeus')
  ev=submit_qsub(['-N',f'm2dec2v_{arm[:6]}','-W',f'depend=afterok:{fit}','-v',f'LSS_CODE_ROOT={CODE},LSS_ARM={arm}',str(CODE/'evaluate.pbs')],host='zeus');jobs[arm]={'fit':fit,'evaluation':ev}
 ledger=json.loads((OUT/'job_ledger.json').read_text());ledger['retry_v2']={'reason':'code_v1 terminal pre-fit KeyError: nested AE config was not expanded before direct AE loader','snapshot':str(CODE.relative_to(ROOT)),'manifest_sha256':sha(CODE/'manifest.json'),'jobs':jobs,'submitted_at':datetime.now(timezone.utc).isoformat()};(OUT/'job_ledger.json').write_text(json.dumps(ledger,indent=2,sort_keys=True)+'\n');print(json.dumps(jobs,indent=2))
if __name__=='__main__':main()
