#!/usr/bin/env python3
"""Freeze replacement evaluator only; fitting snapshots and jobs remain untouched."""
from __future__ import annotations
import hashlib,json,shutil,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators'); HERE=ROOT/'hpc/experiments/mini_temperature200_decorrelation'; OUT=ROOT/'notebooks/results/mini_temperature200_decorrelation'; CODE=OUT/'eval_v2'
sys.path.insert(0,str(ROOT/'hpc')); from submission import submit_qsub
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 if CODE.exists():raise RuntimeError(f'immutable snapshot exists: {CODE}')
 CODE.mkdir();shutil.copytree(ROOT/'src/lss',CODE/'src/lss',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for name in ('evaluate.py','evaluate.pbs','protocol.json','resubmit_eval_v2.py'):shutil.copy2(HERE/name,CODE/name)
 files={str(p.relative_to(CODE)):sha(p) for p in sorted(CODE.rglob('*')) if p.is_file()};(CODE/'manifest.json').write_text(json.dumps({'files':files},indent=2,sort_keys=True)+'\n')
 ledger=json.loads((OUT/'job_ledger.json').read_text()); replacements={}
 for arm in ('control','decorrelated'):
  replacements[arm]=submit_qsub(['-N',f'm2decv2_{arm[:6]}','-v',f'LSS_CODE_ROOT={CODE},LSS_ARM={arm}',str(CODE/'evaluate.pbs')],host='zeus')
 ledger['evaluation_v2']={'snapshot':str(CODE.relative_to(ROOT)),'manifest_sha256':sha(CODE/'manifest.json'),'prior_evaluations_finished_before_cancellation':{'control':'4699363.zeus-master','decorrelated':'4699365.zeus-master'},'postfit_latent_export_jobs':replacements,'submitted_at':datetime.now(timezone.utc).isoformat()}
 (OUT/'job_ledger.json').write_text(json.dumps(ledger,indent=2,sort_keys=True)+'\n');print(json.dumps(replacements,indent=2))
if __name__=='__main__':main()
