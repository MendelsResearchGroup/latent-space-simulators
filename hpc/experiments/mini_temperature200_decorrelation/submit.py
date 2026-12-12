#!/usr/bin/env python3
"""Freeze, guard-test, and submit the bounded matched decorrelation pilot."""
from __future__ import annotations
import hashlib, json, os, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path("/rg/mendels_prj/alexander.z/latent-space-simulators"); HERE=ROOT/"hpc/experiments/mini_temperature200_decorrelation"; OUT=ROOT/"notebooks/results/mini_temperature200_decorrelation"; CODE=OUT/"code_v1"
sys.path.insert(0,str(ROOT/"hpc")); from submission import submit_qsub
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def schedule():
 rng=np.random.default_rng(123); epochs=[]
 for epoch in range(12):
  order=rng.permutation(40).tolist(); batches=[]
  for start in range(0,40,4): batches.append({"trajectory_indices":order[start:start+4],"nonzero_frames":[rng.choice(np.arange(1,200),size=8,replace=False).tolist() for _ in range(4)]})
  epochs.append({"epoch":epoch+1,"batches":batches})
 return {"seed":123,"epochs":epochs,"validation_frames":np.linspace(0,199,20,dtype=int).tolist()}
def main():
 if CODE.exists(): raise RuntimeError(f"immutable snapshot exists: {CODE}")
 CODE.mkdir(parents=True); shutil.copytree(ROOT/"src/lss",CODE/"src/lss",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
 for name in ("protocol.json","train.py","evaluate.py","fit.pbs","evaluate.pbs","submit.py"): shutil.copy2(HERE/name,CODE/name)
 (CODE/"frame_schedule.json").write_text(json.dumps(schedule(),indent=2,sort_keys=True)+"\n")
 manifest={str(p.relative_to(CODE)):sha(p) for p in sorted(CODE.rglob("*")) if p.is_file()}; (CODE/"manifest.json").write_text(json.dumps({"files":manifest},indent=2,sort_keys=True)+"\n")
 env=dict(os.environ,LSS_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="1",PYTHONPATH=f"{CODE}:{CODE/'src'}:/rg/mendels_prj/alexander.z/MetaForge/src")
 import subprocess; subprocess.run(["/rg/mendels_prj/alexander.z/DL-course-project/.venv/bin/python",str(CODE/"train.py"),"--penalty-guard"],check=True,env=env)
 jobs={}
 for arm in ("control","decorrelated"):
  jobs[arm]={"fit":submit_qsub(["-N",f"m2dec_{arm[:6]}","-v",f"LSS_CODE_ROOT={CODE},LSS_ARM={arm}",str(CODE/"fit.pbs")],host="zeus")}
  jobs[arm]["evaluation"]=submit_qsub(["-N",f"m2decv_{arm[:6]}","-W",f"depend=afterok:{jobs[arm]['fit']}","-v",f"LSS_CODE_ROOT={CODE},LSS_ARM={arm}",str(CODE/"evaluate.pbs")],host="zeus")
 ledger={"status":"submitted","submitted_at":datetime.now(timezone.utc).isoformat(),"study":"mini_temperature200_decorrelation","snapshot":str(CODE.relative_to(ROOT)),"code_manifest_sha256":sha(CODE/"manifest.json"),"protocol_sha256":sha(CODE/"protocol.json"),"schedule_sha256":sha(CODE/"frame_schedule.json"),"pretrained_checkpoint":"notebooks/results/mini_temperature200_frames500/joint_low/ae.pt","pretrained_sha256":sha(ROOT/"notebooks/results/mini_temperature200_frames500/joint_low/ae.pt"),"split":{"train":[0,19],"validation":[20,39],"evaluation":[40,119]},"resources":{"queue":"mendels_q","placement":"place=free:shared","ncpus":8,"memory":"16gb"},"jobs":jobs}
 (OUT/"job_ledger.json").write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n"); print(json.dumps(ledger,indent=2,sort_keys=True))
if __name__=="__main__":main()
