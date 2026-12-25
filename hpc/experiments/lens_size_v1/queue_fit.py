"""Submit serial fits through the shared PC launcher when the GPU becomes available."""
import hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path

root=Path(__file__).resolve().parents[3]
jobs=root/'notebooks/results/remote_jobs'
name='lens_size_fit_v1'
dest=root/'notebooks/results/lens_size_v1'
script=Path(__file__).with_name('train.py')
digest=hashlib.sha256(script.read_bytes()).hexdigest()
env=os.environ.copy()
env.pop('CUDA_VISIBLE_DEVICES',None)
record=dict(host=platform.node(),python=sys.executable,pid=os.getpid(),started=time.time(),
            train_sha256=digest,queue_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(dest/'fit_queue.json').write_text(json.dumps(record,indent=2)+'\n')
print(time.ctime(),'waiting for free GPU',digest,flush=True)
while True:
    assert hashlib.sha256(script.read_bytes()).hexdigest()==digest
    names=subprocess.check_output(['nvidia-smi','--query-compute-apps=process_name','--format=csv,noheader'],text=True,env=env)
    if 'python' in names.lower() or (jobs/'.gpu.lock').exists():
        time.sleep(45)
        continue
    q=subprocess.run(['./tools/remote.py','submit','--name',name,'--gpu','--cpu-threads','3','--',
                      '-m','hpc.experiments.lens_size_v1.train'],cwd=root,env=env,capture_output=True,text=True)
    if q.returncode==0:
        print(time.ctime(),q.stdout,flush=True)
        break
    if 'Python GPU process is already running' not in q.stderr and '.gpu.lock' not in q.stderr:
        raise RuntimeError(q.stderr)
    time.sleep(45)
