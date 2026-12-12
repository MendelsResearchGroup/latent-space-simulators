"""Start the sequential RTX 5090 repeat worker once."""
from __future__ import annotations
import json,subprocess
from pathlib import Path

ROOT=Path('/home/alexz/latent-space-simulators')
OUT=ROOT/'notebooks/results/paper_gnn_5090_repeats_v1'
OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'launch_receipt.json').exists():
    raise FileExistsError('Repeat worker already launched')
logs=OUT/'worker_logs'
logs.mkdir(exist_ok=True)
with (logs/'controller.log').open('ab') as stream:
    process=subprocess.Popen(['bash',str(ROOT/'hpc/experiments/paper_gnn_5090_repeats_v1/worker.sh')],
                             cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                             start_new_session=True)
print(json.dumps({'worker_pid':process.pid,'controller_log':str(logs/'controller.log')}),flush=True)
