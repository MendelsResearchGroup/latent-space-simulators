#!/usr/bin/env bash
set -euo pipefail

root=/home/alexz/latent-space-simulators
python_bin=/home/alexz/miniconda3/envs/modular-network-simulator/bin/python
out="$root/notebooks/results/paper_gnn_5090_repeats_v1"
mkdir -p "$out/worker_logs"
export OMP_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=6
export PYTHONUNBUFFERED=1
cd "$root"

"$python_bin" - <<'PY'
import hashlib,json,os,platform,time
from pathlib import Path
import numpy,pandas,scipy,torch,torch_geometric
from hpc.experiments.paper_gnn_5090_repeats_v1 import run
run.verify_inputs()
out=run.OUT
audit=json.loads((out/'audit.json').read_text())
micro=json.loads((out/'microbatch_audit.json').read_text())
if audit['status']!='passed' or micro['status']!='passed':
    raise RuntimeError('GPU preflight audit failed')
if audit['protocol_sha256']!=run.sha(run.CODE/'protocol.json'):
    raise RuntimeError('GPU audit protocol hash changed')
if micro['protocol_sha256']!=run.sha(run.CODE/'protocol.json'):
    raise RuntimeError('Microbatch audit protocol hash changed')
order=[['h16_clean_w64_d4_lr3e4',456],['h8_noise_f01_w64_d4_lr3e4',456],
       ['h16_clean_w64_d4_lr3e4',786],['h8_noise_f01_w64_d4_lr3e4',786]]
receipt={'status':'launched','unix_time':time.time(),'host':platform.node(),'pid':os.getpid(),
         'order':order,'protocol_sha256':run.sha(run.CODE/'protocol.json'),
         'source_hashes_sha256':run.sha(out/'source_hashes.json'),
         'audit_sha256':run.sha(out/'audit.json'),
         'microbatch_audit_sha256':run.sha(out/'microbatch_audit.json'),
         'microbatch_by_config':micro['selected_microbatch'],
         'python_version':platform.python_version(),'torch':torch.__version__,
         'torch_geometric':torch_geometric.__version__,'numpy':numpy.__version__,
         'pandas':pandas.__version__,'scipy':scipy.__version__,
         'cuda_runtime':torch.version.cuda,'device':torch.cuda.get_device_name(0),
         'device_capability':torch.cuda.get_device_capability(0),
         'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES')}
run.dump(out/'launch_receipt.json',receipt)
PY

for item in \
    h16_clean_w64_d4_lr3e4:456 \
    h8_noise_f01_w64_d4_lr3e4:456 \
    h16_clean_w64_d4_lr3e4:786 \
    h8_noise_f01_w64_d4_lr3e4:786; do
    config="${item%:*}"
    seed="${item#*:}"
    tag="${config}_s${seed}"
    printf 'running %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/worker_logs/status.txt"
    if "$python_bin" -m hpc.experiments.paper_gnn_5090_repeats_v1.run \
        --config "$config" --seed "$seed" \
        > "$out/worker_logs/${tag}.log" 2>&1; then
        printf 'completed %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/worker_logs/status.txt"
    else
        code=$?
        printf 'failed %s exit=%s %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/worker_logs/status.txt"
        exit "$code"
    fi
done
