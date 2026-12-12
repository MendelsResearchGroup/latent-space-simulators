#!/usr/bin/env bash
set -euo pipefail
root=/home/alexz/latent-space-simulators
python_bin=/home/alexz/miniconda3/envs/modular-network-simulator/bin/python
parent="$root/notebooks/results/paper_gnn_5090_repeats_v1"
speed_failure="$root/notebooks/results/paper_inference_speed_5090_v1/benchmark_direct_restart.log"
out="$root/notebooks/results/paper_five_seed_extension/gnn"
mkdir -p "$out/logs"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
export LSS_PROJECT_ROOT="$root"
export PYTHONPATH="$root:$root/src:$root/notebooks/results/paper_matched_gnn60_v1/code_v1/dependencies/src:${PYTHONPATH:-}"
cd "$root"

deadline=$((SECONDS+172800))
while (( SECONDS < deadline )); do
    if [[ -f "$parent/worker_logs/status.txt" ]] && grep -q '^failed ' "$parent/worker_logs/status.txt"; then
        printf 'blocked: parent repeat worker failed\n' >> "$out/logs/status.txt"
        exit 2
    fi
    ready=1
    for tag in h16_clean_w64_d4_lr3e4_s456 h8_noise_f01_w64_d4_lr3e4_s456 \
               h16_clean_w64_d4_lr3e4_s786 h8_noise_f01_w64_d4_lr3e4_s786; do
        if [[ ! -f "$parent/worker_logs/status.txt" ]] || ! grep -q "^completed $tag " "$parent/worker_logs/status.txt"; then
            ready=0
        fi
    done
    if (( ready )); then
        if ! pgrep -af 'python.*paper_gnn_5090_repeats_v1.run' >/dev/null && \
           ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; then
            break
        fi
    fi
    sleep 300
done
if (( SECONDS >= deadline )); then
    printf 'blocked: parent fits/speed benchmark/GPU idle timed out\n' >> "$out/logs/status.txt"
    exit 3
fi

"$python_bin" - <<'PY'
import json,os,time
from pathlib import Path
from hpc.experiments.paper_gnn_5090_repeats_v1 import run
root=Path('/home/alexz/latent-space-simulators')
out=root/'notebooks/results/paper_five_seed_extension/gnn'
protocol=root/'hpc/experiments/paper_five_seed_extension/gnn_protocol.json'
p=json.loads(protocol.read_text())
if run.sha(run.CODE/'protocol.json')!=p['parent_protocol_sha256']:
    raise ValueError('Parent protocol hash changed')
run.verify_inputs()
for name in ('audit.json','microbatch_audit.json'):
    audit=json.loads((run.OUT/name).read_text())
    if audit['status']!='passed' or audit['protocol_sha256']!=p['parent_protocol_sha256']:
        raise ValueError(f'Parent {name} failed or changed')
for config in p['configs']:
    for seed in (456,786):
        folder=run.OUT/f'{config}_s{seed}'
        frozen=json.loads((folder/'selected_frozen.json').read_text())
        if frozen['status']!='frozen_before_transfer' or run.sha(folder/'best_response.pt')!=frozen['selected_checkpoint_sha256']:
            raise ValueError(f'Parent fit missing: {config}/{seed}')
speed_failure=root/'notebooks/results/paper_inference_speed_5090_v1/benchmark_direct_restart.log'
if 'Archived GPU/CPU strain path parity failed' not in speed_failure.read_text():
    raise ValueError('Expected recorded timing parity failure missing')
receipt={'status':'started','worker_pid':os.getppid(),'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
         'protocol_sha256':run.sha(protocol),'parent_protocol_sha256':p['parent_protocol_sha256'],
         'parent_source_hashes_sha256':run.sha(run.OUT/'source_hashes.json'),
         'transfer_runner_sha256':run.sha(root/'hpc/experiments/paper_five_seed_extension/gnn_evaluate_transfer.py'),
         'timing_benchmark_status':'failed_archived_path_parity_not_used_for_training',
         'timing_failure_sha256':run.sha(speed_failure),
         'order':[[config,seed] for seed in p['additional_seeds'] for config in p['configs']]}
run.dump(out/'start_receipt.json',receipt)
PY

for item in h16_clean_w64_d4_lr3e4:1024 h8_noise_f01_w64_d4_lr3e4:1024 \
            h16_clean_w64_d4_lr3e4:2048 h8_noise_f01_w64_d4_lr3e4:2048; do
    config="${item%:*}"
    seed="${item#*:}"
    tag="${config}_s${seed}"
    printf 'running %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
    if "$python_bin" -u -c 'import sys; from hpc.experiments.paper_gnn_5090_repeats_v1.run import fit; fit(sys.argv[1],int(sys.argv[2]))' "$config" "$seed" \
         > "$out/logs/$tag.log" 2>&1; then
        printf 'completed %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
    else
        code=$?
        printf 'failed %s exit=%s %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        exit "$code"
    fi
done

for item in h16_clean_w64_d4_lr3e4:1024 h8_noise_f01_w64_d4_lr3e4:1024 \
            h16_clean_w64_d4_lr3e4:2048 h8_noise_f01_w64_d4_lr3e4:2048; do
    config="${item%:*}"
    seed="${item#*:}"
    tag="${config}_s${seed}"
    printf 'evaluating %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
    if "$python_bin" -u -m hpc.experiments.paper_five_seed_extension.gnn_evaluate_transfer \
         --config "$config" --seed "$seed" > "$out/logs/transfer_$tag.log" 2>&1; then
        printf 'evaluated %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
    else
        code=$?
        printf 'evaluation_failed %s exit=%s %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        exit "$code"
    fi
done
