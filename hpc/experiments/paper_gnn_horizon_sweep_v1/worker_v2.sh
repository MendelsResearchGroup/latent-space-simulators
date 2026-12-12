#!/usr/bin/env bash
set -euo pipefail
root=/home/alexz/latent-space-simulators
python_bin=/home/alexz/miniconda3/envs/modular-network-simulator/bin/python
extension="$root/notebooks/results/paper_five_seed_extension/gnn"
out="$root/notebooks/results/paper_gnn_horizon_sweep_v1"
mkdir -p "$out/logs"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
export LSS_PROJECT_ROOT="$root"
export PYTHONPATH="$root:$root/src:$root/notebooks/results/paper_matched_gnn60_v1/code_v1/dependencies/src:${PYTHONPATH:-}"
cd "$root"
cp "$root/hpc/experiments/paper_gnn_horizon_sweep_v1/source_hashes.json" "$out/source_hashes.json"

deadline=$((SECONDS+259200))
while (( SECONDS < deadline )); do
    if [[ -f "$extension/logs/status.txt" ]] && grep -Eq '^(failed|evaluation_failed) ' "$extension/logs/status.txt"; then
        printf 'blocked: GNN five-seed extension failed\n' >> "$out/logs/status.txt"
        exit 2
    fi
    ready=1
    for tag in h16_clean_w64_d4_lr3e4_s1024 h8_noise_f01_w64_d4_lr3e4_s1024 \
               h16_clean_w64_d4_lr3e4_s2048 h8_noise_f01_w64_d4_lr3e4_s2048; do
        if [[ ! -f "$extension/logs/status.txt" ]] || ! grep -q "^evaluated $tag " "$extension/logs/status.txt"; then
            ready=0
        fi
    done
    if (( ready )) && ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; then
        break
    fi
    sleep 300
done
if (( SECONDS >= deadline )); then
    printf 'blocked: prior extension completion/GPU idle timed out\n' >> "$out/logs/status.txt"
    exit 3
fi

"$python_bin" - <<'PY'
import json,os,time
from pathlib import Path
from hpc.experiments.paper_gnn_horizon_sweep_v1.run import configure,CODE,OUT,PROTOCOL
runner=configure()
runner.verify_inputs()
for config in PROTOCOL['new_configs']:
    for seed in PROTOCOL['seeds']:
        folder=OUT/f'{config}_s{seed}'
        if folder.exists():
            raise FileExistsError(f'Unexpected preexisting fit: {folder}')
receipt={'status':'started','worker_pid':os.getppid(),
         'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
         'protocol_sha256':runner.sha(CODE/'protocol.json'),
         'source_hashes_sha256':runner.sha(OUT/'source_hashes.json'),
         'parent_protocol_sha256':PROTOCOL['parent_protocol_sha256'],
         'extension_status_sha256':runner.sha(OUT.parent/'paper_five_seed_extension/gnn/logs/status.txt'),
         'order':[[config,seed] for seed in PROTOCOL['seeds'] for config in PROTOCOL['new_configs']]}
runner.dump(OUT/'start_receipt.json',receipt)
PY

printf 'auditing microbatches %s\n' "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
"$python_bin" -u -m hpc.experiments.paper_gnn_horizon_sweep_v1.microbatch_audit > "$out/logs/microbatch_audit.log" 2>&1
printf 'audited microbatches %s\n' "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"

for seed in 123 456 786 1024 2048; do
    for config in h1_clean_w64_d4_lr3e4 h4_clean_w64_d4_lr3e4 h8_clean_w64_d4_lr3e4; do
        tag="${config}_s${seed}"
        printf 'running %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        if "$python_bin" -u -m hpc.experiments.paper_gnn_horizon_sweep_v1.run \
             --config "$config" --seed "$seed" > "$out/logs/$tag.log" 2>&1; then
            printf 'completed %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        else
            code=$?
            printf 'failed %s exit=%s %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
            exit "$code"
        fi
    done
done

for seed in 123 456 786 1024 2048; do
    for config in h1_clean_w64_d4_lr3e4 h4_clean_w64_d4_lr3e4 h8_clean_w64_d4_lr3e4; do
        tag="${config}_s${seed}"
        printf 'evaluating %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        if "$python_bin" -u -m hpc.experiments.paper_gnn_horizon_sweep_v1.evaluate_transfer \
             --config "$config" --seed "$seed" > "$out/logs/transfer_$tag.log" 2>&1; then
            printf 'evaluated %s %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
        else
            code=$?
            printf 'evaluation_failed %s exit=%s %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/logs/status.txt"
            exit "$code"
        fi
    done
done
