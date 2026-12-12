#!/usr/bin/env bash
set -euo pipefail

root=/home/alexz/latent-space-simulators
python_bin=/home/alexz/miniconda3/envs/modular-network-simulator/bin/python
study=paper_gnn_cpu_server_repeats_v1
config_a="$1"
config_b="$2"
seed="$3"
out="$root/notebooks/results/$study"
mkdir -p "$out/worker_logs"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=6
export PYTHONUNBUFFERED=1
cd "$root"
for config in "$config_a" "$config_b"; do
    tag="${config}_s${seed}"
    printf 'running %s at %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/worker_logs/${seed}.status"
    if "$python_bin" -m hpc.experiments.paper_gnn_cpu_server_repeats_v1.run \
        --config "$config" --seed "$seed" \
        > "$out/worker_logs/${tag}.log" 2>&1; then
        printf 'completed %s at %s\n' "$tag" "$(date -u +%FT%TZ)" >> "$out/worker_logs/${seed}.status"
    else
        code=$?
        printf 'failed %s exit=%s at %s\n' "$tag" "$code" "$(date -u +%FT%TZ)" >> "$out/worker_logs/${seed}.status"
        exit "$code"
    fi
done
