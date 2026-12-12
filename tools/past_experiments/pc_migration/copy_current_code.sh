#!/usr/bin/env bash
set -euo pipefail
export SSH_AUTH_SOCK="$HOME/.ssh/cpu-server-agent.sock"
project=/rg/mendels_prj/alexander.z/latent-space-simulators
export RSYNC_RSH="ssh -i $HOME/.ssh/id_ed25519_cpu_server -o BatchMode=yes -o ConnectTimeout=15"
trap 'code=$?; printf "%s\n" "$code" > "$project/tools/migration/copy_current_code.exit"' EXIT
rsync -a --no-owner --no-group --partial --stats \
 --exclude='/data' --exclude='/notebooks/results' --exclude='/hpc/runs' \
 --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
 --exclude='.aws' --exclude='.codex' --exclude='.ssh' --exclude='.env' \
 --exclude='.env.*' --exclude='*.sock' --exclude='.git/config' \
 --exclude='*.o[0-9]*' --exclude='*.e[0-9]*' \
 --exclude='/tools/migration/*.log' --exclude='/tools/migration/*.exit' \
 "$project/" alexz@132.68.141.139:/home/alexz/latent-space-simulators/
