#!/usr/bin/env bash
set -euo pipefail
export SSH_AUTH_SOCK="$HOME/.ssh/cpu-server-agent.sock"
project=/rg/mendels_prj/alexander.z/latent-space-simulators
export RSYNC_RSH="ssh -i $HOME/.ssh/id_ed25519_cpu_server -o BatchMode=yes -o ConnectTimeout=15"
trap 'code=$?; printf "%s\n" "$code" > "$project/tools/migration/copy_cpu_dependencies.exit"' EXIT
ssh -i "$HOME/.ssh/id_ed25519_cpu_server" -o BatchMode=yes alexz@132.68.141.139 'mkdir -p ~/lss-dependencies/MetaForge ~/lss-dependencies/DL-course-project/.runtime ~/lss-data/mini_temperature_200_1500frames_max2K'
rsync -a --no-owner --no-group --exclude=__pycache__ /rg/mendels_prj/alexander.z/MetaForge/src /rg/mendels_prj/alexander.z/MetaForge/pyproject.toml alexz@132.68.141.139:/home/alexz/lss-dependencies/MetaForge/
rsync -a --no-owner --no-group --exclude=__pycache__ /rg/mendels_prj/alexander.z/DL-course-project/src /rg/mendels_prj/alexander.z/DL-course-project/pyproject.toml alexz@132.68.141.139:/home/alexz/lss-dependencies/DL-course-project/
rsync -a --no-owner --no-group --exclude=__pycache__ /rg/mendels_prj/alexander.z/DL-course-project/.venv/lib/python3.10/site-packages/graph_utils alexz@132.68.141.139:/home/alexz/lss-dependencies/
rsync -a --no-owner --no-group /rg/mendels_prj/alexander.z/DL-course-project/.runtime/lammps /rg/mendels_prj/alexander.z/DL-course-project/.runtime/lammps-2023 /rg/mendels_prj/alexander.z/DL-course-project/.runtime/mpi alexz@132.68.141.139:/home/alexz/lss-dependencies/DL-course-project/.runtime/
rsync -a --no-owner --no-group --partial --stats /home/alexander.z/data/mini_temperature_200_1500frames_max2K/mixed alexz@132.68.141.139:/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/
