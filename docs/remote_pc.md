# Remote PC workflow

Run commands from the shared project checkout with `./tools/remote.py`. The CLI
executes directly when invoked inside the configured PC checkout with its
configured Python environment present; `status`, `exec`, `submit`, and `logs`
then require no SSH connection. `push` and `pull` require a separate source host.
For launches from another host, the CLI
uses the unlocked SSH agent on normal `zeus` and the key named in
[`tools/remote_pc.json`](../tools/remote_pc.json). When started on `zeus-post`,
it first hops to normal `zeus` and then connects to `alexz@132.68.141.139`.
The project source on `zeus`/`zeus-post` is the shared `/rg` checkout; the PC has
its own copy at `/home/alexz/latent-space-simulators`. No password or key copy is
part of this workflow. An unavailable agent, key, or host causes an explicit
error. The CLI uses `python3` on the submitting host. Detached workers inherit
the configured environment without copying it into process arguments.

```bash
./tools/remote.py status
./tools/remote.py exec -- /home/alexz/miniconda3/envs/modular-network-simulator/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
./tools/remote.py submit --name my_cpu_run -- -m hpc.experiments.my_study.run
./tools/remote.py submit --name my_gpu_run --gpu -- -m hpc.experiments.my_study.run
./tools/remote.py logs my_cpu_run
./tools/remote.py push hpc/experiments/my_study/run.py
./tools/remote.py pull notebooks/results/my_study
```

`exec` takes an argument vector after `--` and runs it from the PC project root.
`submit` starts the configured PC Python in a detached session. Each unique job
name gets `notebooks/results/remote_jobs/NAME/{receipt.json,run.log,completed.json}`
on the PC. The receipt records the host, process ID, command, CPU threads,
start time, and entry-file hash when the first Python argument names a file.
The default is six CPU threads. CPU submissions hide CUDA devices. GPU
submissions refuse to start while a Python GPU process is present and reserve a
lock against other `remote.py` GPU submissions. The CLI does not queue jobs;
retry a busy GPU submission after the current job finishes. Existing study
workers do not use this lock, so inspect `status` and their controller before
starting GPU work. A stale lock after a forced process kill requires manual
inspection of its owner and job receipt.

`push` and `pull` require explicit project-relative paths. They copy missing
files, merge directories incrementally, and refuse a differing existing file.
They never delete destination files. Use versioned filenames for changed code
and preserve running frozen snapshots, checkpoints, and results. Pull result
directories periodically to collect new artifacts; existing identical files
are left untouched.

The current max2K data is on the PC under
`/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed`.
The PC environment is
`/home/alexz/miniconda3/envs/modular-network-simulator/bin/python`; the RTX
5090, `lmp`, and `mpirun` are available there. Some frozen historical latent
runners contain hardcoded Zeus raw-data paths and need a new portable wrapper
to run on the PC. Keep their frozen code and artifacts intact.
