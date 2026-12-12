#!/usr/bin/env python3
"""Small, explicit command and file bridge to the project's RTX 5090 PC."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import subprocess
import sys


LOCAL_ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((Path(__file__).with_name("remote_pc.json")).read_text())
REMOTE_ROOT = CONFIG["project_root"]
REMOTE_PYTHON = CONFIG["python"]


def on_pc() -> bool:
    """The configured checkout and environment identify direct PC execution."""
    return LOCAL_ROOT == Path(REMOTE_ROOT) and Path(REMOTE_PYTHON).is_file()


def environment() -> dict[str, str]:
    env = os.environ.copy()
    socket = Path(CONFIG["agent_socket"]).expanduser()
    if not socket.is_socket():
        raise RuntimeError(f"SSH agent socket unavailable: {socket}")
    env["SSH_AUTH_SOCK"] = str(socket)
    return env


def ssh_base() -> list[str]:
    key = Path(CONFIG["identity_file"]).expanduser()
    if not key.is_file():
        raise RuntimeError(f"SSH identity unavailable: {key}")
    return ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-i", str(key), CONFIG["host"]]


def remote_command(argv: list[str], *, cwd: bool = True) -> str:
    command = shlex.join(argv)
    return f"cd {shlex.quote(REMOTE_ROOT)} && {command}" if cwd else command


def ssh_run(argv: list[str], *, cwd: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    if on_pc():
        return subprocess.run(argv, cwd=REMOTE_ROOT if cwd else None,
                              check=True, text=True, capture_output=capture)
    return subprocess.run([*ssh_base(), remote_command(argv, cwd=cwd)], env=environment(),
                          check=True, text=True, capture_output=capture)


def relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or value in (".", "..") or path.is_absolute() or ".." in path.parts or "\x00" in value or "\n" in value:
        raise ValueError(f"Expected a repo-relative path: {value!r}")
    return str(path)


STATUS = r'''
import json, pathlib, subprocess
root=pathlib.Path(__ROOT__)
print('GPU compute processes:')
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
print(gpu.stdout.strip() or '(none)')
if gpu.returncode: print('nvidia-smi error:',gpu.stderr.strip())
print('Project workers:')
ps=subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'],capture_output=True,text=True,check=True)
workers=[line for line in ps.stdout.splitlines()[1:] if ('hpc/experiments/' in line or 'hpc.experiments' in line or 'tools/remote.py' in line or 'remote_jobs/' in line) and 'ps -eo' not in line]
print('\n'.join(workers) or '(none)')
print('Recent job markers:')
markers=list((root/'notebooks/results').glob('*/logs/status.txt'))+list((root/'notebooks/results').glob('*/*/logs/status.txt'))
markers=[p for p in markers if p.is_file()]
for p in sorted(markers,key=lambda q:q.stat().st_mtime,reverse=True)[:12]:
    print(str(p.relative_to(root))+': '+ ' | '.join(p.read_text(errors='replace').splitlines()[-3:]))
jobs=root/'notebooks/results/remote_jobs'
for p in sorted(jobs.glob('*/receipt.json')) if jobs.exists() else []:
    d=json.loads(p.read_text()); print(str(p.parent.relative_to(root))+': pid='+str(d['pid'])+' gpu='+str(d['gpu'])+' finished='+str((p.parent/'completed.json').exists()))
'''


SUBMIT = r"""
import hashlib, json, os, pathlib, socket, subprocess, sys, time
root=pathlib.Path(__ROOT__)
python=__PYTHON__
payload=json.loads(__PAYLOAD__)
jobs=root/'notebooks/results/remote_jobs'
jobs.mkdir(parents=True,exist_ok=True)
folder=jobs/payload['name']
folder.mkdir()  # Atomic duplicate-name refusal.
lock=jobs/'.gpu.lock'
try:
    if payload['gpu']:
        gpu=subprocess.run(['nvidia-smi','--query-compute-apps=process_name','--format=csv,noheader'],capture_output=True,text=True,check=True)
        if any('python' in line.lower() for line in gpu.stdout.splitlines()):
            raise RuntimeError('A Python GPU process is already running; retry after it finishes')
        lock.mkdir()  # Atomic exclusion among remote.py GPU jobs.
        (lock/'owner').write_text(payload['name']+'\n')
    command=[python,'-u',*payload['python_args']]
    environment=os.environ.copy()
    environment.update({'OMP_NUM_THREADS':str(payload['cpu_threads']),'MKL_NUM_THREADS':str(payload['cpu_threads']),'OPENBLAS_NUM_THREADS':'1','LSS_PROJECT_ROOT':str(root),'PYTHONPATH':str(root)+':'+str(root/'src')+(':'+environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')})
    if not payload['gpu']: environment['CUDA_VISIBLE_DEVICES']=''
    entry=root/payload['python_args'][0]
    entry_sha256=hashlib.sha256(entry.read_bytes()).hexdigest() if entry.is_file() else None
    wrapper=r'''
import json, os, pathlib, subprocess, sys, time
folder=pathlib.Path(sys.argv[1]); command=json.loads(sys.argv[2]); environment=json.loads(sys.argv[3]); gpu=sys.argv[4]=='1'
with (folder/'run.log').open('ab',buffering=0) as log:
    try:
        code=subprocess.run(command,cwd=__ROOT__,env=environment,stdout=log,stderr=subprocess.STDOUT).returncode
    except BaseException as exc:
        log.write((repr(exc)+'\n').encode()); code=127
    (folder/'completed.json').write_text(json.dumps({'exit_code':code,'ended_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')
if gpu:
    lock=folder.parent/'.gpu.lock'
    if (lock/'owner').read_text().strip()==folder.name:
        (lock/'owner').unlink(); lock.rmdir()
sys.exit(code)
'''
    with (folder/'launcher.log').open('ab',buffering=0) as launcher_log:
        child=subprocess.Popen([python,'-u','-c',wrapper,str(folder),json.dumps(command),json.dumps(environment),'1' if payload['gpu'] else '0'],cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=launcher_log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt={'name':payload['name'],'pid':child.pid,'host':socket.gethostname(),'gpu':payload['gpu'],'cpu_threads':payload['cpu_threads'],'python_args':payload['python_args'],'entry_sha256':entry_sha256,'command':command,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'pid':child.pid,'result_dir':str(folder.relative_to(root))}))
except BaseException:
    if payload['gpu'] and lock.exists() and (lock/'owner').exists() and (lock/'owner').read_text().strip()==payload['name']:
        (lock/'owner').unlink(); lock.rmdir()
    folder.rmdir()
    raise
"""


def remote_python(script: str, substitutions: dict[str, str]) -> None:
    for key, value in substitutions.items():
        script = script.replace(key, repr(value))
    ssh_run([REMOTE_PYTHON, "-c", script])


def transfer(paths: list[str], *, pull: bool) -> None:
    if on_pc():
        raise ValueError("Already in the PC checkout; push/pull requires a separate source host")
    rels = [relative_path(p) for p in paths]
    if len(rels) != len(set(rels)):
        raise ValueError("Duplicate transfer path")
    if pull:
        check = "import pathlib,sys; r=pathlib.Path(sys.argv[1]); missing=[p for p in sys.argv[2:] if not (r/p).exists()]; assert not missing, 'Remote paths missing: '+repr(missing)"
    else:
        for rel in rels:
            if not (LOCAL_ROOT / rel).exists():
                raise FileNotFoundError(f"Local source missing: {rel}")
        check = "import pathlib,sys; r=pathlib.Path(sys.argv[1]); assert r.is_dir(), 'Remote project root missing'"
    ssh_run([REMOTE_PYTHON, "-c", check, REMOTE_ROOT, *rels])
    key = str(Path(CONFIG["identity_file"]).expanduser())
    remote_shell = shlex.join(["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-i", key])
    common = ["rsync", "-aR", "--no-owner", "--no-group", "-e", remote_shell]
    remote_sources = [CONFIG["host"] + ":" + shlex.quote(REMOTE_ROOT + "/./" + rel) for rel in rels]
    sources = remote_sources if pull else [str(LOCAL_ROOT) + "/./" + rel for rel in rels]
    destination = (str(LOCAL_ROOT) + "/" if pull else
                   CONFIG["host"] + ":" + shlex.quote(REMOTE_ROOT + "/"))
    audit = subprocess.run([*common, "--dry-run", "--checksum", "--existing", "--itemize-changes",
                            *sources, destination],env=environment(),check=True,capture_output=True,text=True)
    conflicts = [line for line in audit.stdout.splitlines() if line.startswith((">f", "<f", "cL", "cS"))]
    if conflicts:
        raise FileExistsError("Existing files differ; refusing overwrite: " + " | ".join(conflicts[:8]))
    subprocess.run([*common, "--ignore-existing", *sources, destination],env=environment(),check=True)


def bridge_to_zeus() -> None:
    if on_pc() or socket.gethostname().split(".")[0] == CONFIG["bridge_host"] or os.getenv("LSS_REMOTE_BRIDGED") == "1":
        return
    command = shlex.join(["env", "LSS_REMOTE_BRIDGED=1", sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    result = subprocess.run(["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                             CONFIG["bridge_host"], command])
    sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    run = commands.add_parser("exec", help="Run argv remotely from the project root")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    submit = commands.add_parser("submit", help="Detach a Python job; duplicate names fail")
    submit.add_argument("--name", required=True)
    submit.add_argument("--gpu", action="store_true")
    submit.add_argument("--cpu-threads", type=int, default=CONFIG["default_cpu_threads"])
    submit.add_argument("python_args", nargs=argparse.REMAINDER)
    logs = commands.add_parser("logs")
    logs.add_argument("name")
    for action in ("push", "pull"):
        commands.add_parser(action).add_argument("paths", nargs="+")
    args = parser.parse_args()
    if args.action == "status":
        remote_python(STATUS, {"__ROOT__": REMOTE_ROOT})
    elif args.action == "exec":
        argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        if not argv:
            parser.error("exec needs argv after --")
        ssh_run(argv)
    elif args.action == "submit":
        argv = args.python_args[1:] if args.python_args[:1] == ["--"] else args.python_args
        if not argv or args.cpu_threads < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.name):
            parser.error("submit needs a safe unique name, positive CPU threads, and Python args after --")
        payload = {"name": args.name, "gpu": args.gpu, "cpu_threads": args.cpu_threads, "python_args": argv}
        remote_python(SUBMIT, {"__ROOT__": REMOTE_ROOT, "__PYTHON__": REMOTE_PYTHON,
                               "__PAYLOAD__": json.dumps(payload)})
    elif args.action == "logs":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.name):
            parser.error("Invalid job name")
        script = "import pathlib,sys; p=pathlib.Path(sys.argv[1]); assert p.is_file(), 'Log not found'; print(p.read_text(errors='replace'),end='')"
        ssh_run([REMOTE_PYTHON, "-c", script, f"{REMOTE_ROOT}/notebooks/results/remote_jobs/{args.name}/run.log"])
    elif args.action in ("push", "pull"):
        transfer(args.paths, pull=args.action == "pull")


if __name__ == "__main__":
    try:
        bridge_to_zeus()
        main()
    except (RuntimeError, ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as exc:
        message = f"remote command exited {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f"remote.py: {message}", file=sys.stderr)
        sys.exit(1)
