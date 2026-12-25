"""Read-only frozen-design authentication and final-only 200-frame thermal replay.

The caller supplies the same thermal_seed for the original and edited network.
No design, checkpoint, or response is selected here.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from hpc.experiments.lens_invariant_fresh_v1 import engineering as E, inputs
from hpc.experiments.lens_local_cv_v1 import physical as P

ROOT = Path(__file__).resolve().parents[3]
HIGH = ROOT.parent / 'high-t-opt'
FRAMES = 200
STEPS = 39800
TEMPERATURES = (2.0, 1e-7)


def _save(path, value):
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    pending.replace(path)


@lru_cache(maxsize=1)
def _historical_verifier():
    """Load the pinned high-t-opt 200-frame scorer and geometry audit."""
    sys.path.insert(0, str(HIGH))
    spec = importlib.util.spec_from_file_location('lss_high_t_opt_verify', HIGH/'verify.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("planarity","lammps_io"):
        if Path(sys.modules[name].__file__).resolve() != (HIGH/(name+".py")).resolve():
            raise ValueError("Unexpected high-T dependency: "+name)
    return module


def _identity(network, template):
    network, template = network.resolve(strict=True), template.resolve(strict=True)
    cohort = inputs.cohort()
    plan_path = E.OUT/'plan.json'
    lock_path = E.OUT/'lock.json'
    if P.sha(plan_path) != json.loads(lock_path.read_text())['sha256']:
        raise ValueError('Engineering plan seal changed')
    plan = json.loads(plan_path.read_text())
    if len(plan['jobs']) != 483:
        raise ValueError('Incomplete frozen engineering matrix')
    matches = []
    for job in cohort:
        original = Path(job['folder'])
        if template != (original/'template').resolve(strict=True):
            continue
        if P.sha(template) != job['template_sha256']:
            raise ValueError('Original long-run template changed')
        if network == (original/'network.lmp').resolve(strict=True):
            if P.sha(network) != job['network_sha256']:
                raise ValueError('Pristine network changed')
            matches.append((job, 'original', None, job['network_sha256']))
        for planned in plan['jobs']:
            if planned['original']['source'] != job['source'] or planned['original']['index'] != job['index']:
                continue
            frozen_dir = E.OUT/planned['case']
            frozen_network = frozen_dir/'edited/network.lmp'
            if network != frozen_network.resolve(strict=False):
                continue
            freeze_path, seal_path = frozen_dir/'freeze.json', frozen_dir/'seal.json'
            digest = P.sha(freeze_path)
            frozen = json.loads(freeze_path.read_text())
            if (json.loads(seal_path.read_text())['sha256'] != digest or
                frozen['plan'] != P.sha(plan_path) or frozen['case'] != planned['case']):
                raise ValueError('Edited design seal changed')
            receipt = frozen['verification']
            if (P.sha(network) != receipt['network_sha256'] or
                receipt['source_network_sha256'] != job['network_sha256']):
                raise ValueError('Edited network differs from frozen design')
            matches.append((job, planned['case'], digest, receipt['network_sha256']))
    if len(matches) != 1:
        raise ValueError('Network/template pair is not one unique frozen original or edit')
    return matches[0], P.sha(plan_path)


def _script(template, temperature, thermal_seed):
    text = template.read_text()
    if text.count('run 299800') != 1 or text.count('run 20000') != 1:
        raise ValueError('Original long-run schedule changed')
    if text.count('dump trajectory all custom 200 ') != 1 or text.count('dump_modify trajectory first yes') != 1:
        raise ValueError('Original trajectory cadence changed')
    original_seed = int(text.split('velocity all create 1e-07 ')[1].split()[0])
    if original_seed <= 0:
        raise ValueError('Invalid original velocity seed')
    old_velocity = f'velocity all create 1e-07 {original_seed}'
    old_thermostat = f'fix thermostat all langevin 1e-07 1e-07 10 {original_seed}'
    if text.count(old_velocity) != 1 or text.count(old_thermostat) != 1:
        raise ValueError('Original thermal recipe changed')
    target = '2' if temperature == 2.0 else '1e-07'
    return (text.replace(old_velocity, f'velocity all create {target} {thermal_seed}')
                .replace(old_thermostat, f'fix thermostat all langevin {target} {target} 10 {thermal_seed}')
                .replace('run 299800', f'run {STEPS}'))


def run(network: Path, template: Path, out: Path, temperature: float, thermal_seed: int) -> dict:
    """Replay one sealed network with the high-t-opt 200-frame geometry and p audit.

    Use an empty output path. Pair responses by calling twice with the same seed.
    Failed simulations return valid=False and a reason; input authentication fails directly.
    """
    network, template, out = Path(network), Path(template), Path(out)
    if temperature not in TEMPERATURES or type(thermal_seed) is not int or thermal_seed <= 0:
        raise ValueError('Declared temperature must be 2 or 1e-7 K and seed positive integer')
    (job, case, freeze_hash, network_hash), plan_hash = _identity(network, template)
    native_seed = 904298 + int(job['index'])
    if f'velocity all create 1e-07 {native_seed}' not in template.read_text():
        raise ValueError('Original thermal seed differs from frozen cohort')
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    script = _script(template, temperature, thermal_seed)
    shutil.copyfile(network, out/'network.lmp')
    (out/'in.compression').write_text(script)
    if P.sha(out/'network.lmp') != network_hash:
        raise ValueError('Copied frozen network changed')
    receipts = dict(source=job['source'], index=job['index'], case=case, plan_sha256=plan_hash,
                    design_seal_sha256=freeze_hash, original_network_sha256=job['network_sha256'],
                    network_sha256=network_hash, template_sha256=P.sha(template),
                    script_sha256=P.sha(out/'in.compression'), thermal_seed=thermal_seed,
                    temperature_K=temperature, lammps_sha256=P.sha(P.LMP),
                    high_t_opt_verify_sha256=P.sha(HIGH/'verify.py'),
                    high_t_opt_planarity_sha256=P.sha(HIGH/'planarity.py'),
                    high_t_opt_lammps_io_sha256=P.sha(HIGH/'lammps_io.py'),
                    code_sha256=P.sha(__file__), host=platform.node(), python=sys.executable,
                    pid=os.getpid(), started=time.time())
    _save(out/'receipt.json', receipts)
    result = dict(valid=False, p_boundary=None, p_box=None, reason=None,
                  n_frames=0, frames_total=FRAMES, receipts=receipts,
                  geometry_metrics=dict(geometry_checked=0, wrapped_node_frames=None))
    try:
        env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        with (out/'stdout.log').open('w') as stdout, (out/'stderr.log').open('w') as stderr:
            completed=subprocess.run([str(P.LMP),'-screen','none','-in','in.compression'],cwd=out,
                                     stdout=stdout,stderr=stderr,env=env,timeout=1200,check=False)
        if completed.returncode:
            raise RuntimeError(f'LAMMPS exited {completed.returncode}')
        if P.sha(out/'network.lmp') != network_hash or P.sha(out/'in.compression') != receipts['script_sha256']:
            raise ValueError('Frozen simulation input changed during replay')
        # Determine boundary groups from each sealed structure at rest, then keep
        # those groups fixed throughout both paired temperature replays.
        if case=="original":
            sides=json.loads((Path(job['folder'])/'baseline.json').read_text())['sides']
        else:
            sides=json.loads((network.parent.parent/'freeze.json').read_text())['verification']['sides']
        measured=_historical_verifier().measure(out,{k:np.asarray(v,dtype=int) for k,v in sides.items()})
        result.update(valid=True,p_boundary=measured['p'],p_box=measured['box_p'],
                      n_frames=measured['frames_valid'],trajectory_sha256=measured['trajectory_sha256'],
                      boundary_slopes=measured['slopes'],box_slopes=measured['box_slopes'],
                      geometry_metrics=dict(geometry_checked=measured['geometry_checked'],
                                            wrapped_node_frames=measured['wrapped_node_frames']))
    except (subprocess.SubprocessError,OSError,ValueError,RuntimeError,IndexError) as exc:
        result['reason']=f'{type(exc).__name__}: {exc}'
        if (out/'trajectory.lammpstrj').is_file():
            try:
                result['n_frames']=len(_historical_verifier().read_lammps_dump(out/'trajectory.lammpstrj'))
            except (OSError,ValueError,IndexError):
                pass
    result['completed']=time.time()
    _save(out/'result.json',result)
    return result
