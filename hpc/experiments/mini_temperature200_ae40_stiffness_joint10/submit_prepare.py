"""Freeze all declared stiffness-source designs after ten successful rankings."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = ROOT / 'hpc/experiments/mini_temperature200_ae40_stiffness_joint10'
OUT = ROOT / 'notebooks/results/mini_temperature200_ae40_stiffness_joint10'
IDS = tuple(range(81, 91))


def main() -> None:
    ledger = OUT / 'job_ledger.json'
    state = json.loads(ledger.read_text())
    if state['cohort'] != list(IDS) or state['source'] != 'stiffness_low':
        raise ValueError('Ranking ledger/cohort mismatch')
    if set(state['rank']) != {str(i) for i in IDS}:
        raise ValueError('Ten submitted rank jobs required')
    if 'prepare' in state:
        raise FileExistsError('Design-freeze job already submitted')
    for path, expected in state['source_sha256'].items():
        if path.endswith('submit_rank.py') or path.endswith('source.py'):
            continue
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Ranking dependency changed: {path}')
    snapshot = OUT / 'source_snapshot/prepare'
    snapshot.mkdir(parents=True, exist_ok=False)
    paths = [CODE / name for name in ('prepare.py', 'source.py', 'export_design.py',
                                     'rank.py', 'independent_route.py', 'precision_packer.py',
                                     'prepare.pbs', 'submit_prepare.py')]
    paths += [OUT / 'protocol.json', ROOT / 'hpc/submission.py']
    for directory in ('mini_temperature200_ae40_node_geometry',
                      'mini_temperature200_ae40_node_geometry_larger',
                      'mini_temperature200_ae40_node_geometry_fixed_boundary_v2',
                      'mini_temperature200_frames500'):
        paths.extend((ROOT / 'hpc/experiments' / directory).glob('*.py'))
    paths.extend((ROOT / 'src/lss/engineering').glob('*.py'))
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    state['prepare_source_sha256'] = hashes
    ledger.write_text(json.dumps(state, indent=2) + '\n')
    jobs = [state['rank'][str(i)] for i in IDS]
    job = submit_qsub(['-W', 'depend=afterok:' + ':'.join(jobs),
                       str(CODE / 'prepare.pbs')], host='zeus', timeout=60)
    state['prepare'] = job
    ledger.write_text(json.dumps(state, indent=2) + '\n')
    print('prepare', job, flush=True)


if __name__ == '__main__':
    main()
