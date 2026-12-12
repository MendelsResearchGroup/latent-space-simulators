"""Submit the fixed-boundary retry, preserving its source snapshot and job ledger."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mini_temperature200_ae40_node_geometry_larger/fixed_boundary_v2'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = OUT / 'job_ledger.json'
    if ledger.exists():
        raise FileExistsError(ledger)
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir()
    paths = list(CODE.glob('*.py')) + list(CODE.glob('*.pbs'))
    for directory in ('mini_temperature200_ae40_node_geometry_larger',
                      'mini_temperature200_ae40_node_geometry',
                      'mini_temperature200_frames500', 'mini_temperature200_rc40_early'):
        paths.extend((ROOT / 'hpc/experiments' / directory).glob('*.py'))
    paths.extend((ROOT / 'src/lss/engineering').glob('*.py'))
    paths.append(ROOT / 'hpc/submission.py')
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    state = {'source_sha256': hashes, 'physical': {},
             'recipe': 'Original fixed side IDs; no re-quantiling rejection; all physical geometry checks retained'}
    def save():
        ledger.write_text(json.dumps(state, indent=2) + '\n')
    save()
    prepare = submit_qsub([str(CODE / 'prepare.pbs')], host='zeus')
    state['prepare'] = prepare
    save()
    print('prepare', prepare, flush=True)
    for index in (80, 95, 106, 115, 119):
        job = submit_qsub(['-W', f'depend=afterok:{prepare}', '-v', f'INDEX={index}',
                          str(CODE / 'physical.pbs')], host='zeus')
        state['physical'][str(index)] = job
        save()
        print('physical', index, job, flush=True)
    dependency = 'afterany:' + ':'.join(state['physical'].values())
    state['collector'] = submit_qsub(['-W', f'depend={dependency}',
                                      str(CODE / 'collect.pbs')], host='zeus')
    save()
    print('collector', state['collector'], flush=True)

if __name__ == '__main__':
    main()
