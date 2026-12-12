"""Freeze six coordinate continuation endpoints and three originals before physics."""
from __future__ import annotations
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hpc.experiments.ae40_matched_inter_dose_v1.common import sha, dump, MANIFEST
from hpc.experiments.ae40_matched_inter_direction_v1 import rank

CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
PARENT = ROOT / 'notebooks/results/ae40_highp_autonomous_coordinate_more_v1'


def main():
    if (OUT/'global_freeze.json').exists() or (OUT/'frozen_designs.json').exists():
        raise FileExistsError('Coordinate study already globally frozen')
    protocol = json.loads((CODE/'protocol.json').read_text())
    protocol_hash = sha(CODE/'protocol.json')
    ledger = json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256'] != protocol_hash or ledger['jobs']['merge'] != os.environ['PBS_JOBID']:
        raise ValueError('Merge job/protocol mismatch')
    hashes_path = OUT/'source_snapshot/hashes.json'
    if ledger['source_snapshot_hashes_sha256'] != sha(hashes_path):
        raise ValueError('Source snapshot ledger mismatch')
    for relative, expected in json.loads(hashes_path.read_text()).items():
        if sha(ROOT/relative) != expected or sha(OUT/'source_snapshot'/relative) != expected:
            raise ValueError(f'Frozen source changed: {relative}')
    for key, path in (('parent_protocol_sha256', ROOT/'hpc/experiments/ae40_highp_autonomous_coordinate_more_v1/protocol.json'),
                      ('parent_global_freeze_sha256', PARENT/'global_freeze.json'),
                      ('parent_frozen_designs_sha256', PARENT/'frozen_designs.json'),
                      ('parent_physical_completion_sha256', PARENT/'physical_completion.json'),
                      ('parent_effects_sha256', PARENT/'physical_effects.csv')):
        if sha(path) != protocol[key]:
            raise ValueError(f'Pinned parent artifact changed: {path}')
    manifest = json.loads(MANIFEST.read_text())
    rows = []; networks = {}; receipts = {}
    for index in protocol['ids']:
        path = OUT/'stage'/f'network_{index:05d}.json'
        receipt_path = OUT/'stage'/f'network_{index:05d}_receipt.json'
        stage = json.loads(path.read_text()); receipt = json.loads(receipt_path.read_text())
        if (stage['trajectory_id'] != index or stage['job_id'] != ledger['jobs'][f'stage_{index}'] or
            stage['protocol_sha256'] != protocol_hash or receipt['stage_sha256'] != sha(path) or
            receipt['job_id'] != stage['job_id'] or receipt['total'] != 2 or
            receipt['feasible'] != sum(c['feasible'] for c in stage['conditions']) or
            stage['parent_frozen_designs_sha256'] != protocol['parent_frozen_designs_sha256'] or
            stage['parent_terminal_stage_sha256'] != protocol['parent_stage_sha256'][str(index)] or
            stage['parent_terminal_condition_id'] != f'node_low_{index:05d}_sweep60_top' or
            stage['continuation_q_difference'] > 1e-10 or
            stage['termination'] not in ('no_accepted_full_sweep','two_small_gain_sweeps','attempt_cap','sweep_cap') or
            len(stage['sweeps']) > 60 or len(stage['node_trace']) > 9000 or
            len(stage['conditions']) != 2 or
            {c['endpoint'] for c in stage['conditions']} != {'sweep80','sweep120'} or
            stage['input_audit']['normalized_target_frames'] != 1):
            raise ValueError(f'Stage provenance/optimizer mismatch: {index}')
        for c in stage['conditions']:
            if c['trajectory_id'] != index or c['kind'] != 'top' or c['trial'] != -1 or c['q_gain'] < -1e-10:
                raise ValueError(f'Condition metadata mismatch: {index}')
            if c['feasible']:
                for field in ('network','script'):
                    if sha(OUT/c[f'{field}_path']) != c[f'{field}_sha256']:
                        raise ValueError(f'Edited input changed: {c["condition_id"]}')
            elif not c['infeasible_reason']:
                raise ValueError(f'Unlabelled infeasibility: {c["condition_id"]}')
            rows.append(c)
        source = manifest['datasets']['node_low']['records'][index]
        if sha(Path(source['trajectory_path'])) != stage['source_trajectory_sha256']:
            raise ValueError(f'Original trajectory changed: {index}')
        info = rank.read_network(index, manifest)
        directory = OUT/'frozen_inputs'/f'node_low_{index:05d}_original'
        directory.mkdir(parents=True, exist_ok=False)
        network = directory/'network.lmp'; script = directory/'in.compression'
        shutil.copyfile(info['network'], network)
        source_script = info['script'].read_text()
        if source_script.count('run 299800') != 1:
            raise ValueError('Original compression run changed')
        script.write_text(source_script.replace('run 299800','run 10000'))
        if sha(network) != stage['source_network_sha256']:
            raise ValueError('Original network changed')
        rows.append({'condition_id': f'node_low_{index:05d}_original', 'trajectory_id': index,
                     'endpoint': 'original', 'kind': 'original', 'trial': -1,
                     'feasible': True, 'infeasible_reason': None,
                     'network_path': str(network.relative_to(OUT)), 'network_sha256': sha(network),
                     'script_path': str(script.relative_to(OUT)), 'script_sha256': sha(script)})
        networks[str(index)] = {key: stage[key] for key in
            ('trajectory_id','parent_study','parent_terminal_condition_id','parent_terminal_stage_sha256',
             'parent_frozen_designs_sha256','source_network_sha256','source_trajectory_sha256',
             'original_fixed_side_indices','thermal_seed','mean_rest','q_at_continuation_start',
             'parent_terminal_q','continuation_q_difference','q_gain_threshold','termination')}
        receipts[str(index)] = {'stage_sha256': sha(path), 'stage_job_id': stage['job_id'],
                                'stage_receipt_sha256': sha(receipt_path)}
    if len(rows) != 9 or len({c['condition_id'] for c in rows}) != 9:
        raise ValueError('Incomplete 6+3 global matrix')
    counts = {'edited': 6, 'original': 3, 'feasible': sum(c['feasible'] for c in rows)}
    dump(OUT/'frozen_designs.json', {'study': protocol['study'], 'protocol_sha256': protocol_hash,
        'networks': networks, 'stage_receipts': receipts, 'conditions': rows, 'counts': counts})
    dump(OUT/'global_freeze.json', {'status': 'nine_designs_frozen_before_lammps',
        'job_id': os.environ['PBS_JOBID'], 'protocol_sha256': protocol_hash,
        'frozen_designs_sha256': sha(OUT/'frozen_designs.json'),
        'networks_total': 3, 'conditions_total': 9, 'feasible_total': counts['feasible']})


if __name__ == '__main__':
    main()
