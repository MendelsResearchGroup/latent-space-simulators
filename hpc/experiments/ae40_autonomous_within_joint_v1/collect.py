"""Audit all three frozen optimizer arms and their paired original responses."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/ae40_autonomous_within_joint_v1'
sys.path[:0] = [str(ROOT/'hpc/experiments/ae40_matched_inter_dose_v1'),
                str(ROOT/'src'), str(ROOT.parent/'MetaForge/src')]
from common import sha, dump, load_module

geometry_module = load_module('autonomous_within_joint_geometry',
    ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py')
geometry_module.OUT = OUT


def main():
    protocol = json.loads((CODE/'protocol.json').read_text())
    frozen_path = OUT/'frozen_designs.json'
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads((OUT/'global_freeze.json').read_text())
    ledger = json.loads((OUT/'job_ledger.json').read_text())
    if (receipt['frozen_designs_sha256'] != sha(frozen_path) or
        receipt['protocol_sha256'] != sha(CODE/'protocol.json') or
        frozen['protocol_sha256'] != sha(CODE/'protocol.json') or
        len(frozen['conditions']) != 12 or len(frozen['networks']) != 3 or
        len({c['condition_id'] for c in frozen['conditions']}) != 12):
        raise ValueError('Incomplete or changed global freeze')
    rows = []
    for index in protocol['ids']:
        complete_path = OUT/f'run_complete_{index:05d}.json'
        if complete_path.exists():
            done = json.loads(complete_path.read_text())
            if (done['job_id'] != ledger['jobs'][f'physical_{index}'] or
                done['global_freeze_sha256'] != sha(OUT/'global_freeze.json') or
                done['planned'] != 4):
                raise ValueError(f'Physical job receipt mismatch: {index}')
        conditions = [c for c in frozen['conditions'] if c['trajectory_id'] == index]
        if len(conditions) != 4 or {c['arm'] for c in conditions} != {'original',*protocol['arms']}:
            raise ValueError(f'Incomplete arm matrix: {index}')
        for c in conditions:
            design_id = c['condition_id']
            result_path = OUT/'runs'/design_id/'result.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else \
                     {'valid':False,'error':'Missing physical result'}
            if result_path.exists() and result['design_id'] != design_id:
                raise ValueError(f'Wrong physical result ID: {design_id}')
            audit = geometry_module.geometry({**c,'design_id':design_id}) if result['valid'] else \
                    {'geometry_valid':False,'geometry_frames_checked':0,
                     'geometry_failure':'Physical run failed'}
            valid = bool(c['feasible'] and result['valid'] and audit['geometry_valid'] and
                         audit['geometry_frames_checked'] == 51 and result.get('frames_valid') == 51 and
                         result.get('frames_total') == 51 and result.get('boundary_fit_valid_frames') == 41 and
                         result.get('boundary_fit_total_frames') == 41)
            rows.append({'trajectory_id':index,'condition_id':design_id,'arm':c['arm'],
                'feasible_before_physics':c['feasible'],'physical_valid':bool(result['valid']),
                'geometry_valid':bool(audit['geometry_valid']),'valid':valid,
                'geometry_frames_checked':audit['geometry_frames_checked'],
                'frames_valid':result.get('frames_valid'),'frames_total':result.get('frames_total'),
                'boundary_fit_valid_frames':result.get('boundary_fit_valid_frames'),
                'boundary_fit_total_frames':result.get('boundary_fit_total_frames'),
                'p_boundary_fit_10_50':result.get('p_boundary_fit_10_50') if valid else None,
                'error':None if valid else c.get('infeasible_reason') or result.get('error') or
                        audit.get('geometry_failure') or 'Incomplete physical/geometry audit',
                'q_final':c.get('q_final'),'q_gain':c.get('q_gain'),
                'attempt_count':c.get('attempt_count'),'actual_step':c.get('actual_step'),
                'termination':c.get('termination'),'groups_retired':c.get('groups_retired'),
                'distinct_moved_count':c.get('distinct_moved_count'),
                'path_budget_fraction_mean_rest':c.get('path_budget_fraction_mean_rest'),
                'achieved_max_fraction_mean_rest':c.get('achieved_max_fraction_mean_rest'),
                'achieved_l2_fraction_mean_rest':c.get('achieved_l2_fraction_mean_rest'),
                'k_accepted':c.get('k_accepted'),
                'k_max_abs_fraction_mean_k':c.get('k_max_abs_fraction_mean_k'),
                'k_path_budget_fraction_mean_k':c.get('k_path_budget_fraction_mean_k')})
    for index in protocol['ids']:
        original = next(r for r in rows if r['trajectory_id']==index and r['arm']=='original')
        between = next(r for r in rows if r['trajectory_id']==index and r['arm']=='between')
        for row in (r for r in rows if r['trajectory_id']==index):
            row['original_p'] = original['p_boundary_fit_10_50']
            row['delta_p_vs_original'] = (row['p_boundary_fit_10_50']-original['p_boundary_fit_10_50']
                if row['valid'] and original['valid'] else None)
            row['between_p'] = between['p_boundary_fit_10_50']
            row['delta_p_vs_between'] = (row['p_boundary_fit_10_50']-between['p_boundary_fit_10_50']
                if row['valid'] and between['valid'] and row['arm'] not in ('original','between') else None)
            row['negative_conversion'] = (original['p_boundary_fit_10_50']>0 and
                row['p_boundary_fit_10_50']<0) if row['valid'] and original['valid'] else None
    path = OUT/'physical_effects.csv'
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    dump(OUT/'physical_completion.json',{'status':'collected_all_twelve_declared_conditions',
        'frozen_designs_sha256':sha(frozen_path),'global_freeze_sha256':sha(OUT/'global_freeze.json'),
        'effects_sha256':sha(path),
        'valid_by_arm':{arm:{'valid':sum(r['valid'] for r in rows if r['arm']==arm),'total':3}
                        for arm in ('original',*protocol['arms'])}})


if __name__ == '__main__':
    main()
