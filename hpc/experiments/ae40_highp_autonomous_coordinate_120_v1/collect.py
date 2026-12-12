"""Audit all coordinate continuation endpoints against pinned parent and original p."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
PARENT = ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_more_v1'
sys.path[:0] = [str(ROOT/'hpc/experiments/ae40_matched_inter_dose_v1'),
                str(ROOT/'src'), str(ROOT.parent/'MetaForge/src')]
from common import sha, dump, load_module

geometry_module = load_module('autonomous_coordinate_geometry',
    ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py')
geometry_module.OUT = OUT


def main():
    protocol = json.loads((CODE/'protocol.json').read_text())
    for key, path in (('parent_protocol_sha256', ROOT/'hpc/experiments/ae40_highp_autonomous_coordinate_more_v1/protocol.json'),
                      ('parent_global_freeze_sha256', PARENT/'global_freeze.json'),
                      ('parent_frozen_designs_sha256', PARENT/'frozen_designs.json'),
                      ('parent_physical_completion_sha256', PARENT/'physical_completion.json'),
                      ('parent_effects_sha256', PARENT/'physical_effects.csv')):
        if sha(path) != protocol[key]:
            raise ValueError(f'Pinned parent changed: {path}')
    with (PARENT/'physical_effects.csv').open(newline='') as stream:
        parent_rows = {(int(r['trajectory_id']),r['endpoint']):r for r in csv.DictReader(stream)}
    frozen_path = OUT/'frozen_designs.json'
    frozen = json.loads(frozen_path.read_text())
    receipt = json.loads((OUT/'global_freeze.json').read_text())
    ledger = json.loads((OUT/'job_ledger.json').read_text())
    if (receipt['frozen_designs_sha256'] != sha(frozen_path) or
        receipt['protocol_sha256'] != sha(CODE/'protocol.json') or
        frozen['protocol_sha256'] != sha(CODE/'protocol.json') or
        len(frozen['conditions']) != 9 or len(frozen['networks']) != 3 or
        len({c['condition_id'] for c in frozen['conditions']}) != 9):
        raise ValueError('Incomplete or changed global freeze')
    rows = []
    for index in protocol['ids']:
        complete_path = OUT/f'run_complete_{index:05d}.json'
        if complete_path.exists():
            done = json.loads(complete_path.read_text())
            if (done['job_id'] != ledger['jobs'][f'physical_{index}'] or
                done['global_freeze_sha256'] != sha(OUT/'global_freeze.json')):
                raise ValueError(f'Physical job/freeze mismatch: {index}')
        conditions = [c for c in frozen['conditions'] if c['trajectory_id'] == index]
        if len(conditions) != 3 or {c['endpoint'] for c in conditions} != {'original','sweep80','sweep120'}:
            raise ValueError(f'Incomplete network matrix: {index}')
        for c in conditions:
            design_id = c['condition_id']
            result_path = OUT/'runs'/design_id/'result.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else \
                     {'valid':False,'error':'Missing physical result'}
            if result_path.exists() and result['design_id'] != design_id:
                raise ValueError(f'Wrong result ID: {design_id}')
            audit = geometry_module.geometry({**c,'design_id':design_id}) if result['valid'] else \
                    {'geometry_valid':False,'geometry_frames_checked':0,'geometry_failure':'Physical run failed'}
            valid = bool(c['feasible'] and result['valid'] and audit['geometry_valid'] and
                         audit['geometry_frames_checked'] == 51 and result.get('frames_valid') == 51 and
                         result.get('frames_total') == 51 and result.get('boundary_fit_valid_frames') == 41 and
                         result.get('boundary_fit_total_frames') == 41)
            rows.append({'trajectory_id':index,'condition_id':design_id,'endpoint':c['endpoint'],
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
                'additional_node_attempts':c.get('additional_node_attempts'),'total_node_attempts':c.get('total_node_attempts'),'additional_accepted_updates':c.get('additional_accepted_updates'),'total_accepted_updates':c.get('total_accepted_updates'),
                'additional_completed_sweeps':c.get('additional_completed_sweeps'),'total_completed_sweeps':c.get('total_completed_sweeps'),'termination':c.get('termination'),
                'carried_terminal_before_sweep80':c.get('carried_terminal_before_sweep80'),
                'additional_accepted_routes':c.get('additional_accepted_routes'),
                'distinct_moved_count':c.get('distinct_moved_count'),
                'additional_path_budget_fraction_mean_rest':c.get('additional_path_budget_fraction_mean_rest'),
                'total_path_budget_fraction_mean_rest':c.get('total_path_budget_fraction_mean_rest')})
    for index in protocol['ids']:
        original = next(r for r in rows if r['trajectory_id']==index and r['endpoint']=='original')
        parent = parent_rows[(index,'sweep60')]
        parent_valid = parent['valid']=='True'
        parent_p = float(parent['p_boundary_fit_10_50']) if parent_valid else None
        for row in (r for r in rows if r['trajectory_id']==index):
            row['original_p'] = original['p_boundary_fit_10_50']
            row['delta_p_vs_original'] = (row['p_boundary_fit_10_50']-original['p_boundary_fit_10_50']
                if row['valid'] and original['valid'] else None)
            row['parent_terminal_valid'] = parent_valid
            row['parent_terminal_p'] = parent_p
            row['delta_p_vs_parent_terminal'] = (row['p_boundary_fit_10_50']-parent_p
                if row['valid'] and parent_valid and row['endpoint']!='original' else None)
            row['negative_conversion'] = (original['p_boundary_fit_10_50']>0 and
                row['p_boundary_fit_10_50']<0) if row['valid'] and original['valid'] else None
    path = OUT/'physical_effects.csv'
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    dump(OUT/'physical_completion.json',{'status':'collected_all_nine_declared_conditions',
        'frozen_designs_sha256':sha(frozen_path),'global_freeze_sha256':sha(OUT/'global_freeze.json'),
        'effects_sha256':sha(path),'parent_physical_completion_sha256':sha(PARENT/'physical_completion.json'),
        'parent_effects_sha256':sha(PARENT/'physical_effects.csv'),
        'valid_by_endpoint':{endpoint:{'valid':sum(r['valid'] for r in rows if r['endpoint']==endpoint),
                                       'total':3} for endpoint in ('original','sweep80','sweep120')}})


if __name__ == '__main__':
    main()
