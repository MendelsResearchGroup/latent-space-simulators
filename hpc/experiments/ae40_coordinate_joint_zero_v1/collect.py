"""Account for every predeclared physical outcome and all-frame geometry."""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_v1'
CODE=Path(__file__).resolve().parent
PARENT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
COMPARISON=ROOT/'notebooks/results/ae40_coordinate_joint_long_v1'
sys.path[:0]=[str(ROOT/'hpc/experiments/ae40_matched_inter_dose_v1'),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from common import sha,dump,load_module
geometry=load_module('improvements_geometry',ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py')
geometry.OUT=OUT

def main():
    protocol=json.loads((CODE/'protocol.json').read_text())
    frozen_path=OUT/'frozen_designs.json';frozen=json.loads(frozen_path.read_text());freeze=json.loads((OUT/'global_freeze.json').read_text())
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if freeze['frozen_designs_sha256']!=sha(frozen_path) or freeze['protocol_sha256']!=sha(CODE/'protocol.json') or len(frozen['conditions'])!=9:
        raise ValueError('Freeze mismatch')
    rows=[]
    for index in protocol['ids']:
        completion=OUT/f'run_complete_{index:05d}.json'
        if completion.exists():
            done=json.loads(completion.read_text())
            if done['job_id']!=ledger['jobs'][f'physical_{index}'] or done['global_freeze_sha256']!=sha(OUT/'global_freeze.json'):
                raise ValueError('Physical receipt mismatch')
        conditions=[c for c in frozen['conditions'] if c['trajectory_id']==index]
        if len(conditions)!=3 or {c['arm'] for c in conditions}!=set(protocol['arms'])|{'original'} or \
            {(c['arm'],c['endpoint']) for c in conditions if c['arm']!='original'}!=set((arm,endpoint) for arm in protocol['arms'] for endpoint in protocol['endpoints']):
            raise ValueError('Incomplete network matrix')
        for c in conditions:
            design_id=c['condition_id'];result_path=OUT/'runs'/design_id/'result.json'
            result=json.loads(result_path.read_text()) if result_path.exists() else {'valid':False,'error':'Missing physical result'}
            if result_path.exists() and result['design_id']!=design_id:raise ValueError('Wrong physical result ID')
            audit=geometry.geometry({**c,'design_id':design_id}) if result['valid'] else {'geometry_valid':False,'geometry_frames_checked':0,'geometry_failure':'Physical run failed'}
            valid=bool(c['feasible'] and result['valid'] and audit['geometry_valid'] and audit['geometry_frames_checked']==51 and
                result.get('frames_valid')==51 and result.get('frames_total')==51 and result.get('boundary_fit_valid_frames')==41 and result.get('boundary_fit_total_frames')==41)
            pred=c.get('predicted_final') if c['arm']!='original' else c.get('predicted_original')
            physical_bx=physical_by=None
            if result['valid']:
                curve_path=OUT/result['curve_path']
                if sha(curve_path)!=result['curve_sha256']:raise ValueError('Physical curve changed')
                with curve_path.open(newline='') as stream: curve=list(csv.DictReader(stream))
                if len(curve)!=51 or [int(r['frame']) for r in curve]!=list(range(51)):raise ValueError('Invalid physical curve')
                frames=np.arange(10,51,dtype=float)
                physical_bx=float(np.polyfit(frames,[float(curve[i]['boundary_epsilon_x']) for i in range(10,51)],1)[0])
                physical_by=float(np.polyfit(frames,[float(curve[i]['boundary_epsilon_y']) for i in range(10,51)],1)[0])
                if abs(-physical_by/physical_bx-result['p_boundary_fit_10_50'])>1e-9:raise ValueError('Physical p/curve mismatch')
            rows.append({'trajectory_id':index,'condition_id':design_id,'arm':c['arm'],'valid':valid,'physical_valid':bool(result['valid']),
                'geometry_valid':bool(audit['geometry_valid']),'geometry_frames_checked':audit['geometry_frames_checked'],
                'frames_valid':result.get('frames_valid'),'frames_total':result.get('frames_total'),
                'boundary_fit_valid_frames':result.get('boundary_fit_valid_frames'),'boundary_fit_total_frames':result.get('boundary_fit_total_frames'),
                'physical_p':result.get('p_boundary_fit_10_50') if valid else None,
                'physical_slope_x':physical_bx,'physical_slope_y':physical_by,
                'predicted_p':pred.get('p') if pred else None,'predicted_slope_x':pred.get('slope_x') if pred else None,'predicted_slope_y':pred.get('slope_y') if pred else None,
                'predicted_valid':pred.get('valid') if pred else False,
                'endpoint':c['endpoint'],'additional_node_attempts':c.get('additional_node_attempts'),
                'additional_node_accepted':c.get('additional_node_accepted'),'additional_k_attempts':c.get('additional_k_attempts'),
                'additional_k_accepted':c.get('additional_k_accepted'),'additional_k_bound_hit_attempts':c.get('additional_k_bound_hit_attempts'),
                'additional_completed_sweeps':c.get('additional_completed_sweeps'),'total_completed_sweeps':c.get('total_completed_sweeps'),
                'objective_calls':c.get('objective_calls'),'runtime_seconds':c.get('runtime_seconds'),
                'k_at_lower_count':c.get('k_at_lower_count'),'k_at_upper_count':c.get('k_at_upper_count'),
                'exact_zero_k_count':c.get('exact_zero_k_count'),'exported_exact_zero_k_count':c.get('exported_exact_zero_k_count'),
                'max_abs_delta_k_fraction_mean_k':c.get('max_abs_delta_k_fraction_mean_k'),
                'carried_early_stop':c.get('carried_early_stop'),'termination':c.get('termination'),
                'error':None if valid else c.get('infeasible_reason') or result.get('error') or audit.get('geometry_failure') or 'Incomplete verification'})
    if sha(PARENT/'physical_effects.csv')!=protocol['parent_effects_sha256'] or \
       sha(PARENT/'physical_completion.json')!=protocol['parent_physical_completion_sha256']:
        raise ValueError('Pinned parent physical outcomes changed')
    with (PARENT/'physical_effects.csv').open(newline='') as stream:
        parent={(int(r['trajectory_id']),r['endpoint']):r for r in csv.DictReader(stream)}
    if sha(COMPARISON/'physical_effects.csv')!=protocol['comparison_effects_sha256'] or \
       sha(COMPARISON/'physical_completion.json')!=protocol['comparison_physical_completion_sha256']:
        raise ValueError('Pinned bounded-K comparison outcomes changed')
    with (COMPARISON/'physical_effects.csv').open(newline='') as stream:
        comparison={(int(r['trajectory_id']),r['arm'],r['endpoint']):r for r in csv.DictReader(stream)}
    for index in protocol['ids']:
        original=next(r for r in rows if r['trajectory_id']==index and r['arm']=='original')
        for row in (r for r in rows if r['trajectory_id']==index):
            row['original_p']=original['physical_p']
            row['delta_p_vs_original']=row['physical_p']-original['physical_p'] if row['valid'] and original['valid'] else None
            old=parent[(index,'sweep120')]
            row['parent120_p']=float(old['p_boundary_fit_10_50']) if old['valid']=='True' else None
            row['delta_p_vs_parent120']=row['physical_p']-row['parent120_p'] if row['valid'] and row['parent120_p'] is not None else None
            for arm,label in (('nodes_only','nodes_only'),('node_then_K','bounded_K')):
                comparator=comparison.get((index,arm,row['endpoint']))
                value=float(comparator['physical_p']) if comparator and comparator['valid']=='True' else None
                row[f'{label}_same_endpoint_p']=value
                row[f'delta_p_vs_{label}_same_endpoint']=row['physical_p']-value if row['valid'] and value is not None else None
            row['negative_conversion']=bool(original['physical_p']>0 and row['physical_p']<0) if row['valid'] and original['valid'] else None
    path=OUT/'physical_effects.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump(OUT/'physical_completion.json',{'status':'collected_all_nine_declared_conditions','frozen_designs_sha256':sha(frozen_path),
        'global_freeze_sha256':sha(OUT/'global_freeze.json'),'effects_sha256':sha(path),
        'valid_by_arm_endpoint':{f'{arm}_{endpoint}':{'valid':sum(r['valid'] for r in rows if r['arm']==arm and r['endpoint']==endpoint),'total':3}
            for arm,endpoint in [('original','original')]+[(arm,endpoint) for arm in protocol['arms'] for endpoint in protocol['endpoints']]}})

if __name__=='__main__':main()
