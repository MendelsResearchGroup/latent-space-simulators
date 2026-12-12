"""Audit 30 new fixed-K networks and pool with ten finalized inspected networks."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR)]
from prepare_rc_physical import dump,sha

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
OLD=ROOT/'notebooks/results/mini_temperature200_ae40_node_joint10'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
FRESH=(80,)+tuple(range(91,120))
REUSED=tuple(range(81,91))
ENDPOINTS=(5,10,20,30,40,50)

def old_module():
    spec=importlib.util.spec_from_file_location('fixedk40_prior_collector',PRIOR/'collect.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT=OUT
    return module

def comparisons(effect_table,direction):
    rows=[]
    for (index,objective,polarity),group in effect_table.groupby(['trajectory_id','objective','polarity']):
        top=group[group.kind=='top'];control=group[group.kind=='random']
        top_valid=top[top.valid];control_valid=control[control.valid]
        column='abs_delta_p_boundary_fit_10_50'
        item={'trajectory_id':int(index),'objective':objective,'arm':'nodes_only',
            'polarity':int(polarity),'top_valid':len(top_valid),'top_total':len(top),
            'control_valid':len(control_valid),'control_total':len(control),
            'top_delta_p':float(top_valid.delta_p_boundary_fit_10_50.iloc[0]) if len(top_valid) else np.nan,
            'top_abs_delta_p':float(top_valid[column].iloc[0]) if len(top_valid) else np.nan,
            'control_median_abs_delta_p':float(control_valid[column].median()) if len(control_valid) else np.nan,
            'top_beats_control_median_abs_delta_p':bool(top_valid[column].iloc[0]>control_valid[column].median())
                if len(top_valid) and len(control_valid) else None,
            'top_motion_valid':bool(top_valid.motion_valid.iloc[0]) if len(top_valid) else False,
            'control_motion_valid':int(control_valid.motion_valid.sum()),
            'top_boundary_curve_rms':float(top_valid.boundary_delta_ly_curve_rms.iloc[0])
                if len(top_valid) and bool(top_valid.motion_valid.iloc[0]) else np.nan,
            'control_median_boundary_curve_rms':float(control_valid.boundary_delta_ly_curve_rms.median())
                if len(control_valid) else np.nan,
            'top_boundary_shape_rms':float(top_valid.boundary_delta_ly_shape_rms.iloc[0])
                if len(top_valid) and bool(top_valid.motion_valid.iloc[0]) else np.nan,
            'control_median_boundary_shape_rms':float(control_valid.boundary_delta_ly_shape_rms.median())
                if len(control_valid) else np.nan}
        if objective=='inter':
            expected=direction['expectation'][str(index)]
            sign=expected['expected_away_sign'] if polarity==1 else expected['expected_toward_sign']
            item.update({'partner_id':expected['partner_id'],
                'partner_minus_source_p':expected['partner_minus_source_p'],'expected_sign':sign,
                'top_expected_signed_delta_p':float(top_valid.expected_signed_delta_p.iloc[0])
                    if len(top_valid) else np.nan,
                'top_sign_agrees':bool(top_valid.sign_agrees.iloc[0]) if len(top_valid) and sign else None,
                'control_sign_agrees':int(control_valid.sign_agrees.sum()) if len(control_valid) else 0,
                'top_beats_control_expected_signed':int((top_valid.expected_signed_delta_p.iloc[0]>
                    control_valid.expected_signed_delta_p).sum()) if len(top_valid) else 0})
        rows.append(item)
    return pd.DataFrame(rows)

def load_old(references):
    if references['frozen_designs_sha256']!=sha(OLD/'frozen_designs.json') or \
       references['frozen_selection_sha256']!=sha(OLD/'frozen_selection.json') or \
       references['physical_protocol_sha256']!=sha(OLD/'physical_protocol.json'):
        raise ValueError('Reused frozen joint10 provenance changed')
    completion_path=OLD/'physical_completion.json'
    if not completion_path.exists():
        raise RuntimeError('Joint10 final collector has not completed its geometry/baseline audit')
    completion=json.loads(completion_path.read_text())
    replay=json.loads((OLD/'baseline_replay.json').read_text())
    if completion['frozen_designs_sha256']!=references['frozen_designs_sha256'] or \
       completion['conditions_total']!=1380 or completion['baseline_total']!=10 or \
       set(map(int,replay))!=set(REUSED) or not all(value['valid'] for value in replay.values()):
        raise ValueError('Prior ten-network baseline/provenance audit is not valid')
    old_frozen=json.loads((OLD/'frozen_designs.json').read_text())
    design_map={d['design_id']:d for d in old_frozen['designs']}
    old_designs=[design_map[design_id] for design_id in references['reused_design_ids']]
    for design in old_designs:
        if sha(OLD/design['network_path'])!=design['network_sha256'] or \
           sha(OLD/design['script_path'])!=design['script_sha256']:
            raise ValueError(f'Prior frozen network changed {design["design_id"]}')
    results=pd.read_csv(OLD/'physical_results.csv')
    effects=pd.read_csv(OLD/'physical_effects.csv')
    curves=pd.read_csv(OLD/'physical_curves.csv')
    motion=pd.read_csv(OLD/'motion_grid_curves.csv')
    comparisons_old=pd.read_csv(OLD/'magnitude_motion_comparison.csv')
    results=results[results.arm=='nodes_only'].copy()
    effects=effects[effects.arm=='nodes_only'].copy()
    curves=curves[curves.arm=='nodes_only'].copy()
    comparisons_old=comparisons_old[comparisons_old.arm=='nodes_only'].copy()
    motion=motion[motion.condition_id.isin(effects.condition_id)].copy()
    if len(results)!=460 or len(effects)!=440 or len(comparisons_old)!=40 or \
       set(results.condition_id)!=set(references['reused_condition_ids']) or \
       set(results.trajectory_id)!=set(REUSED) or \
       any(not bool(value) for value in results[results.kind=='baseline'].valid):
        raise ValueError('Prior nodes-only results are incomplete or baseline invalid')
    return completion,results,effects,curves,motion,comparisons_old

def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    selection=json.loads((OUT/'frozen_selection.json').read_text())
    direction=json.loads((OUT/'direction_expectation.json').read_text())
    references=json.loads((OUT/'reused_joint10.json').read_text())
    if frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json') or \
       protocol['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
       protocol['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json') or \
       protocol['reused_joint10_sha256']!=sha(OUT/'reused_joint10.json') or \
       frozen['design_hash_aliases_sha256']!=sha(OUT/'design_hash_aliases.json') or \
       len(frozen['fresh_designs'])!=1350 or len(frozen['fresh_conditions'])!=1380 or \
       set(selection['fresh_ids'])!=set(FRESH):
        raise ValueError('Incomplete or changed frozen 30-network matrix')
    old_completion,old_rows,old_effects,old_curves,old_motion,old_comparisons=load_old(references)
    jobs={}
    for index in FRESH:
        batch_path=OUT/f'run_batch_{index:05d}.json'
        if not batch_path.exists():
            jobs[str(index)]=None
            continue
        batch=json.loads(batch_path.read_text())
        if batch['frozen_designs_sha256']!=sha(OUT/'frozen_designs.json') or \
           batch['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
           batch['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json') or \
           batch['fixed_side_indices']!=selection['original_fixed_side_indices'][str(index)]:
            raise ValueError(f'Fresh network {index} ran with changed frozen inputs')
        jobs[str(index)]=batch['job_id']
    manifest=json.loads(MANIFEST.read_text())
    designs={design['design_id']:design for design in frozen['fresh_designs']}
    old=old_module()
    outcomes={};curves=[]
    for design_id,design in designs.items():
        path=OUT/'runs'/design_id/'result.json'
        result=json.loads(path.read_text()) if path.exists() else {
            'design_id':design_id,'status':'failed','valid':False,'error':'Missing result.json'}
        physical_valid=bool(result.get('valid'))
        audit=old.geometry(design) if physical_valid else {
            'geometry_valid':False,'geometry_failure':'Physical run failed','geometry_frames_checked':0}
        result.update(audit)
        result['physical_valid']=physical_valid
        result['valid']=physical_valid and audit['geometry_valid']
        outcomes[design_id]=result
    replay={};baselines={}
    for index in FRESH:
        base=next(design for design in frozen['fresh_designs'] if design['trajectory_id']==index and design['kind']=='baseline')
        baselines[index]=outcomes[base['design_id']]
        replay[str(index)]=old.baseline_check(index,base['design_id'],manifest) if baselines[index]['physical_valid'] else {
            'trajectory_id':index,'design_id':base['design_id'],'valid':False,
            'error':baselines[index].get('error')}
    dump(OUT/'baseline_replay_fresh30.json',replay)
    rows=[];effects=[];motion_rows=[]
    for condition in frozen['fresh_conditions']:
        result=outcomes[condition['design_id']]
        index=condition['trajectory_id'];base=baselines[index]
        valid=bool(result['valid'] and base['valid'] and replay[str(index)]['valid'])
        row={**condition,
            'condition_id':f'{index}_{condition["objective"]}_nodes_only_{condition["kind"]}_{condition["trial"]}_{condition["polarity"]}',
            'network_sha256':designs[condition['design_id']]['network_sha256'],
            'status':result['status'],'physical_valid':result['physical_valid'],
            'geometry_valid':result['geometry_valid'],
            'geometry_frames_checked':result['geometry_frames_checked'],
            'baseline_replay_valid':replay[str(index)]['valid'],'valid':valid,
            'error':result.get('error') or result.get('geometry_failure') or
                (None if base['valid'] else 'Baseline geometry or physical run invalid') or
                (None if replay[str(index)]['valid'] else 'Baseline replay mismatch'),
            'trajectory_sha256':result.get('trajectory_sha256')}
        row.update({key:value for key,value in result.items() if key.startswith('p_') or
            key in ('frames_valid','frames_total','box_fit_valid_frames','box_fit_total_frames',
                    'boundary_fit_valid_frames','boundary_fit_total_frames')})
        rows.append(row)
        if result['physical_valid']:
            curve=pd.read_csv(OUT/result['curve_path'])
            if curve.frame.tolist()!=list(range(51)):
                raise ValueError(f'Incomplete curve {condition["design_id"]}')
            for key in ('condition_id','trajectory_id','objective','arm','kind','trial','polarity','design_id'):
                curve[key]=row[key]
            curve['valid']=valid;curves.append(curve)
        if condition['kind']=='baseline':
            continue
        effect={'condition_id':row['condition_id'],'trajectory_id':index,
            'objective':condition['objective'],'arm':'nodes_only',
            'kind':condition['kind'],'trial':condition['trial'],
            'polarity':condition['polarity'],'design_id':condition['design_id'],
            'valid':valid,'error':row['error'],'motion_valid':False,'motion_error':None,
            'delta_p_boundary_fit_10_50':np.nan,'abs_delta_p_boundary_fit_10_50':np.nan,
            **{f'{mode}_delta_ly_{metric}':np.nan for mode in ('boundary','box')
               for metric in ('curve_rms','shape_rms','endpoint_change','fitted_slope_change')}}
        if valid:
            for mode in ('boundary','box'):
                key=f'p_{mode}_fit_10_50'
                effect['delta_'+key]=result[key]-base[key]
                effect['abs_delta_'+key]=abs(effect['delta_'+key])
                for frame in ENDPOINTS:
                    endpoint=f'p_{mode}_endpoint_{frame}'
                    effect['delta_'+endpoint]=result[endpoint]-base[endpoint]
            edited=pd.read_csv(OUT/result['curve_path'])
            baseline=pd.read_csv(OUT/base['curve_path'])
            try:
                motion,grid_rows=old.motion_change(edited,baseline,row['condition_id'])
                effect.update(motion);motion_rows.extend(grid_rows)
                effect['motion_valid']=True
            except ValueError as error:
                effect['motion_error']=str(error)
        if condition['objective']=='inter':
            expected=direction['expectation'][str(index)]
            sign=expected['expected_away_sign'] if condition['polarity']==1 else expected['expected_toward_sign']
            effect['partner_id']=expected['partner_id']
            effect['partner_minus_source_p']=expected['partner_minus_source_p']
            effect['expected_sign']=sign
            effect['expected_signed_delta_p']=sign*effect['delta_p_boundary_fit_10_50'] if valid else np.nan
            effect['sign_agrees']=bool(effect['expected_signed_delta_p']>0) if valid and sign else None
        effects.append(effect)
    fresh_rows=pd.DataFrame(rows);fresh_effects=pd.DataFrame(effects)
    fresh_curves=pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()
    fresh_motion=pd.DataFrame(motion_rows)
    fresh_comparisons=comparisons(fresh_effects,direction)
    for table in (fresh_rows,fresh_effects,fresh_curves,fresh_motion,fresh_comparisons):
        table['cohort']='additional_development30'
    for table in (old_rows,old_effects,old_curves,old_motion,old_comparisons):
        table['cohort']='reused_inspected10'
    tables=((fresh_rows,old_rows,'physical_results'),
            (fresh_effects,old_effects,'physical_effects'),
            (fresh_curves,old_curves,'physical_curves'),
            (fresh_motion,old_motion,'motion_grid_curves'),
            (fresh_comparisons,old_comparisons,'magnitude_motion_comparison'))
    for new,prior,label in tables:
        new.to_csv(OUT/f'{label}_fresh30.csv',index=False)
        pd.concat([new,prior],ignore_index=True).to_csv(OUT/f'{label}_pooled40.csv',index=False)
    dump(OUT/'physical_completion.json',{'fresh_job_ids':jobs,
        'old_joint10_completion_sha256':sha(OLD/'physical_completion.json'),
        'old_joint10_baseline_replay_sha256':sha(OLD/'baseline_replay.json'),
        'fresh_designs_total':len(designs),
        'fresh_designs_valid':sum(value['valid'] for value in outcomes.values()),
        'fresh_conditions_total':len(fresh_rows),'fresh_conditions_valid':int(fresh_rows.valid.sum()),
        'fresh_motion_effects_total':len(fresh_effects),
        'fresh_motion_effects_valid':int(fresh_effects.motion_valid.sum()),
        'fresh_baseline_total':len(FRESH),'fresh_baseline_valid':sum(value['valid'] for value in replay.values()),
        'reused_designs_total':450,'reused_conditions_total':len(old_rows),
        'reused_conditions_valid':int(old_rows.valid.sum()),
        'pooled_design_entries_total':1800,'pooled_conditions_total':len(fresh_rows)+len(old_rows),
        'pooled_conditions_valid':int(fresh_rows.valid.sum()+old_rows.valid.sum()),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')})

if __name__=='__main__':
    main()
