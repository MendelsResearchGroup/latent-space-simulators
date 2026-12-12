"""Collect all frozen designs, physical failures, replay parity and controls."""
from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_rc40_early')]
legacy_path=ROOT/'hpc/experiments/mini_temperature200_rc40_early/collect.py'
legacy_spec=importlib.util.spec_from_file_location('ae40_early_geometry_collector',legacy_path)
previous=importlib.util.module_from_spec(legacy_spec)
legacy_spec.loader.exec_module(previous)
from prepare_rc_physical import dump,sha
from rank_nodes import OUT as BASE,MANIFEST,IDS

OUT=BASE/'v2'

previous.OUT=OUT
ENDPOINTS=(5,10,20,30,40,50)


def baseline_check(index,design_id):
    manifest=json.loads(MANIFEST.read_text())
    record=manifest['datasets']['stiffness_low']['records'][index]
    original=torch.load(record['trajectory_path'],map_location='cpu',weights_only=False)[:51]
    positions=np.stack([graph.x[:,:2].numpy() for graph in original])
    boxes=np.asarray([[graph.box.x1,graph.box.x2,graph.box.y1,graph.box.y2] for graph in original])
    with np.load(OUT/'runs'/design_id/'trajectory_0_50.npz') as replay:
        pos=replay['positions'][:,:,:2];box=replay['boxes'][:,:4]
        steps=replay['steps'].tolist()
    if pos.shape!=positions.shape or box.shape!=boxes.shape or steps!=list(range(0,10001,200)):
        raise ValueError(f'Baseline replay shape/cadence mismatch {index}')
    p_error=float(np.max(np.abs(pos-positions)))
    b_error=float(np.max(np.abs(box-boxes)))
    return {'trajectory_id':index,'design_id':design_id,'position_max_abs':p_error,
        'box_max_abs':b_error,'frames_checked':51,'position_tolerance':1e-5,
        'box_tolerance':1e-10,'valid':p_error<=1e-5 and b_error<=1e-10,
        'trajectory_sha256':record['trajectory_sha256']}


def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    if frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json'):
        raise ValueError('Frozen protocol hash changed')
    if len(frozen['designs'])!=225 or len(frozen['conditions'])!=230:
        raise ValueError('Frozen matrix count changed')
    jobs={}
    for index in IDS:
        batch_path=OUT/f'run_batch_{index:05d}.json'
        if batch_path.exists():
            batch=json.loads(batch_path.read_text())
            if batch['frozen_designs_sha256']!=sha(OUT/'frozen_designs.json'):
                raise ValueError(f'Network {index} used changed frozen designs')
            jobs[str(index)]=batch['job_id']
        else:
            jobs[str(index)]=None
    designs={d['design_id']:d for d in frozen['designs']}
    outcomes={};curves=[]
    for design_id,design in designs.items():
        path=OUT/'runs'/design_id/'result.json'
        result=json.loads(path.read_text()) if path.exists() else {
            'design_id':design_id,'status':'failed','valid':False,'error':'Missing result.json'}
        physical_valid=bool(result.get('valid'))
        audit=previous.geometry(design) if physical_valid else {
            'geometry_valid':False,'geometry_failure':'Physical run failed','geometry_frames_checked':0}
        result.update(audit)
        result['physical_valid']=physical_valid
        result['valid']=physical_valid and audit['geometry_valid']
        outcomes[design_id]=result
    replay={}
    for index in IDS:
        base=next(d for d in frozen['designs'] if d['trajectory_id']==index and d['edit_count']==0)
        result=outcomes[base['design_id']]
        replay[str(index)]=baseline_check(index,base['design_id']) if result['physical_valid'] else {
            'trajectory_id':index,'design_id':base['design_id'],'valid':False,
            'error':result.get('error')}
    dump(OUT/'baseline_replay.json',replay)
    rows=[];effects=[]
    for condition in frozen['conditions']:
        result=outcomes[condition['design_id']]
        index=condition['trajectory_id'];baseline=next(outcomes[d['design_id']] for d in frozen['designs']
                    if d['trajectory_id']==index and d['edit_count']==0)
        valid=bool(result['valid'] and replay[str(index)]['valid'])
        row={**condition,'condition_id':f'{index}_{condition["objective"]}_{condition["kind"]}_{condition["trial"]}_{condition["polarity"]}',
             'network_sha256':designs[condition['design_id']]['network_sha256'],
             'status':result['status'],'physical_valid':result['physical_valid'],
             'geometry_valid':result['geometry_valid'],'geometry_frames_checked':result['geometry_frames_checked'],
             'baseline_replay_valid':replay[str(index)]['valid'],'valid':valid,
             'error':result.get('error') or result.get('geometry_failure') or
                (None if replay[str(index)]['valid'] else 'Baseline replay mismatch'),
             'trajectory_sha256':result.get('trajectory_sha256')}
        row.update({key:value for key,value in result.items() if key.startswith('p_') or
            key in ('frames_valid','frames_total','box_fit_valid_frames','box_fit_total_frames',
                    'boundary_fit_valid_frames','boundary_fit_total_frames')})
        rows.append(row)
        if result['physical_valid']:
            curve=pd.read_csv(OUT/result['curve_path'])
            if curve.frame.tolist()!=list(range(51)):
                raise ValueError(f'Incomplete physical curve {condition["design_id"]}')
            for key in ('condition_id','trajectory_id','objective','kind','trial','polarity','design_id'):
                curve[key]=row[key]
            curve['valid']=valid;curves.append(curve)
        if condition['kind']=='baseline':
            continue
        effect={'condition_id':row['condition_id'],'trajectory_id':index,'objective':condition['objective'],
                'kind':condition['kind'],'trial':condition['trial'],'polarity':condition['polarity'],
                'design_id':condition['design_id'],'valid':valid,'error':row['error']}
        if valid:
            for mode in ('boundary','box'):
                key=f'p_{mode}_fit_10_50'
                effect['delta_'+key]=result[key]-baseline[key]
                effect['abs_delta_'+key]=abs(effect['delta_'+key])
                for frame in ENDPOINTS:
                    endpoint=f'p_{mode}_endpoint_{frame}'
                    effect['delta_'+endpoint]=result[endpoint]-baseline[endpoint]
            edited=pd.read_csv(OUT/result['curve_path'])
            base_curve=pd.read_csv(OUT/baseline['curve_path'])
            difference=edited['delta_ly'].to_numpy()-base_curve['delta_ly'].to_numpy()
            effect['delta_ly_motion_shift_rms_0_50']=float(np.sqrt(np.mean((difference-difference[0])**2)))
        effects.append(effect)
    table=pd.DataFrame(rows);table.to_csv(OUT/'physical_results.csv',index=False)
    effect_table=pd.DataFrame(effects);effect_table.to_csv(OUT/'physical_effects.csv',index=False)
    (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()).to_csv(OUT/'physical_curves.csv',index=False)
    summary=[]
    for (index,objective,polarity),group in effect_table.groupby(['trajectory_id','objective','polarity']):
        top=group[group.kind=='top'];random=group[group.kind=='random']
        metric='abs_delta_p_boundary_fit_10_50';rms='delta_ly_motion_shift_rms_0_50'
        top_valid=top[top.valid];random_valid=random[random.valid]
        summary.append({'trajectory_id':index,'objective':objective,'polarity':polarity,
            'top_valid':len(top_valid),'top_total':len(top),'random_valid':len(random_valid),
            'random_total':len(random),'top_abs_delta_p':float(top_valid[metric].iloc[0]) if len(top_valid) else np.nan,
            'random_median_abs_delta_p':float(random_valid[metric].median()) if len(random_valid) else np.nan,
            'top_delta_ly_rms':float(top_valid[rms].iloc[0]) if len(top_valid) else np.nan,
            'random_median_delta_ly_rms':float(random_valid[rms].median()) if len(random_valid) else np.nan,
            'top_beats_random_abs_p':int((top_valid[metric].iloc[0]>random_valid[metric]).sum()) if len(top_valid) else 0,
            'top_beats_random_delta_ly_rms':int((top_valid[rms].iloc[0]>random_valid[rms]).sum()) if len(top_valid) else 0})
    pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
    dump(OUT/'physical_completion.json',{'job_ids':jobs,'designs_total':len(designs),
        'designs_valid':sum(r['valid'] for r in outcomes.values()),
        'designs_physical_valid':sum(r['physical_valid'] for r in outcomes.values()),
        'conditions_total':len(rows),'conditions_valid':int(table.valid.sum()),
        'baseline_valid':sum(v['valid'] for v in replay.values()),'baseline_total':len(IDS),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')})


if __name__=='__main__':
    main()
