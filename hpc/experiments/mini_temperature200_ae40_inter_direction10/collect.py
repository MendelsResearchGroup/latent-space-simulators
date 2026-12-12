"""Audit all ten networks and score frozen nominal partner-p directions."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_physical import dump,parse_lammps_data,sha
from select_rc_node_geometry import original_atoms

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_inter_direction10'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
IDS=tuple(range(81,91))
ENDPOINTS=(5,10,20,30,40,50)


def geometry(design):
    path=OUT/'runs'/design['design_id']/'trajectory_0_50.npz'
    if not path.exists():
        return {'geometry_valid':False,'geometry_failure':'No saved trajectory','geometry_frames_checked':0}
    with np.load(path) as data:
        positions=data['positions'][:,:,:2];boxes=data['boxes'][:,:4]
    lines=(OUT/design['network_path']).read_text().splitlines(keepends=True)
    _,bonds=parse_lammps_data(lines)
    reference,_=original_atoms(lines,positions.shape[1])
    edges=np.asarray(list(bonds),dtype=int).T
    initial_box=np.asarray([boxes[0,1]-boxes[0,0],boxes[0,3]-boxes[0,2]])
    planar=PlanarConstraints(reference,edges,initial_box,.05)
    for frame,(position,bounds) in enumerate(zip(positions,boxes)):
        box=np.asarray([bounds[1]-bounds[0],bounds[3]-bounds[2]])
        planar.box=box
        planar.shifts=np.asarray(list(product((-1,0,1),repeat=2)))*box
        winding=np.round((position[planar.edges[:,1]]-position[planar.edges[:,0]])/box)
        if np.any(winding!=planar.images):
            return {'geometry_valid':False,'geometry_failure':'Periodic edge winding changed',
                    'geometry_first_bad_frame':frame,'geometry_frames_checked':frame+1}
        bad=planar.violating_pairs(position,enforce_clearance=False)
        if len(bad):
            return {'geometry_valid':False,'geometry_failure':'Physical spring crossing or overlap',
                    'geometry_first_bad_frame':frame,'geometry_bad_pair_count':len(bad),
                    'geometry_frames_checked':frame+1}
    return {'geometry_valid':True,'geometry_failure':None,'geometry_frames_checked':51}


def baseline_check(index,design_id,manifest):
    record=manifest['datasets']['stiffness_low']['records'][index]
    original=torch.load(record['trajectory_path'],map_location='cpu',weights_only=False)[:51]
    positions=np.stack([graph.x[:,:2].numpy() for graph in original])
    boxes=np.asarray([[graph.box.x1,graph.box.x2,graph.box.y1,graph.box.y2] for graph in original])
    with np.load(OUT/'runs'/design_id/'trajectory_0_50.npz') as replay:
        pos=replay['positions'][:,:,:2];box=replay['boxes'][:,:4]
        steps=replay['steps'].tolist()
    if pos.shape!=positions.shape or box.shape!=boxes.shape or steps!=list(range(0,10001,200)):
        raise ValueError(f'Baseline replay shape/cadence mismatch {index}')
    position_error=float(np.max(np.abs(pos-positions)))
    box_error=float(np.max(np.abs(box-boxes)))
    return {'trajectory_id':index,'design_id':design_id,'position_max_abs':position_error,
        'box_max_abs':box_error,'frames_checked':51,'position_tolerance':1e-5,
        'box_tolerance':1e-10,'valid':position_error<=1e-5 and box_error<=1e-10,
        'trajectory_sha256':record['trajectory_sha256']}


def main():
    torch.set_num_threads(1)
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    protocol=json.loads((OUT/'physical_protocol.json').read_text())
    selection=json.loads((OUT/'frozen_selection.json').read_text())
    direction=json.loads((OUT/'direction_expectation.json').read_text())
    if frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json') or \
       protocol['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
       protocol['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json'):
        raise ValueError('Frozen provenance changed')
    if len(frozen['designs'])!=230 or len(frozen['conditions'])!=230 or set(selection['ids'])!=set(IDS):
        raise ValueError('Incomplete frozen matrix')
    jobs={}
    for index in IDS:
        path=OUT/f'run_batch_{index:05d}.json'
        if path.exists():
            batch=json.loads(path.read_text())
            if batch['frozen_designs_sha256']!=sha(OUT/'frozen_designs.json') or \
               batch['selection_sha256']!=sha(OUT/'frozen_selection.json') or \
               batch['direction_expectation_sha256']!=sha(OUT/'direction_expectation.json') or \
               batch['fixed_side_indices']!=selection['original_fixed_side_indices'][str(index)]:
                raise ValueError(f'Network {index} used changed frozen inputs')
            jobs[str(index)]=batch['job_id']
        else:
            jobs[str(index)]=None
    manifest=json.loads(MANIFEST.read_text())
    designs={design['design_id']:design for design in frozen['designs']}
    outcomes={};curves=[]
    for design_id,design in designs.items():
        path=OUT/'runs'/design_id/'result.json'
        result=json.loads(path.read_text()) if path.exists() else {
            'design_id':design_id,'status':'failed','valid':False,'error':'Missing result.json'}
        physical_valid=bool(result.get('valid'))
        audit=geometry(design) if physical_valid else {
            'geometry_valid':False,'geometry_failure':'Physical run failed','geometry_frames_checked':0}
        result.update(audit)
        result['physical_valid']=physical_valid
        result['valid']=physical_valid and audit['geometry_valid']
        outcomes[design_id]=result
    replay={};baselines={}
    for index in IDS:
        base=next(design for design in frozen['designs'] if design['trajectory_id']==index and design['edit_count']==0)
        baselines[index]=outcomes[base['design_id']]
        replay[str(index)]=baseline_check(index,base['design_id'],manifest) if baselines[index]['physical_valid'] else {
            'trajectory_id':index,'design_id':base['design_id'],'valid':False,
            'error':baselines[index].get('error')}
    dump(OUT/'baseline_replay.json',replay)
    rows=[];effects=[]
    for condition in frozen['conditions']:
        result=outcomes[condition['design_id']]
        index=condition['trajectory_id'];base=baselines[index]
        valid=bool(result['valid'] and replay[str(index)]['valid'])
        row={**condition,'condition_id':f'{index}_inter_{condition["kind"]}_{condition["trial"]}_{condition["polarity"]}',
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
                raise ValueError(f'Incomplete curve {condition["design_id"]}')
            for key in ('condition_id','trajectory_id','objective','kind','trial','polarity','design_id'):
                curve[key]=row[key]
            curve['valid']=valid;curves.append(curve)
        if condition['kind']=='baseline':
            continue
        expectation=direction['expectation'][str(index)]
        expected_sign=expectation['expected_away_sign'] if condition['polarity']==1 else expectation['expected_toward_sign']
        effect={'condition_id':row['condition_id'],'trajectory_id':index,
            'objective':'inter','kind':condition['kind'],'trial':condition['trial'],
            'polarity':condition['polarity'],'design_id':condition['design_id'],
            'partner_id':expectation['partner_id'],'partner_minus_source_p':expectation['partner_minus_source_p'],
            'expected_sign':expected_sign,'valid':valid,'error':row['error']}
        if valid:
            for mode in ('boundary','box'):
                key=f'p_{mode}_fit_10_50'
                effect['delta_'+key]=result[key]-base[key]
                effect['abs_delta_'+key]=abs(effect['delta_'+key])
                for frame in ENDPOINTS:
                    endpoint=f'p_{mode}_endpoint_{frame}'
                    effect['delta_'+endpoint]=result[endpoint]-base[endpoint]
            effect['expected_signed_delta_p']=expected_sign*effect['delta_p_boundary_fit_10_50']
            effect['sign_agrees']=bool(effect['expected_signed_delta_p']>0) if expected_sign else None
            edited=pd.read_csv(OUT/result['curve_path'])
            baseline=pd.read_csv(OUT/base['curve_path'])
            difference=edited['delta_ly'].to_numpy()-baseline['delta_ly'].to_numpy()
            effect['delta_ly_motion_shift_rms_0_50']=float(np.sqrt(np.mean((difference-difference[0])**2)))
        effects.append(effect)
    table=pd.DataFrame(rows);table.to_csv(OUT/'physical_results.csv',index=False)
    effect_table=pd.DataFrame(effects);effect_table.to_csv(OUT/'physical_effects.csv',index=False)
    (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()).to_csv(OUT/'physical_curves.csv',index=False)
    comparisons=[]
    for (index,polarity),group in effect_table.groupby(['trajectory_id','polarity']):
        top=group[group.kind=='top'];control=group[group.kind=='random']
        top_valid=top[top.valid];control_valid=control[control.valid]
        signed='expected_signed_delta_p';absolute='abs_delta_p_boundary_fit_10_50'
        comparisons.append({'trajectory_id':index,'polarity':polarity,
            'partner_id':direction['expectation'][str(index)]['partner_id'],
            'partner_minus_source_p':direction['expectation'][str(index)]['partner_minus_source_p'],
            'expected_sign':int(top.expected_sign.iloc[0]),
            'top_valid':len(top_valid),'top_total':len(top),
            'control_valid':len(control_valid),'control_total':len(control),
            'top_delta_p':float(top_valid.delta_p_boundary_fit_10_50.iloc[0]) if len(top_valid) else np.nan,
            'top_expected_signed_delta_p':float(top_valid[signed].iloc[0]) if len(top_valid) else np.nan,
            'top_sign_agrees':bool(top_valid.sign_agrees.iloc[0]) if len(top_valid) else None,
            'control_sign_agrees':int(control_valid.sign_agrees.sum()),
            'top_beats_control_expected_signed':int((top_valid[signed].iloc[0]>control_valid[signed]).sum()) if len(top_valid) else 0,
            'top_abs_delta_p':float(top_valid[absolute].iloc[0]) if len(top_valid) else np.nan,
            'control_median_abs_delta_p':float(control_valid[absolute].median()) if len(control_valid) else np.nan})
    pd.DataFrame(comparisons).to_csv(OUT/'direction_comparison.csv',index=False)
    dump(OUT/'physical_completion.json',{'job_ids':jobs,'designs_total':len(designs),
        'designs_valid':sum(result['valid'] for result in outcomes.values()),
        'designs_physical_valid':sum(result['physical_valid'] for result in outcomes.values()),
        'conditions_total':len(rows),'conditions_valid':int(table.valid.sum()),
        'baseline_valid':sum(value['valid'] for value in replay.values()),
        'baseline_total':len(IDS),'frozen_designs_sha256':sha(OUT/'frozen_designs.json')})

if __name__=='__main__':
    main()
