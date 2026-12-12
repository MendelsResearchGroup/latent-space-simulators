"""Audit frozen stiffness_low intra/inter designs, directions, and full motion."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_physical import dump,parse_lammps_data,sha
from select_rc_node_geometry import original_atoms

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_stiffness_joint10'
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


def motion_change(edited: pd.DataFrame, baseline: pd.DataFrame, condition_id: str):
    """Compare frame-0-referenced motion on the observed common compression interval."""
    signals={};grids={};cmaxs=[]
    for label,curve in (('edited',edited),('baseline',baseline)):
        lx=curve.box_lx.to_numpy(float)
        compression=(lx[0]-lx)/lx[0]
        if len(compression)!=51 or not np.isfinite(compression).all() or \
           np.any(np.diff(compression)<=0) or compression[-1]<=0:
            raise ValueError(f'{label} compression is not strictly increasing through 51 frames')
        grids[label]=compression
        cmaxs.append(compression[-1])
        signals[label]={
            'boundary':curve.boundary_height.to_numpy(float)-float(curve.boundary_height.iloc[0]),
            'box':curve.box_ly.to_numpy(float)-float(curve.box_ly.iloc[0])}
        if any(not np.isfinite(signal).all() for signal in signals[label].values()):
            raise ValueError(f'{label} has nonfinite transverse motion')
    cmax=float(min(cmaxs))
    grid=np.linspace(0,cmax,51)
    output={'motion_common_compression_max':cmax}
    rows=[]
    for mode in ('boundary','box'):
        original=np.interp(grid,grids['baseline'],signals['baseline'][mode])
        edit=np.interp(grid,grids['edited'],signals['edited'][mode])
        difference=edit-original
        chord=difference-(grid/cmax)*difference[-1]
        output.update({f'{mode}_delta_ly_curve_rms':float(np.sqrt(np.mean(difference**2))),
            f'{mode}_delta_ly_shape_rms':float(np.sqrt(np.mean(chord**2))),
            f'{mode}_delta_ly_endpoint_change':float(difference[-1]),
            f'{mode}_delta_ly_fitted_slope_change':float(np.polyfit(grid,difference,1)[0])})
        rows.extend({'condition_id':condition_id,'motion_mode':mode,'grid_index':j,
            'compression':float(c),'baseline_delta_ly':float(o),'edited_delta_ly':float(e),
            'difference':float(d),'chord_removed_difference':float(r)}
            for j,(c,o,e,d,r) in enumerate(zip(grid,original,edit,difference,chord)))
    return output,rows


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
    if frozen['design_hash_aliases_sha256']!=sha(OUT/'design_hash_aliases.json') or \
       len(frozen['designs'])!=1330 or len(frozen['conditions'])!=1380 or set(selection['ids'])!=set(IDS):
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
        base=next(design for design in frozen['designs'] if design['trajectory_id']==index and design['kind']=='baseline')
        baselines[index]=outcomes[base['design_id']]
        replay[str(index)]=baseline_check(index,base['design_id'],manifest) if baselines[index]['physical_valid'] else {
            'trajectory_id':index,'design_id':base['design_id'],'valid':False,
            'error':baselines[index].get('error')}
    dump(OUT/'baseline_replay.json',replay)
    rows=[];effects=[];motion_rows=[]
    for condition in frozen['conditions']:
        result=outcomes[condition['design_id']]
        index=condition['trajectory_id'];base=baselines[index]
        valid=bool(result['valid'] and base['valid'] and replay[str(index)]['valid'])
        row={**condition,'condition_id':f'{index}_{condition["objective"]}_{condition["arm"]}_{condition["kind"]}_{condition["trial"]}_{condition["polarity"]}',
            'network_sha256':designs[condition['design_id']]['network_sha256'],
            'status':result['status'],'physical_valid':result['physical_valid'],
            'geometry_valid':result['geometry_valid'],'geometry_frames_checked':result['geometry_frames_checked'],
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
            'objective':condition['objective'],'arm':condition['arm'],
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
                motion,grid_rows=motion_change(edited,baseline,row['condition_id'])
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
    table=pd.DataFrame(rows);table.to_csv(OUT/'physical_results.csv',index=False)
    effect_table=pd.DataFrame(effects);effect_table.to_csv(OUT/'physical_effects.csv',index=False)
    (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()).to_csv(OUT/'physical_curves.csv',index=False)
    pd.DataFrame(motion_rows).to_csv(OUT/'motion_grid_curves.csv',index=False)
    comparisons=[]
    for (index,objective,arm,polarity),group in effect_table.groupby(['trajectory_id','objective','arm','polarity']):
        top=group[group.kind=='top'];control=group[group.kind=='random']
        top_valid=top[top.valid];control_valid=control[control.valid]
        absolute='abs_delta_p_boundary_fit_10_50'
        item={'trajectory_id':index,'objective':objective,'arm':arm,'polarity':polarity,
            'top_valid':len(top_valid),'top_total':len(top),
            'control_valid':len(control_valid),'control_total':len(control),
            'top_delta_p':float(top_valid.delta_p_boundary_fit_10_50.iloc[0]) if len(top_valid) else np.nan,
            'top_abs_delta_p':float(top_valid[absolute].iloc[0]) if len(top_valid) else np.nan,
            'control_median_abs_delta_p':float(control_valid[absolute].median()) if len(control_valid) else np.nan,
            'top_beats_control_median_abs_delta_p':bool(top_valid[absolute].iloc[0]>control_valid[absolute].median())
                if len(top_valid) and len(control_valid) else None,
            'top_motion_valid':bool(top_valid.motion_valid.iloc[0]) if len(top_valid) else False,
            'control_motion_valid':int(control_valid.motion_valid.sum()) if len(control_valid) else 0,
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
            expected_sign=expected['expected_away_sign'] if polarity==1 else expected['expected_toward_sign']
            item.update({'partner_id':expected['partner_id'],
                'partner_minus_source_p':expected['partner_minus_source_p'],
                'expected_sign':expected_sign,
                'top_expected_signed_delta_p':float(top_valid.expected_signed_delta_p.iloc[0]) if len(top_valid) else np.nan,
                'top_sign_agrees':(bool(top_valid.sign_agrees.iloc[0]) if len(top_valid) and
                    expected_sign else None),
                'control_sign_agrees':int(control_valid.sign_agrees.sum()) if len(control_valid) else 0,
                'top_beats_control_expected_signed':int((top_valid.expected_signed_delta_p.iloc[0]>
                    control_valid.expected_signed_delta_p).sum()) if len(top_valid) else 0})
        comparisons.append(item)
    pd.DataFrame(comparisons).to_csv(OUT/'magnitude_motion_comparison.csv',index=False)
    dump(OUT/'physical_completion.json',{'job_ids':jobs,'designs_total':len(designs),
        'designs_valid':sum(result['valid'] for result in outcomes.values()),
        'designs_physical_valid':sum(result['physical_valid'] for result in outcomes.values()),
        'conditions_total':len(rows),'conditions_valid':int(table.valid.sum()),
        'motion_effects_valid':int(effect_table.motion_valid.sum()),
        'motion_effects_total':len(effect_table),
        'baseline_valid':sum(value['valid'] for value in replay.values()),
        'baseline_total':len(IDS),'frozen_designs_sha256':sha(OUT/'frozen_designs.json')})

if __name__=='__main__':
    main()
