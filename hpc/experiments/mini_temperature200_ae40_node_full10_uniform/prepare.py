"""Freeze both node_low objectives with uniform random controls before LAMMPS."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
FIXED_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2'
LARGER_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_larger'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR_CODE)]
from prepare_rc_physical import dump,sha
from graph_utils import directional_side_indices_from_box
from source import read_network

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

prior=module('ae40_intra_prior_prepare',PRIOR_CODE/'prepare.py')
fixed=module('ae40_intra_fixed_geometry',FIXED_CODE/'prepare.py')
larger=module('ae40_intra_larger_moves',LARGER_CODE/'prepare.py')

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_full10_uniform'
STAGE=ROOT/'notebooks/results/mini_temperature200_ae40_node_full10/stage1'
PRIOR_RANK=ROOT/'hpc/experiments/mini_temperature200_ae40_node_full10/rank.py'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
IDS=tuple(range(81,91))
TRIALS=10
RADIUS_FRACTION=.05
MIN_FACTOR=.2
FACTORS=tuple(2.0**(-j) for j in range(17))
RANDOM_SEED=20261007
CAL=tuple(range(60,80))

def original_p(index,manifest):
    record=manifest['datasets']['node_low']['records'][index]
    if sha(Path(record['trajectory_path']))!=record['trajectory_sha256']:
        raise ValueError(f'Original trajectory hash mismatch {index}')
    trajectory=torch.load(record['trajectory_path'],map_location='cpu',weights_only=False)
    sides=directional_side_indices_from_box(trajectory[0],quantile=.1)
    early=module('node_full_early_measure',ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py')
    frames=[{'step':int(graph.time),'positions':graph.x.numpy(),
             'box':np.asarray([graph.box.x1,graph.box.x2,graph.box.y1,graph.box.y2])}
            for graph in trajectory[:51]]
    metrics,*_=early.measure(frames,sides)
    return metrics['p_boundary_fit_10_50'],{name:list(map(int,values)) for name,values in sides.items()}


def selection_for(info,index):
    directory=STAGE/f'network_{index:05d}'
    stage_path=directory/'selection.json';gradient_path=directory/'node_gradients.csv'
    receipt=json.loads((OUT/'job_ledger.json').read_text())['reused_rankings'][str(index)]
    if sha(stage_path)!=receipt['selection_sha256'] or sha(gradient_path)!=receipt['gradient_csv_sha256']:
        raise ValueError(f'Reused frozen rank artifact changed {index}')
    stage=json.loads(stage_path.read_text())
    if stage['trajectory_id']!=index or stage['source']!='node_low' or \
       stage['model_sha256']!=sha(MODEL/'ae.pt') or \
       stage['network_sha256']!=sha(info['network']) or \
       stage['trajectory_sha256']!=info['record']['trajectory_sha256'] or \
       stage['calibration_ids']!=list(CAL) or \
       max(stage['zero_edit_parity'].values())>1e-5 or \
       any(sum(item['within_tolerance'] for item in stage['finite_difference'][obj]['ladder'])<2
           for obj in ('intra','inter')):
        raise ValueError(f'Rank/provenance mismatch {index}')
    data=pd.read_csv(gradient_path)
    movable=np.flatnonzero(~info['fixed'].numpy())
    count=math.ceil(.05*len(movable))
    if set(data.objective.unique())!={'intra','inter'} or len(data)!=2*len(info['atoms']) or \
       stage['top_count']!=count:
        raise ValueError(f'Rank row/fixed-node mismatch {index}')
    groups={};tops={}
    for objective in ('intra','inter'):
        part=data[data.objective==objective]
        if part.node_id.tolist()!=list(range(len(info['atoms']))) or \
           part.fixed.to_numpy(bool).tolist()!=info['fixed'].numpy().tolist():
            raise ValueError(f'Rank row/fixed mismatch {index}/{objective}')
        order=part.loc[~part.fixed].sort_values(['score','node_id'],ascending=[False,True]).head(count)
        vectors=order[['signed_gradient_x','signed_gradient_y']].to_numpy(float)
        norms=np.linalg.norm(vectors,axis=1)
        if not np.isfinite(vectors).all() or not np.isfinite(order.score).all() or np.any(norms<=0):
            raise ValueError(f'Invalid selected gradient {index}/{objective}')
        max_norm=float(norms.max())
        tops[objective]=[{'node_id':int(node),'score':float(score),
            'signed_gradient_xy':vector.tolist(),'direction_xy':(vector/max_norm).tolist(),
            'gradient_norm':float(norm),'relative_displacement_magnitude':float(norm/max_norm)}
            for node,score,vector,norm in zip(order.node_id,order.score,vectors,norms)]
    rng=random.Random(RANDOM_SEED+index)
    selected_union={row['node_id'] for objective in ('intra','inter') for row in tops[objective]}
    eligible=[int(node) for node in movable if node not in selected_union]
    if len(eligible)<count:
        raise ValueError(f'Uniform control population too small {index}: {len(eligible)}<{count}')
    for objective in ('intra','inter'):
        draws=[];seen=set()
        for trial in range(TRIALS):
            for attempt in range(100000):
                group=rng.sample(eligible,count)
                signature=frozenset(group)
                if signature not in seen: break
            else: raise ValueError(f'Cannot draw ten distinct uniform control groups {index}/{objective}')
            seen.add(signature);draws.append(group)
        groups[objective]={'top_nodes':tops[objective],'eligible_node_ids':eligible,
            'excluded_union_top_node_ids':sorted(selected_union),'random_trials':draws,
            'random_seed':RANDOM_SEED+index,'sampling':'uniform without replacement per group; unique unordered groups; ordered vectors transplanted slotwise'}
    return groups, \
           {'gradient_csv_sha256':sha(gradient_path),'stage1_selection_sha256':sha(stage_path),
            'movable_count':len(movable),'top_count':count,'nearest_partner_id':stage['nearest_partner_id']}


def stage_all(manifest):
    info={index:read_network(index,manifest) for index in IDS}
    selection={};metadata={};attempts={};factors={}
    for index in IDS:
        groups,meta=selection_for(info[index],index)
        selection[index]=groups;metadata[index]=meta
        radius=RADIUS_FRACTION*float(np.mean([row[2] for row in info[index]['coeff'].values()]))
        checks=[];factor=None
        for candidate in FACTORS:
            failures=[]
            for objective in ('intra','inter'):
                for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                    for polarity in (-1,1):
                        moves=larger.moves_for(groups,objective,kind,trial,polarity,radius*candidate)
                        valid,reason=fixed.feasible_fixed_sides(info[index],moves)
                        if not valid: failures.append([objective,kind,trial,polarity,reason])
            checks.append({'factor':candidate,'failures':failures})
            if not failures:
                factor=candidate;break
        attempts[index]=checks;factors[index]=factor
        if factor is None or factor<MIN_FACTOR:
            raise ValueError(f'Geometry factor {factor} below {MIN_FACTOR} for {index}; no designs frozen')
    return info,selection,metadata,attempts,factors


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Designs already frozen')
    torch.set_num_threads(4)
    manifest=json.loads(MANIFEST.read_text())
    if any(index not in manifest['split']['heldout_development'] for index in IDS) or \
       set(IDS)&{80,95,106,115,119}:
        raise ValueError('Cohort is not the declared unused held-out IDs')
    info,selection,metadata,attempts,factors=stage_all(manifest)
    p={};measured_sides={}
    for index in sorted(set(IDS)|{metadata[i]['nearest_partner_id'] for i in IDS}):
        p[index],measured_sides[index]=original_p(index,manifest)
    sides={str(index):{name:list(map(int,values)) for name,values in info[index]['sides'].items()}
           for index in IDS}
    for index in IDS:
        if any(sorted(sides[str(index)][name])!=sorted(measured_sides[index][name])
               for name in sides[str(index)]):
            raise ValueError(f'Original measurement sides changed {index}')
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'geometry_attempts.json',{str(i):v for i,v in attempts.items()})
    expectation={str(index):{'partner_id':metadata[index]['nearest_partner_id'],
        'source_p_boundary_fit_10_50':p[index],
        'partner_p_boundary_fit_10_50':p[metadata[index]['nearest_partner_id']],
        'partner_minus_source_p':p[metadata[index]['nearest_partner_id']]-p[index],
        'expected_toward_sign':int(np.sign(p[metadata[index]['nearest_partner_id']]-p[index])),
        'expected_away_sign':int(-np.sign(p[metadata[index]['nearest_partner_id']]-p[index])),
        'source_side_indices':measured_sides[index],
        'source_trajectory_sha256':info[index]['record']['trajectory_sha256'],
        'partner_trajectory_sha256':manifest['datasets']['node_low']['records'][metadata[index]['nearest_partner_id']]['trajectory_sha256']}
        for index in IDS}
    dump(OUT/'direction_expectation.json',{'estimator':'original fixed-side boundary strain intercept OLS frames10..50, -slope_y/slope_x',
        'uses_p_for_selection':False,'model_direction':'source z0 minus nearest node_low calibration z0; + away, - toward',
        'expectation':expectation,'source_and_partner_p':{str(i):value for i,value in p.items()}})
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];amplitudes={}
    for index in IDS:
        source=info[index];groups=selection[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        radius=RADIUS_FRACTION*mean_rest
        amplitudes[str(index)]={'mean_original_rest_length':mean_rest,
            'requested_max_displacement':radius,'achieved_max_displacement':radius*factors[index],
            'geometry_factor':factors[index],'selected_count':metadata[index]['top_count'],
            'movable_count':metadata[index]['movable_count'],
            'objectives':{objective:{'requested_selected_rms_displacement':float(radius*np.sqrt(np.mean(
                [row['relative_displacement_magnitude']**2 for row in groups[objective]['top_nodes']]))),
                'achieved_selected_rms_displacement':float(radius*factors[index]*np.sqrt(np.mean(
                [row['relative_displacement_magnitude']**2 for row in groups[objective]['top_nodes']]))) }
                for objective in ('intra','inter')}}
        for objective,kind,trial,polarity in [('baseline','baseline',-1,0)]+[
            (objective,kind,trial,polarity) for objective in ('intra','inter')
            for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]
            for polarity in (-1,1)]:
                moves=[] if kind=='baseline' else larger.moves_for(groups,objective,kind,trial,polarity,radius*factors[index])
                design_id=f'node_low_{index:05d}_{sum(d["trajectory_id"]==index for d in designs):03d}'
                directory=inputs/design_id;directory.mkdir()
                if kind=='baseline':
                    data=source['network'].read_bytes();node_changes=[];spring_changes=[]
                else:
                    lines,node_changes,spring_changes=prior.edited_file(source,moves)
                    data=''.join(lines).encode()
                network=directory/'network.lmp';network.write_bytes(data)
                script=directory/'in.compression'
                script_text=source['script'].read_text()
                if script_text.count('run 299800')!=1: raise ValueError(f'Unexpected compression script {index}')
                script.write_text(script_text.replace('run 299800','run 10000'))
                designs.append({'design_id':design_id,'source':'node_low','trajectory_id':index,
                    'network_path':str(network.relative_to(OUT)),'network_sha256':sha(network),
                    'script_path':str(script.relative_to(OUT)),'script_sha256':sha(script),
                    'node_changes':node_changes,'spring_changes':spring_changes,'edit_count':len(node_changes)})
                if kind!='baseline':
                    conditions.append({'source':'node_low','trajectory_id':index,'objective':objective,
                        'kind':kind,'trial':trial,'polarity':polarity,'design_id':design_id,
                        'node_ids':[node for node,_ in moves],
                        'delta_xy':[vector.tolist() for _,vector in moves]})
    if len(designs)!=450 or len(conditions)!=440:
        raise ValueError(f'Incomplete freeze {len(designs)} designs/{len(conditions)} conditions')
    baseline={index:next(d for d in designs if d['trajectory_id']==index and d['edit_count']==0)
              for index in IDS}
    conditions.extend({'source':'node_low','trajectory_id':index,'objective':objective,
        'kind':'baseline','trial':-1,'polarity':0,'design_id':baseline[index]['design_id'],
        'node_ids':[],'delta_xy':[]} for index in IDS for objective in ('intra','inter'))
    if len(conditions)!=460: raise ValueError('Expected 460 condition rows')
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'ids':IDS,
        'requested_top_fraction_of_movable':.05,'requested_max_displacement_fraction_mean_rest':RADIUS_FRACTION,
        'minimum_allowed_geometry_factor':MIN_FACTOR,'objectives':['intra','inter'],
        'original_fixed_side_indices':sides,
        'constraint_change':'Original boundary sides fixed; no re-quantiling rejection; all physical/model length/separation/planar/path/box checks retained',
        'control_rule':'Ten uniform random movable-node groups per objective, sampled without replacement within each group; exclude union of intra/inter tops; reject duplicate unordered groups only; no degree/margin matching or geometry resampling; top vectors transplanted slotwise; RNG seed 20261007+ID',
        'gradient_route':'anchored double AE with float64 normalized_delta/compact_stored packing; intra frames1/5/10/20/50 mean gradient norm and signed mean; inter z0-away nearest node_low calibration60–79; physical original per-edge w=K*L0 conserved',
        'source_gradients':{str(i):v for i,v in metadata.items()},
        'selection':{str(i):v for i,v in selection.items()},'amplitudes':amplitudes,
        'prepare_sha256':sha(Path(__file__)),'reused_rank_sha256':sha(PRIOR_RANK),
        'reused_stage1_root':str(STAGE),
        'fixed_geometry_helper_sha256':sha(FIXED_CODE/'prepare.py'),
        'larger_moves_helper_sha256':sha(LARGER_CODE/'prepare.py'),
        'prior_export_helper_sha256':sha(PRIOR_CODE/'prepare.py')})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):info[i]['record']['thermal_seed'] for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'standalone_baselines':'Ten original baseline designs rerun for independent replay; no prior physical artifacts reused',
        'endpoints':[5,10,20,30,40,50],
        'primary':'Both-objective absolute fixed-original-side fitted p change frames10–50 versus matched controls; inter both-sign direction versus frozen source/partner expectation, source-wise all valid/total',
        'secondary':'full boundary DeltaLy versus positive GT-box compression on pairwise common grid; RMS full curve, RMS endpoint-chord-removed difference, endpoint and fitted slope changes; GT-box DeltaLy secondary',
        'compression_grid':'For every edit/baseline pair, c=(Lx0-Lxt)/Lx0, 51 points on [0,min(c_edit_end,c_baseline_end)] with monotone observed c and no extrapolation',
        'mechanics':'original w=K*L0 conserved per incident edge; Knew=w/L0new; original topology/box/angles/mass/thermal script otherwise',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'direction_expectation_sha256':sha(OUT/'direction_expectation.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),'script':sha(info[i]['script']),
            'trajectory':info[i]['record']['trajectory_sha256'],
            'thermal_seed':info[i]['record']['thermal_seed'],
            'original_w_max_abs_from_one':info[i]['original_w_max_abs_from_one']} for i in IDS}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'designs':len(designs),'conditions':len(conditions),
        'factors':{str(i):v for i,v in factors.items()},
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)

if __name__=='__main__':
    main()
