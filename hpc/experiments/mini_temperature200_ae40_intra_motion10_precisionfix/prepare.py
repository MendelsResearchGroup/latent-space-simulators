"""Freeze ten within-trajectory node-edit matrices before LAMMPS."""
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

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

prior=module('ae40_intra_prior_prepare',PRIOR_CODE/'prepare.py')
fixed=module('ae40_intra_fixed_geometry',FIXED_CODE/'prepare.py')
larger=module('ae40_intra_larger_moves',LARGER_CODE/'prepare.py')

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_intra_motion10_precisionfix'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
IDS=tuple(range(81,91))
TRIALS=10
RADIUS_FRACTION=.05
MIN_FACTOR=.2
FACTORS=tuple(2.0**(-j) for j in range(17))
RANDOM_SEED=20261007


def selection_for(info,index):
    directory=OUT/'stage1'/f'network_{index:05d}'
    stage_path=directory/'selection.json';gradient_path=directory/'node_gradients.csv'
    stage=json.loads(stage_path.read_text())
    if stage['trajectory_id']!=index or stage['model_sha256']!=sha(MODEL/'ae.pt') or \
       stage['network_sha256']!=sha(info['network']) or \
       stage['trajectory_sha256']!=info['record']['trajectory_sha256']:
        raise ValueError(f'Rank/provenance mismatch {index}')
    data=pd.read_csv(gradient_path)
    movable=np.flatnonzero(~info['fixed'].numpy())
    count=math.ceil(.05*len(movable))
    if data.objective.unique().tolist()!=['intra'] or len(data)!=len(info['atoms']) or \
       data.node_id.tolist()!=list(range(len(info['atoms']))) or \
       data.fixed.to_numpy(bool).tolist()!=info['fixed'].numpy().tolist() or \
       stage['top_count']!=count:
        raise ValueError(f'Rank row/fixed-node mismatch {index}')
    order=data.loc[~data.fixed].sort_values(['score','node_id'],ascending=[False,True]).head(count)
    vectors=order[['signed_gradient_x','signed_gradient_y']].to_numpy(float)
    norms=np.linalg.norm(vectors,axis=1)
    if not np.isfinite(vectors).all() or not np.isfinite(order.score).all() or np.any(norms<=0):
        raise ValueError(f'Invalid selected gradient {index}')
    max_norm=float(norms.max())
    top=[{'node_id':int(node),'score':float(score),
          'signed_gradient_xy':vector.tolist(),'direction_xy':(vector/max_norm).tolist(),
          'gradient_norm':float(norm),'relative_displacement_magnitude':float(norm/max_norm)}
         for node,score,vector,norm in zip(order.node_id,order.score,vectors,norms)]
    rng=random.Random(RANDOM_SEED+index)
    selected={row['node_id'] for row in top}
    pools=[];metadata=[]
    for row in top:
        target=row['node_id']
        candidates=sorted((node for node in range(len(info['atoms'])) if not info['fixed'][node]
            and node not in selected and info['degree'][node]==info['degree'][target]),
            key=lambda node:(abs(info['margin'][node]-info['margin'][target]),node))
        if not candidates:
            raise ValueError(f'No exact-degree control pool {index}/{target}')
        pool=candidates[:TRIALS];pools.append(pool)
        metadata.append([{'node_id':node,'degree':int(info['degree'][node]),
            'boundary_margin_fraction':float(info['margin'][node]),
            'absolute_margin_difference':float(abs(info['margin'][node]-info['margin'][target]))}
            for node in pool])
    groups=[];seen=set()
    for trial in range(TRIALS):
        for attempt in range(100000):
            group=tuple(rng.choice(pool) for pool in pools)
            if len(set(group))==count and group not in seen:
                break
        else:
            raise ValueError(f'Cannot draw ten distinct exact-degree control groups {index}')
        seen.add(group);groups.append(list(group))
    return {'intra':{'top_nodes':top,'control_pools':metadata,
                     'pool_sizes':[len(pool) for pool in pools],'random_trials':groups}}, \
           {'gradient_csv_sha256':sha(gradient_path),'stage1_selection_sha256':sha(stage_path),
            'movable_count':len(movable),'top_count':count}


def stage_all(manifest):
    info={index:prior.read_network(index,manifest) for index in IDS}
    selection={};metadata={};attempts={};factors={}
    for index in IDS:
        groups,meta=selection_for(info[index],index)
        selection[index]=groups;metadata[index]=meta
        radius=RADIUS_FRACTION*float(np.mean([row[2] for row in info[index]['coeff'].values()]))
        checks=[];factor=None
        for candidate in FACTORS:
            failures=[]
            for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                for polarity in (-1,1):
                    moves=larger.moves_for(groups,'intra',kind,trial,polarity,radius*candidate)
                    valid,reason=fixed.feasible_fixed_sides(info[index],moves)
                    if not valid:
                        failures.append([kind,trial,polarity,reason])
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
    sides={str(index):{name:list(map(int,values)) for name,values in info[index]['sides'].items()}
           for index in IDS}
    for index in IDS:
        if any(sorted(sides[str(index)][name])!=sorted(map(int,values))
               for name,values in info[index]['sides'].items()):
            raise ValueError(f'Original measurement sides changed {index}')
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'geometry_attempts.json',{str(i):v for i,v in attempts.items()})
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];amplitudes={}
    for index in IDS:
        source=info[index];groups=selection[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        radius=RADIUS_FRACTION*mean_rest
        relative=np.asarray([row['relative_displacement_magnitude'] for row in groups['intra']['top_nodes']])
        amplitudes[str(index)]={'mean_original_rest_length':mean_rest,
            'requested_max_displacement':radius,'achieved_max_displacement':radius*factors[index],
            'geometry_factor':factors[index],'selected_count':metadata[index]['top_count'],
            'movable_count':metadata[index]['movable_count'],
            'requested_selected_rms_displacement':float(radius*np.sqrt(np.mean(relative**2))),
            'achieved_selected_rms_displacement':float(radius*factors[index]*np.sqrt(np.mean(relative**2)))}
        for kind,trial in [('baseline',-1),('top',-1)]+[('random',j) for j in range(TRIALS)]:
            for polarity in ((0,) if kind=='baseline' else (-1,1)):
                moves=[] if kind=='baseline' else larger.moves_for(groups,'intra',kind,trial,polarity,radius*factors[index])
                design_id=f'stiffness_low_{index:05d}_{sum(d["trajectory_id"]==index for d in designs):03d}'
                directory=inputs/design_id;directory.mkdir()
                if kind=='baseline':
                    data=source['network'].read_bytes();node_changes=[];spring_changes=[]
                else:
                    lines,node_changes,spring_changes=prior.edited_file(source,moves)
                    data=''.join(lines).encode()
                network=directory/'network.lmp';network.write_bytes(data)
                script=directory/'in.compression'
                script.write_text(source['script'].read_text().replace('run 299800','run 10000'))
                designs.append({'design_id':design_id,'source':'stiffness_low','trajectory_id':index,
                    'network_path':str(network.relative_to(OUT)),'network_sha256':sha(network),
                    'script_path':str(script.relative_to(OUT)),'script_sha256':sha(script),
                    'node_changes':node_changes,'spring_changes':spring_changes,'edit_count':len(node_changes)})
                conditions.append({'source':'stiffness_low','trajectory_id':index,'objective':'intra',
                    'kind':kind,'trial':trial,'polarity':polarity,'design_id':design_id,
                    'node_ids':[node for node,_ in moves],
                    'delta_xy':[vector.tolist() for _,vector in moves]})
    if len(designs)!=230 or len(conditions)!=230:
        raise ValueError(f'Incomplete freeze {len(designs)} designs/{len(conditions)} conditions')
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'ids':IDS,
        'requested_top_fraction_of_movable':.05,'requested_max_displacement_fraction_mean_rest':RADIUS_FRACTION,
        'minimum_allowed_geometry_factor':MIN_FACTOR,'objective':'intra only',
        'original_fixed_side_indices':sides,
        'constraint_change':'Original boundary sides fixed; no re-quantiling rejection; all physical/model length/separation/planar/path/box checks retained',
        'control_rule':'Ten distinct exact-degree nearest-margin groups; top vectors transplanted slotwise',
        'gradient_route':'anchored double AE with float64 normalized_delta/compact_stored packing conditional frames 1,5,10,20,50; score mean norm of per-frame gradients; edit vector mean signed gradient; physical w=K*L0 conserved',
        'source_gradients':{str(i):v for i,v in metadata.items()},
        'selection':{str(i):v for i,v in selection.items()},'amplitudes':amplitudes,
        'prepare_sha256':sha(Path(__file__)),'rank_sha256':sha(Path(__file__).parent/'rank.py'),
        'fixed_geometry_helper_sha256':sha(FIXED_CODE/'prepare.py'),
        'larger_moves_helper_sha256':sha(LARGER_CODE/'prepare.py'),
        'prior_export_helper_sha256':sha(PRIOR_CODE/'prepare.py')})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):904298+i for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'standalone_baselines':'Ten original baseline designs rerun for independent replay; no prior physical artifacts reused',
        'endpoints':[5,10,20,30,40,50],
        'primary':'absolute fixed-original-side fitted p change frames10-50, target versus matched random controls, both signs reported',
        'secondary':'full boundary DeltaLy versus positive GT-box compression on pairwise common grid; RMS full curve, RMS endpoint-chord-removed difference, endpoint and fitted slope changes; GT-box DeltaLy secondary',
        'compression_grid':'For every edit/baseline pair, c=(Lx0-Lxt)/Lx0, 51 points on [0,min(c_edit_end,c_baseline_end)] with monotone observed c and no extrapolation',
        'mechanics':'original w=K*L0 conserved per incident edge; Knew=w/L0new; original topology/box/angles/mass/thermal script otherwise',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),'script':sha(info[i]['script']),
            'trajectory':info[i]['record']['trajectory_sha256']} for i in IDS}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'designs':len(designs),'conditions':len(conditions),
        'factors':{str(i):v for i,v in factors.items()},
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)

if __name__=='__main__':
    main()
