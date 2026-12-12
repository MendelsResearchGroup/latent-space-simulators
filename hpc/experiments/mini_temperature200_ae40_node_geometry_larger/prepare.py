"""Freeze larger AE40 node edits from already saved v2 gradients, before physics."""
from __future__ import annotations

import json
import importlib.util
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR_CODE)]
prior_spec=importlib.util.spec_from_file_location('ae40_node_geometry_prior_prepare',PRIOR_CODE/'prepare.py')
prior=importlib.util.module_from_spec(prior_spec)
prior_spec.loader.exec_module(prior)
from prepare_rc_physical import dump,sha
from rank_nodes import MODEL,MANIFEST,ORIGINALS,IDS,FRAMES

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry_larger'
PRIOR=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry/v2'
TRIALS=10
REQUESTED_FRACTION=.05
MIN_FACTOR=.2
MAX_HALVINGS=16
RANDOM_SEED=20261007


def select_from_frozen_gradients(info,index):
    path=PRIOR/'stage1'/f'network_{index:05d}'/'node_gradients.csv'
    stage_path=PRIOR/'stage1'/f'network_{index:05d}'/'selection.json'
    stage=json.loads(stage_path.read_text())
    if stage['model_sha256']!=sha(MODEL/'ae.pt') or stage['trajectory_id']!=index:
        raise ValueError(f'Frozen gradient/model identity mismatch {index}')
    graph=pd.read_csv(path)
    movable=np.flatnonzero(~info['fixed'].numpy())
    count=math.ceil(.05*len(movable))
    result={}
    for objective in ('intra','inter'):
        data=graph[graph.objective==objective].copy()
        if len(data)!=len(info['atoms']) or data.node_id.tolist()!=list(range(len(info['atoms']))):
            raise ValueError(f'Gradient row identity mismatch {index}/{objective}')
        if data.fixed.to_numpy(bool).tolist()!=info['fixed'].numpy().tolist():
            raise ValueError(f'Frozen boundary mask changed {index}/{objective}')
        order=data.loc[~data.fixed].sort_values(['score','node_id'],ascending=[False,True]).head(count)
        vectors=order[['signed_gradient_x','signed_gradient_y']].to_numpy(float)
        norms=np.linalg.norm(vectors,axis=1)
        if not np.isfinite(vectors).all() or not np.isfinite(order.score).all() or np.any(norms<=0):
            raise ValueError(f'Undefined selected gradient {index}/{objective}')
        max_norm=float(norms.max())
        top=[{'node_id':int(node),'score':float(score),
              'signed_gradient_xy':vector.tolist(),
              'direction_xy':(vector/max_norm).tolist(),
              'gradient_norm':float(norm),
              'relative_displacement_magnitude':float(norm/max_norm)}
             for node,score,vector,norm in zip(order.node_id,order.score,vectors,norms)]
        result[objective]={'top_nodes':top,'max_selected_gradient_norm':max_norm,
                           'selected_count':count}
    return result,{'gradient_csv_sha256':sha(path),'stage1_selection_sha256':sha(stage_path),
                   'movable_count':len(movable),'top_count':count}


def matched_groups(info,objectives,index):
    """Ten distinct groups using exact-degree nearest-margin pools."""
    n=len(info['atoms'])
    selected_union={row['node_id'] for objective in ('intra','inter')
                    for row in objectives[objective]['top_nodes']}
    rng=random.Random(RANDOM_SEED+index)
    selection={}
    for objective in ('intra','inter'):
        top=objectives[objective]['top_nodes']
        pools=[];metadata=[]
        for row in top:
            target=row['node_id']
            candidates=sorted((node for node in range(n) if not info['fixed'][node]
                and node not in selected_union and info['degree'][node]==info['degree'][target]),
                key=lambda node:(abs(info['margin'][node]-info['margin'][target]),node))
            if not candidates:
                raise ValueError(f'No exact-degree control {index}/{objective}/{target}')
            pool=candidates[:TRIALS]
            pools.append(pool)
            metadata.append([{'node_id':node,'degree':int(info['degree'][node]),
                'boundary_margin_fraction':float(info['margin'][node]),
                'absolute_margin_difference':float(abs(info['margin'][node]-info['margin'][target]))}
                for node in pool])
        seen=set();draws=[]
        for trial in range(TRIALS):
            for attempt in range(100000):
                group=tuple(rng.choice(pool) for pool in pools)
                if len(set(group))==len(top) and group not in seen:
                    break
            else:
                raise ValueError(f'Cannot draw ten distinct exact-degree control groups {index}/{objective}')
            seen.add(group);draws.append(list(group))
        selection[objective]={'top_nodes':top,'control_pools':metadata,
                              'pool_sizes':[len(pool) for pool in pools],
                              'random_trials':draws}
    return selection


def moves_for(selection,objective,kind,trial,polarity,radius):
    top=selection[objective]['top_nodes']
    nodes=[row['node_id'] for row in top] if kind=='top' else selection[objective]['random_trials'][trial]
    return [(node,polarity*radius*np.asarray(top[slot]['direction_xy'],float))
            for slot,node in enumerate(nodes)]


def precheck():
    torch.set_num_threads(4)
    manifest=json.loads(MANIFEST.read_text())
    info={index:prior.read_network(index,manifest) for index in IDS}
    metadata={};selection={};attempts={};factors={}
    for index in IDS:
        objectives,meta=select_from_frozen_gradients(info[index],index)
        groups=matched_groups(info[index],objectives,index)
        metadata[index]=meta;selection[index]=groups
        radius=REQUESTED_FRACTION*float(np.mean([row[2] for row in info[index]['coeff'].values()]))
        checks=[];factor=None
        for halving in range(MAX_HALVINGS+1):
            trial_factor=2.0**(-halving);bad=[]
            for objective in ('intra','inter'):
                for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                    for polarity in (-1,1):
                        moves=moves_for(groups,objective,kind,trial,polarity,radius*trial_factor)
                        valid,reason=prior.feasible(info[index],moves)
                        if not valid:
                            bad.append([objective,kind,trial,polarity,reason])
            checks.append({'halving':halving,'factor':trial_factor,'failures':bad})
            if not bad:
                factor=trial_factor;break
        attempts[index]=checks;factors[index]=factor
        if factor is None or factor<MIN_FACTOR:
            raise ValueError(f'Geometry-only factor {factor} below {MIN_FACTOR} for network {index}')
    return info,metadata,selection,attempts,factors


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Designs already frozen')
    info,metadata,selection,attempts,factors=precheck()
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'geometry_attempts.json',{str(k):v for k,v in attempts.items()})
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];signatures={};amplitudes={}
    for index in IDS:
        source=info[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        radius=REQUESTED_FRACTION*mean_rest
        amplitude={'mean_original_rest_length':mean_rest,'requested_max_displacement':radius,
                   'achieved_max_displacement':radius*factors[index],
                   'geometry_factor':factors[index],'top_count':metadata[index]['top_count'],
                   'movable_count':metadata[index]['movable_count']}
        for objective in ('intra','inter'):
            relative=np.asarray([r['relative_displacement_magnitude'] for r in selection[index][objective]['top_nodes']])
            amplitude[objective]={'requested_selected_rms_displacement':float(radius*np.sqrt(np.mean(relative**2))),
                                  'achieved_selected_rms_displacement':float(radius*factors[index]*np.sqrt(np.mean(relative**2))),
                                  'max_selected_gradient_norm':selection[index][objective]['top_nodes'][0].get('max_selected_gradient_norm',max(r['gradient_norm'] for r in selection[index][objective]['top_nodes']))}
        amplitudes[str(index)]=amplitude
        for objective in ('intra','inter'):
            groups=[('baseline',-1),('top',-1)]+[('random',j) for j in range(TRIALS)]
            for kind,trial in groups:
                for polarity in ((0,) if kind=='baseline' else (-1,1)):
                    moves=[] if kind=='baseline' else moves_for(selection[index],objective,kind,trial,
                                                               polarity,radius*factors[index])
                    signature=(index,tuple(sorted((node,tuple(vector)) for node,vector in moves)))
                    if signature not in signatures:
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
                            'node_changes':node_changes,'spring_changes':spring_changes,
                            'edit_count':len(node_changes)})
                        signatures[signature]=design_id
                    conditions.append({'source':'stiffness_low','trajectory_id':index,'objective':objective,
                        'kind':kind,'trial':trial,'polarity':polarity,'design_id':signatures[signature],
                        'node_ids':[node for node,_ in moves],
                        'delta_xy':[vector.tolist() for _,vector in moves]})
    if len(designs)!=225 or len(conditions)!=230:
        raise ValueError(f'Unexpected matrix: {len(designs)} designs/{len(conditions)} conditions')
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'ids':IDS,'frames':FRAMES,
        'requested_top_fraction_of_movable':.05,
        'requested_max_displacement_fraction_mean_rest':REQUESTED_FRACTION,
        'minimum_allowed_geometry_factor':MIN_FACTOR,
        'control_rule':'ten distinct groups, exact-degree and nearest normalized boundary margin; target vectors transplanted slotwise',
        'gradient_route':'saved v2 conditional AE sensitivity only; no new ranking or training',
        'source_gradients':{str(k):v for k,v in metadata.items()},
        'selection':{str(k):v for k,v in selection.items()},
        'amplitudes':amplitudes,'prepare_sha256':sha(Path(__file__))})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):904298+i for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'endpoints':[5,10,20,30,40,50],
        'primary':'fixed-original-side fitted p frames10-50; paired signed delta and absolute change',
        'secondary':'full DeltaLy motion shift RMS frames0-50; box response and endpoints',
        'mechanics':'original w=K*L0 conserved for each incident edge; Knew=w/L0new; topology, box, angles, mass and thermal script otherwise original',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),'script':sha(info[i]['script']),
                                  'trajectory':info[i]['record']['trajectory_sha256']} for i in IDS}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'designs':len(designs),'conditions':len(conditions),
        'geometry_factors':{str(k):v for k,v in factors.items()},
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)


if __name__=='__main__':
    main()
