"""Freeze independent node/K interventions across all ten networks."""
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

ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
PRIOR_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'
FIXED_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2'
LARGER_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_larger'
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),str(PRIOR_CODE)]
from prepare_rc_physical import dump,sha
from graph_utils import directional_side_indices_from_box
from source import read_network
from export_design import edited_file

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

prior=module('ae40_intra_prior_prepare',PRIOR_CODE/'prepare.py')
fixed=module('ae40_intra_fixed_geometry',FIXED_CODE/'prepare.py')
larger=module('ae40_intra_larger_moves',LARGER_CODE/'prepare.py')

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_stiffness_joint10'
STAGE=OUT/'stage1'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
IDS=tuple(range(81,91))
TRIALS=10
RADIUS_FRACTION=.05
K_FRACTION=.05
MIN_FACTOR=.2
FACTORS=tuple(2.0**(-j) for j in range(17))
RANDOM_SEED=20261007
CAL=tuple(range(60,80))

def original_p(index,manifest):
    record=manifest['datasets']['stiffness_low']['records'][index]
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
    stage=json.loads(stage_path.read_text())
    if stage['trajectory_id']!=index or stage['source']!='stiffness_low' or \
       stage['model_sha256']!=sha(MODEL/'ae.pt') or \
       stage['network_sha256']!=sha(info['network']) or \
       stage['trajectory_sha256']!=info['record']['trajectory_sha256'] or \
       stage['calibration_ids']!=list(CAL) or \
       max(stage['zero_edit_parity'].values())>1e-5 or \
       any(sum(item['within_tolerance'] for item in stage['finite_difference'][obj][component]['ladder'])<2
           for obj in ('intra','inter') for component in ('node','edge')):
        raise ValueError(f'Rank/provenance mismatch {index}')
    data=pd.read_csv(gradient_path)
    movable=np.flatnonzero(~info['fixed'].numpy())
    node_count=math.ceil(.05*len(movable));edge_count=math.ceil(.05*len(info['bonds']))
    if set(data.objective.unique())!={'intra','inter'} or \
       set(data.component.unique())!={'node','edge'} or \
       len(data)!=2*(len(info['atoms'])+len(info['bonds'])) or \
       stage['top_count']!={'node':node_count,'edge':edge_count}:
        raise ValueError(f'Rank row/fixed-node mismatch {index}')
    groups={};tops={};edges={}
    for objective in ('intra','inter'):
        part=data[(data.objective==objective)&(data.component=='node')]
        if part.item_id.tolist()!=list(range(len(info['atoms']))) or \
           part.fixed.to_numpy(bool).tolist()!=info['fixed'].numpy().tolist():
            raise ValueError(f'Rank row/fixed mismatch {index}/{objective}')
        order=part.loc[~part.fixed].sort_values(['score','item_id'],ascending=[False,True]).head(node_count)
        vectors=order[['signed_gradient_x','signed_gradient_y']].to_numpy(float)
        norms=np.linalg.norm(vectors,axis=1)
        if not np.isfinite(vectors).all() or not np.isfinite(order.score).all() or np.any(norms<=0):
            raise ValueError(f'Invalid selected gradient {index}/{objective}')
        max_norm=float(norms.max())
        tops[objective]=[{'node_id':int(node),'score':float(score),
            'signed_gradient_xy':vector.tolist(),'direction_xy':(vector/max_norm).tolist(),
            'gradient_norm':float(norm),'relative_displacement_magnitude':float(norm/max_norm)}
            for node,score,vector,norm in zip(order.item_id,order.score,vectors,norms)]
        edge_rows=data[(data.objective==objective)&(data.component=='edge')]
        def row_pair(row):
            return tuple(sorted((int(row.node_i),int(row.node_j))))
        if edge_rows.item_id.tolist()!=list(range(len(info['bonds']))) or \
           any(row_pair(row)!=
               tuple(sorted(map(int,info['ref'].edge_index[:,int(row.item_id)].tolist()))) or
               info['bonds'].get(row_pair(row))!=int(row.bond_type)
               for row in edge_rows.itertuples()):
            raise ValueError(f'Rank spring identity mismatch {index}/{objective}')
        chosen=edge_rows.sort_values(['score','item_id'],ascending=[False,True]).head(edge_count)
        values=chosen.signed_gradient_k.to_numpy(float)
        if not np.isfinite(values).all() or np.any(np.abs(values)<=0):
            raise ValueError(f'Invalid selected spring gradient {index}/{objective}')
        maximum=float(np.max(np.abs(values)))
        edges[objective]=[{'edge_id':int(row.item_id),'bond_type':int(row.bond_type),
            'node_i':int(row.node_i),'node_j':int(row.node_j),'score':float(row.score),
            'signed_gradient_k':float(row.signed_gradient_k),
            'direction_k':float(row.signed_gradient_k/maximum),
            'relative_stiffness_magnitude':float(abs(row.signed_gradient_k)/maximum)}
            for row in chosen.itertuples()]
    rng=random.Random(RANDOM_SEED+index)
    node_union={row['node_id'] for objective in ('intra','inter') for row in tops[objective]}
    edge_union={row['edge_id'] for objective in ('intra','inter') for row in edges[objective]}
    eligible_nodes=[int(node) for node in movable if node not in node_union]
    eligible_edges=[int(edge) for edge in range(len(info['bonds'])) if edge not in edge_union]
    if len(eligible_nodes)<node_count or len(eligible_edges)<edge_count:
        raise ValueError(f'Uniform control population too small {index}')
    def draw(population,count):
        draws=[];seen=set()
        for trial in range(TRIALS):
            for attempt in range(100000):
                group=rng.sample(population,count);signature=frozenset(group)
                if signature not in seen: break
            else: raise ValueError(f'Cannot draw ten distinct uniform groups {index}')
            seen.add(signature);draws.append(group)
        return draws
    for objective in ('intra','inter'):
        groups[objective]={'top_nodes':tops[objective],'top_edges':edges[objective],
            'eligible_node_ids':eligible_nodes,'eligible_edge_ids':eligible_edges,
            'excluded_union_top_node_ids':sorted(node_union),
            'excluded_union_top_edge_ids':sorted(edge_union),
            'random_trials':draw(eligible_nodes,node_count),
            'random_edge_trials':draw(eligible_edges,edge_count),
            'random_seed':RANDOM_SEED+index,'sampling':'uniform without replacement per group; unique unordered groups; ordered vectors transplanted slotwise'}
    return groups, \
           {'gradient_csv_sha256':sha(gradient_path),'stage1_selection_sha256':sha(stage_path),
            'movable_count':len(movable),'top_count':{'node':node_count,'edge':edge_count},
            'nearest_partner_id':stage['nearest_partner_id']}

def stiffness_moves_for(info,groups,objective,kind,trial,polarity,radius):
    selected=groups[objective]['top_edges']
    edge_ids=[row['edge_id'] for row in selected] if kind=='top' else groups[objective]['random_edge_trials'][trial]
    moves=[]
    for slot,edge_id in enumerate(edge_ids):
        pair=tuple(sorted(map(int,info['ref'].edge_index[:,edge_id].tolist())))
        bond_type=info['bonds'][pair]
        moves.append((int(edge_id),int(bond_type),
                      float(polarity*radius*selected[slot]['direction_k'])))
    return moves


def stage_all(manifest):
    info={index:read_network(index,manifest) for index in IDS}
    selection={};metadata={};attempts={};factors={};k_factors={}
    for index in IDS:
        groups,meta=selection_for(info[index],index)
        selection[index]=groups;metadata[index]=meta
        radius=RADIUS_FRACTION*float(np.mean([row[2] for row in info[index]['coeff'].values()]))
        k_radius=K_FRACTION*float(np.mean([row[1] for row in info[index]['coeff'].values()]))
        k_limits=[]
        for objective in ('intra','inter'):
            for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                for edge_id,bond_type,delta_k in stiffness_moves_for(
                    info[index],groups,objective,kind,trial,1,k_radius):
                    old_k=info[index]['coeff'][bond_type][1]
                    k_limits.append(.5*old_k/abs(delta_k) if delta_k else 1.0)
        k_factor=min(1.0,min(k_limits))
        if not np.isfinite(k_factor) or k_factor<=0:
            raise ValueError(f'No admissible symmetric K factor {index}')
        k_factors[index]=k_factor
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
    return info,selection,metadata,attempts,factors,k_factors


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Designs already frozen')
    torch.set_num_threads(4)
    manifest=json.loads(MANIFEST.read_text())
    if any(index not in manifest['split']['heldout_development'] for index in IDS) or \
       set(IDS)&{80,95,106,115,119}:
        raise ValueError('Cohort is not the declared unused held-out IDs')
    info,selection,metadata,attempts,factors,k_factors=stage_all(manifest)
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
        'partner_trajectory_sha256':manifest['datasets']['stiffness_low']['records'][metadata[index]['nearest_partner_id']]['trajectory_sha256']}
        for index in IDS}
    dump(OUT/'direction_expectation.json',{'estimator':'original fixed-side boundary strain intercept OLS frames10..50, -slope_y/slope_x',
        'uses_p_for_selection':False,'model_direction':'source z0 minus nearest stiffness_low calibration z0; + away, - toward',
        'expectation':expectation,'source_and_partner_p':{str(i):value for i,value in p.items()}})
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];amplitudes={}
    for index in IDS:
        source=info[index];groups=selection[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        mean_k=float(np.mean([row[1] for row in source['coeff'].values()]))
        radius=RADIUS_FRACTION*mean_rest
        k_radius=K_FRACTION*mean_k
        amplitudes[str(index)]={'mean_original_rest_length':mean_rest,
            'mean_original_physical_k':mean_k,
            'requested_max_displacement':radius,'achieved_max_displacement':radius*factors[index],
            'requested_max_additive_delta_k':k_radius,
            'achieved_max_additive_delta_k':k_radius*k_factors[index],
            'geometry_factor':factors[index],'stiffness_factor':k_factors[index],
            'selected_count':metadata[index]['top_count'],
            'movable_count':metadata[index]['movable_count'],
            'objectives':{objective:{'requested_selected_rms_displacement':float(radius*np.sqrt(np.mean(
                [row['relative_displacement_magnitude']**2 for row in groups[objective]['top_nodes']]))),
                'achieved_selected_rms_displacement':float(radius*factors[index]*np.sqrt(np.mean(
                [row['relative_displacement_magnitude']**2 for row in groups[objective]['top_nodes']]))),
                'achieved_selected_rms_delta_k':float(k_radius*k_factors[index]*np.sqrt(np.mean(
                [row['relative_stiffness_magnitude']**2 for row in groups[objective]['top_edges']]))) }
                for objective in ('intra','inter')}}
        declared=[('baseline','baseline','baseline',-1,0)]+[
            (objective,arm,kind,trial,polarity) for objective in ('intra','inter')
            for arm in ('nodes_only','stiffness_only','joint')
            for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]
            for polarity in (-1,1)]
        for objective,arm,kind,trial,polarity in declared:
                node_moves=[] if arm not in ('nodes_only','joint') else larger.moves_for(
                    groups,objective,kind,trial,polarity,radius*factors[index])
                stiff_moves=[] if arm not in ('stiffness_only','joint') else stiffness_moves_for(
                    source,groups,objective,kind,trial,polarity,k_radius*k_factors[index])
                design_id=f'stiffness_low_{index:05d}_{sum(d["trajectory_id"]==index for d in designs):03d}'
                directory=inputs/design_id;directory.mkdir()
                if kind=='baseline':
                    data=source['network'].read_bytes();node_changes=[];spring_changes=[]
                else:
                    lines,node_changes,spring_changes=edited_file(source,node_moves,stiff_moves)
                    data=''.join(lines).encode()
                network=directory/'network.lmp';network.write_bytes(data)
                script=directory/'in.compression'
                script_text=source['script'].read_text()
                if script_text.count('run 299800')!=1: raise ValueError(f'Unexpected compression script {index}')
                script.write_text(script_text.replace('run 299800','run 10000'))
                designs.append({'design_id':design_id,'source':'stiffness_low','trajectory_id':index,
                    'objective':objective,'arm':arm,'kind':kind,'trial':trial,'polarity':polarity,
                    'network_path':str(network.relative_to(OUT)),'network_sha256':sha(network),
                    'script_path':str(script.relative_to(OUT)),'script_sha256':sha(script),
                    'node_changes':node_changes,'spring_changes':spring_changes,
                    'node_edit_count':len(node_changes),
                    'stiffness_edit_count':len(stiff_moves)})
                if kind!='baseline':
                    conditions.append({'source':'stiffness_low','trajectory_id':index,'objective':objective,
                        'arm':arm,'kind':kind,'trial':trial,'polarity':polarity,'design_id':design_id,
                        'node_ids':[node for node,_ in node_moves],
                        'delta_xy':[vector.tolist() for _,vector in node_moves],
                        'edge_ids':[edge_id for edge_id,_,_ in stiff_moves],
                        'bond_types':[bond_type for _,bond_type,_ in stiff_moves],
                        'delta_k':[delta for _,_,delta in stiff_moves]})
    if len(designs)!=1330 or len(conditions)!=1320:
        raise ValueError(f'Incomplete freeze {len(designs)} designs/{len(conditions)} conditions')
    baseline={index:next(d for d in designs if d['trajectory_id']==index and d['kind']=='baseline')
              for index in IDS}
    conditions.extend({'source':'stiffness_low','trajectory_id':index,'objective':objective,
        'arm':arm,'kind':'baseline','trial':-1,'polarity':0,'design_id':baseline[index]['design_id'],
        'node_ids':[],'delta_xy':[],'edge_ids':[],'bond_types':[],'delta_k':[]}
        for index in IDS for objective in ('intra','inter')
        for arm in ('nodes_only','stiffness_only','joint'))
    if len(conditions)!=1380: raise ValueError('Expected 1380 condition rows')
    by_hash={}
    for design in designs:
        by_hash.setdefault(design['network_sha256'],[]).append(design['design_id'])
    aliases={key:ids for key,ids in by_hash.items() if len(ids)>1}
    dump(OUT/'design_hash_aliases.json',{'design_entries':len(designs),
        'unique_graph_hashes':len(by_hash),'alias_groups':aliases})
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'ids':IDS,
        'requested_top_fraction_of_movable':.05,'requested_top_fraction_of_undirected_springs':.05,
        'requested_max_displacement_fraction_mean_rest':RADIUS_FRACTION,
        'requested_max_additive_k_fraction_mean_original_k':K_FRACTION,
        'minimum_allowed_geometry_factor':MIN_FACTOR,'objectives':['intra','inter'],
        'arms':['nodes_only','stiffness_only','joint'],
        'original_fixed_side_indices':sides,
        'constraint_change':'Original boundary sides fixed; no re-quantiling rejection; all physical/model length/separation/planar/path/box checks retained',
        'control_rule':'Ten uniform independent random movable-node and undirected-spring groups/objective; exclude respective unions of intra/inter tops; sample without replacement, reject duplicate unordered groups only; no degree/margin matching or geometry resampling; ordered node and K vectors transplanted slotwise; same random pairs across three arms; RNG seed 20261007+ID',
        'gradient_route':'anchored double AE with float64 normalized_delta/compact_stored packing; independent delta_positions and additive physical delta_K, no implicit dK/dx; intra frames1/5/10/20/50 mean node norm/edge absolute importance and signed mean edit; inter z0-away nearest stiffness_low calibration60–79',
        'source_gradients':{str(i):v for i,v in metadata.items()},
        'selection':{str(i):v for i,v in selection.items()},'amplitudes':amplitudes,
        'prepare_sha256':sha(Path(__file__)),'rank_sha256':sha(Path(__file__).parent/'rank.py'),
        'exporter_sha256':sha(Path(__file__).parent/'export_design.py'),
        'stage1_root':str(STAGE),
        'fixed_geometry_helper_sha256':sha(FIXED_CODE/'prepare.py'),
        'larger_moves_helper_sha256':sha(LARGER_CODE/'prepare.py'),
        'physical_export_parseback':'Scoped exporter validates topology, untouched spring bytes, fixed K for node-only, fixed rest for stiffness-only, and all coefficient values'})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):info[i]['record']['thermal_seed'] for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'standalone_baselines':'Ten original baseline designs rerun for independent replay; no prior physical artifacts reused',
        'endpoints':[5,10,20,30,40,50],
        'primary':'Arm-wise intra/inter absolute fixed-original-side fitted p change frames10–50 versus uniform controls; inter both-sign direction versus frozen source/partner expectation, all valid/total',
        'secondary':'full boundary DeltaLy versus positive GT-box compression on pairwise common grid; RMS full curve, RMS endpoint-chord-removed difference, endpoint and fitted slope changes; GT-box DeltaLy secondary',
        'compression_grid':'For every edit/baseline pair, c=(Lx0-Lxt)/Lx0, 51 points on [0,min(c_edit_end,c_baseline_end)] with monotone observed c and no extrapolation',
        'mechanics':'independent physical edits: node moves update incident original rest lengths to edited geometry with K fixed; explicit additive deltaK alters selected K with rest fixed unless also incident to a moved node; untouched coefficients preserved byte-for-byte; one geometry factor all node/joint edits and one symmetric K factor all stiffness/joint edits per network; edited K>=0.5 original K',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'direction_expectation_sha256':sha(OUT/'direction_expectation.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),'script':sha(info[i]['script']),
            'trajectory':info[i]['record']['trajectory_sha256'],
            'thermal_seed':info[i]['record']['thermal_seed'],
            'original_w_max_abs_from_one':info[i]['original_w_max_abs_from_one']} for i in IDS}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'design_hash_aliases_sha256':sha(OUT/'design_hash_aliases.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'designs':len(designs),'conditions':len(conditions),
        'geometry_factors':{str(i):v for i,v in factors.items()},
        'stiffness_factors':{str(i):v for i,v in k_factors.items()},
        'unique_graph_hashes':len(by_hash),'alias_groups':len(aliases),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)

if __name__=='__main__':
    main()
