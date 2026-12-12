"""Freeze nodes-only fixed-K edits on 30 additional development originals."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
sys.path.insert(0,str(PRIOR))
sys.path.insert(0,str(ROOT/'hpc/experiments/mini_temperature200_frames500'))
from prepare_rc_physical import dump,sha

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
OLD=ROOT/'notebooks/results/mini_temperature200_ae40_node_joint10'
MANIFEST=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
MODEL=ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
FRESH=(80,)+tuple(range(91,120))
REUSED=tuple(range(81,91))

def frozen_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def checked_old():
    selection=json.loads((OLD/'frozen_selection.json').read_text())
    frozen=json.loads((OLD/'frozen_designs.json').read_text())
    protocol=json.loads((OLD/'physical_protocol.json').read_text())
    if selection['ids']!=list(REUSED) or selection['model_sha256']!=sha(MODEL/'ae.pt') or \
       selection['arms']!=['nodes_only','stiffness_only','joint'] or \
       'independent delta_positions and additive physical delta_K, no implicit dK/dx' not in selection['gradient_route'] or \
       protocol['selection_sha256']!=sha(OLD/'frozen_selection.json') or \
       frozen['protocol_sha256']!=sha(OLD/'physical_protocol.json'):
        raise ValueError('Prior independent-route selection/protocol mismatch')
    designs=[design for design in frozen['designs'] if design['kind']=='baseline' or design['arm']=='nodes_only']
    conditions=[condition for condition in frozen['conditions'] if condition['arm']=='nodes_only']
    if len(designs)!=450 or len(conditions)!=460 or set(d['trajectory_id'] for d in designs)!=set(REUSED):
        raise ValueError('Prior nodes-only ten-network matrix incomplete')
    for design in designs:
        if sha(OLD/design['network_path'])!=design['network_sha256'] or \
           sha(OLD/design['script_path'])!=design['script_sha256']:
            raise ValueError(f'Changed old frozen input {design["design_id"]}')
    return selection,frozen,designs,conditions

def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Fresh cohort designs already frozen')
    torch.set_num_threads(4)
    manifest=json.loads(MANIFEST.read_text())
    if not set(FRESH).issubset(set(manifest['split']['heldout_development'])) or \
       set(FRESH)&set(REUSED) or max(FRESH)>=120:
        raise ValueError('Cohort violates existing development/final-test boundary')
    old_selection,old_frozen,old_designs,old_conditions=checked_old()
    joint=frozen_module('fixedk40_prior_prepare',PRIOR/'prepare.py')
    scoped_source=frozen_module('fixedk40_source_independent',Path(__file__).with_name('source_independent.py'))
    joint.read_network=scoped_source.read_network
    joint.OUT=OUT
    joint.STAGE=OUT/'stage1'
    joint.IDS=FRESH
    info,selection,metadata,attempts,factors,_=joint.stage_all(manifest)
    p={};measured={}
    for index in sorted(set(FRESH)|{metadata[i]['nearest_partner_id'] for i in FRESH}):
        p[index],measured[index]=joint.original_p(index,manifest)
    sides={str(index):{name:list(map(int,values)) for name,values in info[index]['sides'].items()}
           for index in FRESH}
    for index in FRESH:
        if any(sorted(sides[str(index)][name])!=sorted(measured[index][name]) for name in sides[str(index)]):
            raise ValueError(f'Original side mismatch {index}')
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'geometry_attempts.json',{str(i):v for i,v in attempts.items()})
    expectation={str(index):{'partner_id':metadata[index]['nearest_partner_id'],
        'source_p_boundary_fit_10_50':p[index],
        'partner_p_boundary_fit_10_50':p[metadata[index]['nearest_partner_id']],
        'partner_minus_source_p':p[metadata[index]['nearest_partner_id']]-p[index],
        'expected_toward_sign':int(np.sign(p[metadata[index]['nearest_partner_id']]-p[index])),
        'expected_away_sign':int(-np.sign(p[metadata[index]['nearest_partner_id']]-p[index])),
        'source_side_indices':measured[index],
        'source_trajectory_sha256':info[index]['record']['trajectory_sha256'],
        'partner_trajectory_sha256':manifest['datasets']['node_low']['records'][metadata[index]['nearest_partner_id']]['trajectory_sha256']}
        for index in FRESH}
    dump(OUT/'direction_expectation.json',{'estimator':'original fixed-side boundary strain intercept OLS frames10..50, -slope_y/slope_x',
        'uses_p_for_selection':False,'model_direction':'source z0 minus nearest node_low calibration z0; + away, - toward',
        'expectation':expectation,'source_and_partner_p':{str(i):value for i,value in p.items()}})
    larger=joint.larger
    exporter=frozen_module('fixedk40_prior_exporter',PRIOR/'export_design.py')
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];amplitudes={}
    for index in FRESH:
        source=info[index];groups=selection[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        radius=joint.RADIUS_FRACTION*mean_rest
        amplitudes[str(index)]={'mean_original_rest_length':mean_rest,
            'requested_max_displacement':radius,'achieved_max_displacement':radius*factors[index],
            'geometry_factor':factors[index],'selected_count':metadata[index]['top_count']['node'],
            'movable_count':metadata[index]['movable_count']}
        declared=[('baseline','baseline',-1,0)]+[
            (objective,kind,trial,polarity) for objective in ('intra','inter')
            for kind,trial in [('top',-1)]+[('random',j) for j in range(joint.TRIALS)]
            for polarity in (-1,1)]
        for slot,(objective,kind,trial,polarity) in enumerate(declared):
            moves=[] if kind=='baseline' else larger.moves_for(
                groups,objective,kind,trial,polarity,radius*factors[index])
            design_id=f'node_low_{index:05d}_{slot:03d}'
            directory=inputs/design_id;directory.mkdir()
            if kind=='baseline':
                data=source['network'].read_bytes();node_changes=[];spring_changes=[]
            else:
                lines,node_changes,spring_changes=exporter.edited_file(source,moves,[])
                data=''.join(lines).encode()
            network=directory/'network.lmp';network.write_bytes(data)
            script=directory/'in.compression'
            script_text=source['script'].read_text()
            if script_text.count('run 299800')!=1:
                raise ValueError(f'Unexpected raw compression script {index}')
            script.write_text(script_text.replace('run 299800','run 10000'))
            designs.append({'design_id':design_id,'source':'node_low','trajectory_id':index,
                'objective':objective,'arm':'nodes_only','kind':kind,'trial':trial,'polarity':polarity,
                'network_path':str(network.relative_to(OUT)),'network_sha256':sha(network),
                'script_path':str(script.relative_to(OUT)),'script_sha256':sha(script),
                'node_changes':node_changes,'spring_changes':spring_changes,
                'node_edit_count':len(node_changes),'stiffness_edit_count':0})
            if kind!='baseline':
                conditions.append({'source':'node_low','trajectory_id':index,'objective':objective,
                    'arm':'nodes_only','kind':kind,'trial':trial,'polarity':polarity,
                    'design_id':design_id,'node_ids':[node for node,_ in moves],
                    'delta_xy':[vector.tolist() for _,vector in moves],
                    'edge_ids':[],'bond_types':[],'delta_k':[]})
    if len(designs)!=1350 or len(conditions)!=1320:
        raise ValueError(f'Fresh freeze incomplete: {len(designs)} designs/{len(conditions)} edits')
    baseline={d['trajectory_id']:d for d in designs if d['kind']=='baseline'}
    conditions.extend({'source':'node_low','trajectory_id':index,'objective':objective,
        'arm':'nodes_only','kind':'baseline','trial':-1,'polarity':0,
        'design_id':baseline[index]['design_id'],'node_ids':[],'delta_xy':[],
        'edge_ids':[],'bond_types':[],'delta_k':[]}
        for index in FRESH for objective in ('intra','inter'))
    if len(conditions)!=1380: raise ValueError('Expected 1380 fresh condition rows')
    by_hash={}
    for design in designs:
        by_hash.setdefault(design['network_sha256'],[]).append(design['design_id'])
    dump(OUT/'design_hash_aliases.json',{'design_entries':len(designs),
        'unique_graph_hashes':len(by_hash),
        'alias_groups':{key:ids for key,ids in by_hash.items() if len(ids)>1}})
    old_refs={'root':str(OLD),'frozen_designs_sha256':sha(OLD/'frozen_designs.json'),
        'frozen_selection_sha256':sha(OLD/'frozen_selection.json'),
        'physical_protocol_sha256':sha(OLD/'physical_protocol.json'),
        'reused_design_ids':[d['design_id'] for d in old_designs],
        'reused_condition_ids':[f'{c["trajectory_id"]}_{c["objective"]}_{c["arm"]}_{c["kind"]}_{c["trial"]}_{c["polarity"]}' for c in old_conditions],
        'source_status':'inspected ten-network joint study; no reranking or physical rerun'}
    dump(OUT/'reused_joint10.json',old_refs)
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'fresh_ids':FRESH,'reused_ids':REUSED,
        'requested_top_fraction_of_movable':.05,
        'requested_max_displacement_fraction_mean_rest':joint.RADIUS_FRACTION,
        'minimum_allowed_geometry_factor':joint.MIN_FACTOR,
        'objectives':['intra','inter'],'arms':['nodes_only'],
        'original_fixed_side_indices':sides,
        'control_rule':'Ten uniform random movable-node groups/objective excluding union of both objective top nodes; sampled with joint10 exact RNG20261007+ID including intervening edge draws; distinct unordered groups, ordered top vectors transplanted slotwise; no geometry resampling',
        'gradient_route':'independent delta_positions/delta_K frozen joint10 rank; nodes-only delta_positions with K fixed; no implicit dK/dx',
        'source_gradients':{str(i):v for i,v in metadata.items()},
        'selection':{str(i):v for i,v in selection.items()},'amplitudes':amplitudes,
        'joint10_selection_sha256':sha(OLD/'frozen_selection.json'),
        'joint10_prepare_sha256':sha(PRIOR/'prepare.py'),
        'joint10_exporter_sha256':sha(PRIOR/'export_design.py'),
        'stage1_root':str(OUT/'stage1')})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps',
        'fresh_ids':FRESH,'reused_inspected_ids':REUSED,'pooled_ids':tuple(range(80,120)),
        'design_entries_fresh':1350,'design_entries_reused':450,
        'condition_rows_fresh':1380,'condition_rows_reused':460,
        'original_thermal_seed':{str(i):info[i]['record']['thermal_seed'] for i in FRESH},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'primary':'Within/intra absolute fixed-side fitted p change; inter both absolute magnitude and frozen partner-direction agreement, each source/sign versus ten uniform controls; report 30 additional and pooled40 separately',
        'secondary':'Full boundary DeltaLy curve and endpoint-chord-removed RMS on pairwise common compression grid; positive GT box compression secondary',
        'mechanics':'Node edits change current/reference positions and incident rest lengths only; all original physical K fixed; untouched spring coefficient bytes retained; one geometry factor across both objectives/signs/top/random per network',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'direction_expectation_sha256':sha(OUT/'direction_expectation.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'reused_joint10_sha256':sha(OUT/'reused_joint10.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),
            'script':sha(info[i]['script']),'trajectory':info[i]['record']['trajectory_sha256'],
            'thermal_seed':info[i]['record']['thermal_seed'],
            'original_w_max_abs_from_one':info[i]['original_w_max_abs_from_one']} for i in FRESH}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'design_hash_aliases_sha256':sha(OUT/'design_hash_aliases.json'),
        'fresh_designs':designs,'fresh_conditions':conditions,
        'reused_joint10_sha256':sha(OUT/'reused_joint10.json')})
    print(json.dumps({'fresh_design_entries':len(designs),'fresh_conditions':len(conditions),
        'reused_design_entries':len(old_designs),'reused_conditions':len(old_conditions),
        'factors':{str(i):v for i,v in factors.items()},
        'unique_fresh_graph_hashes':len(by_hash),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)

if __name__=='__main__':
    main()
