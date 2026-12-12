"""Freeze all AE40 stiffness-family node-position designs before physics."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'tools/analysis'),str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.data import normalize_dataset_edges,normalize_dataset_coordinates
from lss.engineering.geometry import boundary_constraints,local_length_scales,valid_geometry
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_physical import dump,parse_lammps_data,sha
from prepare_rc_node_geometry import original_box,periodic_length,feasible,displacement
from select_rc_node_geometry import original_atoms
from rank_nodes import OUT as BASE,MODEL,MANIFEST,ORIGINALS,IDS,FRAMES

OUT=BASE/'v2'

TRIALS=10
MAX_HALVINGS=16


def candidate_groups(info,stage):
    """Exact-degree controls; allow a small per-slot pool across unique groups."""
    index=info['index'];n=len(info['atoms'])
    top_union={row['node_id'] for objective in ('intra','inter')
               for row in stage['objectives'][objective]['top_nodes']}
    rng=random.Random(123+index)
    selected={}
    for objective in ('intra','inter'):
        top=stage['objectives'][objective]['top_nodes']
        if len(top)!=math.ceil(.01*n) or any(info['fixed'][row['node_id']] for row in top):
            raise ValueError(f'Invalid selected nodes {index}/{objective}')
        pools=[];metadata=[]
        for row in top:
            target=row['node_id']
            candidates=sorted((node for node in range(n) if not info['fixed'][node]
                and node not in top_union and info['degree'][node]==info['degree'][target]),
                key=lambda node:(abs(info['margin'][node]-info['margin'][target]),node))
            if not candidates:
                raise ValueError(f'No exact-degree interior control for {index}/{objective}/{target}')
            pool=candidates[:TRIALS]
            pools.append(pool)
            metadata.append([{'node_id':node,'degree':int(info['degree'][node]),
                'boundary_margin_fraction':float(info['margin'][node]),
                'absolute_margin_difference':float(abs(info['margin'][node]-info['margin'][target]))}
                for node in pool])
        draws=[];seen=set()
        for trial in range(TRIALS):
            for attempt in range(10000):
                group=tuple(rng.choice(pool) for pool in pools)
                if len(set(group))==len(top) and group not in seen:
                    break
            else:
                raise ValueError(f'Fewer than ten distinct exact-degree control groups {index}/{objective}')
            seen.add(group);draws.append(list(group))
        selected[objective]={'top_nodes':top,'control_pools':metadata,'random_trials':draws,
            'pool_sizes':[len(pool) for pool in pools]}
    return selected


def read_network(index,manifest):
    source=ORIGINALS/f'network_{index:05d}'
    network=source/'network.lmp';script=source/'in.compression'
    lines=network.read_text().splitlines(keepends=True)
    coeff,bonds=parse_lammps_data(lines)
    n=int(next(line.split()[0] for line in lines[:12] if line.strip().endswith('atoms')))
    atoms,locations=original_atoms(lines,n)
    lower,box=original_box(lines)
    record=manifest['datasets']['stiffness_low']['records'][index]
    physical=torch.load(record['trajectory_path'],weights_only=False,map_location='cpu')[0]
    if len(physical.x)!=n or {tuple(sorted(map(int,p))) for p in physical.edge_index.T.tolist()}!=set(bonds):
        raise ValueError(f'Physical topology mismatch {index}')
    raw=physical.clone();sim=[physical]
    normalize_dataset_edges([sim],edge_multiplicity=1,edge_vector_dim=2)
    normalize_dataset_coordinates([sim],mode='position_normalization',pos_dim=2)
    ref=sim[0]
    sides,fixed,lo,hi=boundary_constraints(ref,raw)
    model_planar=PlanarConstraints(ref.reference_context_positions[:,:2].numpy(),ref.edge_index.numpy(),box,.05)
    physical_planar=PlanarConstraints(atoms,ref.edge_index.numpy(),box,.05)
    zero=torch.zeros((n,2),dtype=ref.x.dtype)
    if not valid_geometry(ref,raw,torch.zeros(len(ref.edge_attr)),zero,sides,model_planar,
                          ref.reference_context_positions[:,:2]):
        raise ValueError(f'Pristine model geometry invalid {index}')
    if physical_planar.blocked_nodes(atoms,atoms).any():
        raise ValueError(f'Pristine physical geometry invalid {index}')
    degree=np.zeros(n,dtype=int)
    for a,b in bonds:
        degree[a]+=1;degree[b]+=1
    margin=np.min(np.stack(((atoms-lower)/box,(lower+box-atoms)/box)),axis=(0,2))
    if script.read_text().count('run 299800')!=1 or f'velocity all create 1e-07 {904298+index}' not in script.read_text():
        raise ValueError(f'Unexpected thermal script {index}')
    return {'index':index,'source':source,'network':network,'script':script,'lines':lines,
            'coeff':coeff,'bonds':bonds,'atoms':atoms,'atom_locations':locations,
            'lower':lower,'box':box,'ref':ref,'physical':raw,'sides':sides,'fixed':fixed,
            'lo':lo,'hi':hi,'model_planar':model_planar,'physical_planar':physical_planar,
            'degree':degree,'margin':margin,'scales':local_length_scales(ref),'record':record}


def edited_file(info,moves):
    result=list(info['lines']);atoms=info['atoms'].copy();changes=[]
    for node,vector in moves:
        atoms[node]+=vector
        fields=result[info['atom_locations'][node]].split()
        fields[4]=f'{atoms[node,0]:.10f}';fields[5]=f'{atoms[node,1]:.10f}'
        result[info['atom_locations'][node]]=' '.join(fields)+'\n'
        atoms[node]=[float(fields[4]),float(fields[5])]
        changes.append({'node_id':node,'requested_delta_xy':vector.tolist(),
                        'actual_delta_xy':(atoms[node]-info['atoms'][node]).tolist()})
    selected={node for node,_ in moves};springs=[]
    for (a,b),bond_type in info['bonds'].items():
        if a not in selected and b not in selected:
            continue
        line,old_k,old_rest=info['coeff'][bond_type]
        w=old_k*old_rest
        rest=periodic_length(atoms,a,b,info['box'])
        if rest<=0:
            raise ValueError('Collapsed edited spring')
        new_k=round(w/rest,10);new_rest=round(rest,10)
        if abs(new_k*new_rest-w)>max(1e-8,1e-8*abs(w)):
            raise ValueError('Physical w conservation lost in output rounding')
        result[line]=f'{bond_type:7d}{new_k:14.10f}{new_rest:14.10f}\n'
        springs.append({'node_i':a,'node_j':b,'bond_type':bond_type,
                        'original_k':old_k,'original_rest_length':old_rest,
                        'original_w':w,'edited_k':new_k,'edited_rest_length':new_rest,
                        'edited_w':new_k*new_rest})
    return result,changes,springs


def main():
    torch.set_num_threads(4)
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Designs already frozen')
    manifest=json.loads(MANIFEST.read_text())
    info={i:read_network(i,manifest) for i in IDS}
    stages={i:json.loads((OUT/'stage1'/f'network_{i:05d}'/'selection.json').read_text()) for i in IDS}
    for i,stage in stages.items():
        if stage['trajectory_id']!=i or stage['model_sha256']!=sha(MODEL/'ae.pt'):
            raise ValueError(f'Model/stage mismatch {i}')
        if stage['precision_driver_sha256']!=sha(Path(__file__).with_name('rank_nodes_v2.py')):
            raise ValueError(f'Precision driver changed {i}')
        if max(stage['zero_edit_parity'].values())>1e-5:
            raise ValueError(f'Parity gate failed {i}')
        for objective in ('intra','inter'):
            if sum(v['within_tolerance'] for v in stage['finite_difference'][objective]['ladder'])<2:
                raise ValueError(f'Finite difference gate failed {i}/{objective}')
    selection={i:candidate_groups(info[i],stages[i]) for i in IDS}
    attempts=[];factor=None
    for halving in range(MAX_HALVINGS+1):
        trial_factor=2.0**(-halving);failures=[]
        for i in IDS:
            for objective in ('intra','inter'):
                for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                    for polarity in (-1,1):
                        moves=displacement(selection[i],objective,kind,trial,polarity,
                                           stages[i]['candidate_radius']*trial_factor)
                        okay,reason=feasible(info[i],moves)
                        if not okay:
                            failures.append([i,objective,kind,trial,polarity,reason])
        attempts.append({'halving':halving,'factor':trial_factor,'failures':failures})
        if not failures:
            factor=trial_factor;break
    dump(OUT/'geometry_attempts.json',{'factor':factor,'attempts':attempts})
    if factor is None:
        raise ValueError('No common geometry-only feasible step across all conditions')
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];signatures={}
    for i in IDS:
        source=info[i]
        for objective in ('intra','inter'):
            groups=[('baseline',-1),('top',-1)]+[('random',j) for j in range(TRIALS)]
            for kind,trial in groups:
                polarities=(0,) if kind=='baseline' else (-1,1)
                for polarity in polarities:
                    moves=[] if kind=='baseline' else displacement(selection[i],objective,kind,trial,polarity,
                                                                    stages[i]['candidate_radius']*factor)
                    signature=(i,tuple(sorted((node,tuple(vector)) for node,vector in moves)))
                    if signature not in signatures:
                        design_id=f'stiffness_low_{i:05d}_{sum(d["trajectory_id"]==i for d in designs):03d}'
                        directory=inputs/design_id;directory.mkdir()
                        if kind=='baseline':
                            data=source['network'].read_bytes();changes=[];springs=[]
                        else:
                            lines,changes,springs=edited_file(source,moves)
                            data=''.join(lines).encode()
                        network=directory/'network.lmp';network.write_bytes(data)
                        script=directory/'in.compression'
                        script.write_text(source['script'].read_text().replace('run 299800','run 10000'))
                        designs.append({'design_id':design_id,'source':'stiffness_low','trajectory_id':i,
                            'network_path':str(network.relative_to(OUT)),'network_sha256':sha(network),
                            'script_path':str(script.relative_to(OUT)),'script_sha256':sha(script),
                            'node_changes':changes,'spring_changes':springs,'edit_count':len(changes)})
                        signatures[signature]=design_id
                    conditions.append({'source':'stiffness_low','trajectory_id':i,'objective':objective,
                        'kind':kind,'trial':trial,'polarity':polarity,'design_id':signatures[signature],
                        'node_ids':[node for node,_ in moves],
                        'delta_xy':[vector.tolist() for _,vector in moves]})
    if len(conditions)!=230 or len(designs)!=225:
        raise ValueError(f'Unexpected matrix {len(designs)} designs/{len(conditions)} conditions')
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123','model_sha256':sha(MODEL/'ae.pt'),
        'model_recipe_sha256':sha(MODEL/'recipe.json'),'ids':IDS,'frames':FRAMES,
        'candidate_radius_fraction_mean_rest':.01,'common_radius_factor':factor,
        'control_rule':'ten degree and boundary-margin matched node groups; transplant target vectors slotwise',
        'gradient_route':'conditional AE representation sensitivity with observed displacement held fixed',
        'stage1_sha256':{str(i):sha(OUT/'stage1'/f'network_{i:05d}'/'selection.json') for i in IDS},
        'prepare_sha256':sha(Path(__file__))})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):904298+i for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'endpoints':[5,10,20,30,40,50],
        'primary':'fixed-original-side fitted p from frames10-50; paired signed delta and absolute change',
        'secondary':'full DeltaLy motion shift RMS frames0-50; box response and endpoints',
        'mechanics':'original w=K*L0 conserved for each incident edge, Knew=w/L0new; topology, box, angles, mass and original thermal settings preserved',
        'selection_sha256':sha(OUT/'frozen_selection.json'),
        'geometry_attempts_sha256':sha(OUT/'geometry_attempts.json'),
        'lammps_wrapper_sha256':sha(wrapper),'lammps_binary_sha256':sha(binary),
        'source_hashes':{str(i):{'network':sha(info[i]['network']),'script':sha(info[i]['script']),
                                  'trajectory':info[i]['record']['trajectory_sha256']} for i in IDS}})
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'designs':len(designs),'conditions':len(conditions),
                      'factor':factor,'sha256':sha(OUT/'frozen_designs.json')},indent=2),flush=True)


if __name__=='__main__':
    main()
