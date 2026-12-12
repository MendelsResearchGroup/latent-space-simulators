"""Freeze larger AE40 edits with original measurement-side node IDs fixed."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry')]
from lss.engineering.geometry import model_geometry
from prepare_rc_physical import dump,sha

LARGER_CODE=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry_larger'
spec=importlib.util.spec_from_file_location('ae40_larger_recipe_helpers',LARGER_CODE/'prepare.py')
helpers=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)

OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry_larger/fixed_boundary_v2'
IDS=helpers.IDS
TRIALS=helpers.TRIALS
FACTORS=tuple(2.0**(-i) for i in range(helpers.MAX_HALVINGS+1))
MIN_FACTOR=helpers.MIN_FACTOR


def feasible_fixed_sides(info,moves):
    """Historical geometry gate minus re-quantiling; side IDs remain fixed."""
    delta=np.zeros_like(info['atoms'])
    for node,vector in moves:
        if bool(info['fixed'][node]):
            return False,'fixed_boundary_node_moved'
        delta[node]+=vector
    if not np.isfinite(delta).all():
        return False,'nonfinite_displacement'
    ref=info['ref']
    q=torch.tensor(delta,dtype=ref.x.dtype)/info['scales'][:,None]
    _,position,_,lengths,box=model_geometry(ref,info['physical'],
        torch.zeros(len(ref.edge_attr)),q)
    original_lengths=ref.reference_context_edge_attr[:,2]
    if not bool(torch.isfinite(position).all()):
        return False,'model_nonfinite'
    if bool(((lengths<.25*original_lengths)|(lengths>1.75*original_lengths)).any()):
        return False,'model_length'
    pairs=torch.triu_indices(len(position),len(position),1)
    distance=position[pairs[1]]-position[pairs[0]]
    distance-=torch.round(distance/box)*box
    original=ref.reference_context_positions[:,:2]
    original_distance=original[pairs[1]]-original[pairs[0]]
    original_distance-=torch.round(original_distance/box)*box
    if float(distance.norm(dim=1).min())<.1*float(original_distance.norm(dim=1).min()):
        return False,'model_separation'
    if info['model_planar'].blocked_nodes(original.numpy(),position.numpy()).any():
        return False,'model_planarity_or_path'
    edited=info['atoms']+delta
    if info['physical_planar'].blocked_nodes(info['atoms'],edited).any():
        return False,'physical_planarity_or_path'
    physical_lengths=np.asarray([helpers.prior.periodic_length(edited,a,b,info['box'])
                                 for a,b in info['bonds']])
    old_lengths=np.asarray([helpers.prior.periodic_length(info['atoms'],a,b,info['box'])
                            for a,b in info['bonds']])
    if np.any((physical_lengths<.25*old_lengths)|(physical_lengths>1.75*old_lengths)):
        return False,'physical_length'
    if np.any((edited<info['lower']-1e-10)|(edited>info['lower']+info['box']+1e-10)):
        return False,'physical_box_wrap'
    return True,'valid'


def stage():
    torch.set_num_threads(4)
    manifest=json.loads(helpers.MANIFEST.read_text())
    info={index:helpers.prior.read_network(index,manifest) for index in IDS}
    selection={};metadata={};attempts={};factors={}
    for index in IDS:
        objectives,meta=helpers.select_from_frozen_gradients(info[index],index)
        groups=helpers.matched_groups(info[index],objectives,index)
        selection[index]=groups;metadata[index]=meta
        radius=helpers.REQUESTED_FRACTION*float(np.mean(
            [row[2] for row in info[index]['coeff'].values()]))
        checked=[];factor=None
        for candidate in FACTORS:
            failures=[]
            for objective in ('intra','inter'):
                for kind,trial in [('top',-1)]+[('random',j) for j in range(TRIALS)]:
                    for polarity in (-1,1):
                        moves=helpers.moves_for(groups,objective,kind,trial,polarity,
                                                radius*candidate)
                        okay,reason=feasible_fixed_sides(info[index],moves)
                        if not okay:
                            failures.append([objective,kind,trial,polarity,reason])
            checked.append({'factor':candidate,'failures':failures})
            if not failures:
                factor=candidate;break
        attempts[index]=checked;factors[index]=factor
        if factor is None or factor<MIN_FACTOR:
            raise ValueError(f'Physical geometry factor {factor} below {MIN_FACTOR} for {index}')
    return info,selection,metadata,attempts,factors


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'frozen_inputs').exists():
        raise FileExistsError('Designs already frozen')
    info,selection,metadata,attempts,factors=stage()
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'geometry_attempts.json',{str(k):v for k,v in attempts.items()})
    inputs=OUT/'frozen_inputs';inputs.mkdir()
    designs=[];conditions=[];signatures={};amplitudes={}
    for index in IDS:
        source=info[index]
        mean_rest=float(np.mean([row[2] for row in source['coeff'].values()]))
        radius=helpers.REQUESTED_FRACTION*mean_rest
        amplitude={'mean_original_rest_length':mean_rest,'requested_max_displacement':radius,
            'achieved_max_displacement':radius*factors[index],'geometry_factor':factors[index],
            'top_count':metadata[index]['top_count'],'movable_count':metadata[index]['movable_count']}
        for objective in ('intra','inter'):
            relative=np.asarray([r['relative_displacement_magnitude']
                                 for r in selection[index][objective]['top_nodes']])
            amplitude[objective]={'requested_selected_rms_displacement':float(radius*np.sqrt(np.mean(relative**2))),
                'achieved_selected_rms_displacement':float(radius*factors[index]*np.sqrt(np.mean(relative**2))),
                'max_selected_gradient_norm':float(max(r['gradient_norm'] for r in selection[index][objective]['top_nodes']))}
        amplitudes[str(index)]=amplitude
        for objective in ('intra','inter'):
            for kind,trial in [('baseline',-1),('top',-1)]+[('random',j) for j in range(TRIALS)]:
                for polarity in ((0,) if kind=='baseline' else (-1,1)):
                    moves=[] if kind=='baseline' else helpers.moves_for(selection[index],objective,kind,trial,
                                                                         polarity,radius*factors[index])
                    signature=(index,tuple(sorted((node,tuple(vector)) for node,vector in moves)))
                    if signature not in signatures:
                        design_id=f'stiffness_low_{index:05d}_{sum(d["trajectory_id"]==index for d in designs):03d}'
                        directory=inputs/design_id;directory.mkdir()
                        if kind=='baseline':
                            data=source['network'].read_bytes();node_changes=[];spring_changes=[]
                        else:
                            lines,node_changes,spring_changes=helpers.prior.edited_file(source,moves)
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
        raise ValueError(f'Unexpected matrix {len(designs)} designs/{len(conditions)} conditions')
    dump(OUT/'frozen_selection.json',{'model':'AE40 joint low seed123',
        'model_sha256':sha(helpers.MODEL/'ae.pt'),
        'model_recipe_sha256':sha(helpers.MODEL/'recipe.json'),
        'ids':IDS,'frames':helpers.FRAMES,'requested_top_fraction_of_movable':.05,
        'requested_max_displacement_fraction_mean_rest':helpers.REQUESTED_FRACTION,
        'minimum_allowed_geometry_factor':MIN_FACTOR,
        'original_fixed_side_indices':{str(i):{name:list(map(int,values)) for name,values in info[i]['sides'].items()}
                                       for i in IDS},
        'constraint_change':'Do not re-quantile side membership during selection; fixed original side nodes remain immobile. All length/separation/planarity/path/box checks retained.',
        'control_rule':'Ten distinct groups, exact-degree nearest-boundary-margin; target vectors transplanted slotwise',
        'gradient_route':'saved v2 conditional AE sensitivity only; no new ranking/training',
        'source_gradients':{str(k):v for k,v in metadata.items()},
        'selection':{str(k):v for k,v in selection.items()},
        'amplitudes':amplitudes,'prepare_sha256':sha(Path(__file__)),
        'larger_recipe_helper_sha256':sha(LARGER_CODE/'prepare.py'),
        'prior_export_helper_sha256':sha(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry/prepare.py')})
    wrapper=ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'
    binary=ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'
    dump(OUT/'physical_protocol.json',{'status':'frozen_before_lammps','ids':IDS,
        'original_thermal_seed':{str(i):904298+i for i in IDS},
        'saved_frames':51,'md_cadence':200,'fit_frames':[10,50],
        'endpoints':[5,10,20,30,40,50],
        'primary':'fixed ORIGINAL side-node fitted p frames10-50; paired signed delta and absolute change',
        'secondary':'full DeltaLy motion shift RMS frames0-50; box response and endpoints',
        'mechanics':'original w=K*L0 conserved on each incident edge; Knew=w/L0new; topology, box, angles, mass and thermal script otherwise original',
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
