"""Read-only decomposition of the stopped ID95 geometry feasibility gate."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry'),
              str(Path(__file__).resolve().parent)]
study_path=Path(__file__).resolve().with_name('prepare.py')
study_spec=importlib.util.spec_from_file_location('ae40_node_geometry_larger_prepare',study_path)
study=importlib.util.module_from_spec(study_spec)
study_spec.loader.exec_module(study)
from graph_utils import directional_side_indices_from_box
from lss.engineering.geometry import model_geometry
from prepare_rc_physical import dump,sha

INDEX=95
FACTORS=(1.0,.5,.25,.2,.125)
OUT=study.OUT/'geometry_diagnosis_95.json'


def pairs(planar,ids):
    return [{'edge_a':planar.edges[planar.i[p]].tolist(),
             'edge_b':planar.edges[planar.j[p]].tolist(),
             'shared_node':bool(planar.shared[p]),'pair_index':int(p)}
            for p in np.asarray(ids,dtype=int).tolist()]


def details(info,moves):
    n=len(info['atoms'])
    delta=np.zeros_like(info['atoms'])
    for node,vector in moves:
        delta[node]+=vector
    ref=info['ref'];physical=info['physical'];planar=info['model_planar']
    q=torch.tensor(delta,dtype=ref.x.dtype)/info['scales'][:,None]
    _,position,_,lengths,box=model_geometry(ref,physical,torch.zeros(len(ref.edge_attr)),q)
    original_length=ref.reference_context_edge_attr[:,2]
    invalid_length=((lengths<.25*original_length)|(lengths>1.75*original_length)).numpy()
    edge_index=ref.edge_index.long().numpy()
    length_edges=sorted({tuple(sorted(map(int,edge_index[:,i]))) for i in np.flatnonzero(invalid_length)})
    coordinates=position.numpy();previous=ref.reference_context_positions[:,:2].numpy()
    pair_index=torch.triu_indices(n,n,1)
    distances=position[pair_index[1]]-position[pair_index[0]]
    distances-=torch.round(distances/box)*box
    original=ref.reference_context_positions[:,:2]
    original_distance=original[pair_index[1]]-original[pair_index[0]]
    original_distance-=torch.round(original_distance/box)*box
    threshold=.1*float(original_distance.norm(dim=1).min())
    too_close=np.flatnonzero((distances.norm(dim=1)<threshold).numpy())
    close_nodes=[pair_index[:,i].tolist() for i in too_close]
    winding=np.round((coordinates[planar.edges[:,1]]-coordinates[planar.edges[:,0]])/planar.box)
    changed_edges=planar.edges[np.any(winding!=planar.images,axis=1)].tolist()
    _,old_vec=planar.segments(previous);_,new_vec=planar.segments(coordinates)
    motion=new_vec-old_vec;denominator=np.sum(motion*motion,axis=1)
    t=np.clip(np.divide(-np.sum(old_vec*motion,axis=1),denominator,
        out=np.zeros(len(motion)),where=denominator>0),0,1)
    collapsed=planar.edges[np.linalg.norm(old_vec+t[:,None]*motion,axis=1)<=planar.tolerance].tolist()
    candidate_clearance=pairs(planar,planar.violating_pairs(coordinates,enforce_clearance=True))
    candidate_contact=pairs(planar,planar.violating_pairs(coordinates,enforce_clearance=False))
    swept=pairs(planar,planar.swept_pairs(previous,coordinates))
    model_blocked=np.flatnonzero(planar.blocked_nodes(previous,coordinates)).tolist()
    probe=copy.deepcopy(physical);probe.x=position.detach()
    current=directional_side_indices_from_box(probe,quantile=.1)
    membership={name:{'lost':sorted(set(info['sides'][name])-set(current[name])),
                      'gained':sorted(set(current[name])-set(info['sides'][name]))}
                for name in info['sides']}
    edited=info['atoms']+delta
    physical_planar=info['physical_planar']
    physical_clearance=pairs(physical_planar,physical_planar.violating_pairs(edited,enforce_clearance=True))
    physical_contact=pairs(physical_planar,physical_planar.violating_pairs(edited,enforce_clearance=False))
    physical_swept=pairs(physical_planar,physical_planar.swept_pairs(info['atoms'],edited))
    physical_blocked=np.flatnonzero(physical_planar.blocked_nodes(info['atoms'],edited)).tolist()
    physical_lengths=np.asarray([study.prior.periodic_length(edited,a,b,info['box']) for a,b in info['bonds']])
    original_lengths=np.asarray([study.prior.periodic_length(info['atoms'],a,b,info['box']) for a,b in info['bonds']])
    bad_physical_edges=[list(pair) for pair,bad in zip(info['bonds'],
        (physical_lengths<.25*original_lengths)|(physical_lengths>1.75*original_lengths)) if bad]
    box_wrap_nodes=np.flatnonzero(np.any((edited<info['lower']-1e-10)|
        (edited>info['lower']+info['box']+1e-10),axis=1)).tolist()
    return {'moved_nodes':[int(node) for node,_ in moves],
        'max_move':float(np.linalg.norm(delta,axis=1).max()),
        'rms_selected_move':float(np.sqrt(np.mean(np.linalg.norm(delta[[node for node,_ in moves]],axis=1)**2))),
        'model_nonfinite':not bool(torch.isfinite(position).all()),
        'model_length_bad_edges':length_edges,'model_separation_threshold':threshold,
        'model_separation_bad_pairs':close_nodes,
        'model_periodic_winding_changed_edges':changed_edges,
        'model_swept_collapsed_edges':collapsed,
        'model_candidate_clearance_pairs':candidate_clearance,
        'model_candidate_real_contact_pairs':candidate_contact,
        'model_swept_contact_pairs':swept,
        'model_planar_blocked_nodes':model_blocked,
        'boundary_membership_changes':membership,
        'physical_candidate_clearance_pairs':physical_clearance,
        'physical_candidate_real_contact_pairs':physical_contact,
        'physical_swept_contact_pairs':physical_swept,
        'physical_planar_blocked_nodes':physical_blocked,
        'physical_length_bad_edges':bad_physical_edges,
        'physical_box_wrap_nodes':box_wrap_nodes}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(4)
    manifest=json.loads(study.MANIFEST.read_text())
    info=study.prior.read_network(INDEX,manifest)
    objectives,meta=study.select_from_frozen_gradients(info,INDEX)
    selection=study.matched_groups(info,objectives,INDEX)
    mean_rest=float(np.mean([row[2] for row in info['coeff'].values()]))
    radius=study.REQUESTED_FRACTION*mean_rest
    rows=[]
    for factor in FACTORS:
        for objective in ('intra','inter'):
            for kind,trial in [('top',-1)]+[('random',j) for j in range(study.TRIALS)]:
                for polarity in (-1,1):
                    moves=study.moves_for(selection,objective,kind,trial,polarity,radius*factor)
                    valid,reason=study.prior.feasible(info,moves)
                    explain=(factor in (.25,.2) and not valid)
                    rows.append({'factor':factor,'objective':objective,'kind':kind,'trial':trial,
                                 'polarity':polarity,'valid':bool(valid),'first_reason':reason,
                                 'details':details(info,moves) if explain else None})
        subset=[row for row in rows if row['factor']==factor]
        print('FACTOR',factor,'valid',sum(row['valid'] for row in subset),'/',len(subset),
              'failures',[(row['objective'],row['kind'],row['trial'],row['polarity'],row['first_reason'])
                          for row in subset if not row['valid']],flush=True)
    summary=[]
    for factor in FACTORS:
        sub=[row for row in rows if row['factor']==factor]
        summary.append({'factor':factor,'valid':sum(r['valid'] for r in sub),'total':len(sub),
                        'top_valid':sum(r['valid'] for r in sub if r['kind']=='top'),
                        'top_total':sum(r['kind']=='top' for r in sub),
                        'random_valid':sum(r['valid'] for r in sub if r['kind']=='random'),
                        'random_total':sum(r['kind']=='random' for r in sub),
                        'first_reasons':{reason:sum(r['first_reason']==reason for r in sub)
                                         for reason in sorted({r['first_reason'] for r in sub})}})
    payload={'question':'What exact geometry condition forced ID95 factor .125?',
              'network_id':INDEX,'frozen_gradient_csv_sha256':meta['gradient_csv_sha256'],
              'original_network_sha256':sha(info['network']),
              'model_sha256':sha(study.MODEL/'ae.pt'),
              'requested_max_displacement':radius,
              'requested_fraction_mean_original_rest':study.REQUESTED_FRACTION,
              'selected_nodes':{o:[r['node_id'] for r in selection[o]['top_nodes']]
                                for o in selection},
              'control_groups':{o:selection[o]['random_trials'] for o in selection},
              'summary':summary,'conditions':rows,
              'diagnostic_script_sha256':sha(Path(__file__))}
    payload=json.loads(json.dumps(payload,default=lambda value:value.tolist() if hasattr(value,'tolist') else str(value)))
    dump(OUT,payload)
    print(json.dumps(summary,indent=2),flush=True)
    for row in rows:
        if row['factor'] in (.25,.2) and not row['valid']:
            d=row['details']
            print(row['factor'],row['objective'],row['kind'],row['trial'],row['polarity'],
                row['first_reason'],'nodes',d['moved_nodes'],'model_planar',d['model_planar_blocked_nodes'],
                'real_contacts',d['model_candidate_real_contact_pairs'],
                'clearance',d['model_candidate_clearance_pairs'],
                'swept',d['model_swept_contact_pairs'],
                'membership',d['boundary_membership_changes'],flush=True)


if __name__=='__main__':
    main()
