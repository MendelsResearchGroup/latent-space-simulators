"""Export independent physical position/rest and additive stiffness edits."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT=Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path[:0]=[str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry')]
from prepare_rc_physical import parse_lammps_data
from prepare_rc_node_geometry import periodic_length

def edited_file(info,node_moves,stiffness_moves):
    """Return LAMMPS lines; deltaK never depends on the new rest length."""
    result=list(info['lines']);atoms=info['atoms'].copy()
    node_changes=[];changed_nodes=set()
    for node,vector in node_moves:
        node=int(node)
        if node in changed_nodes or bool(info['fixed'][node]):
            raise ValueError(f'Duplicate or fixed node edit {node}')
        changed_nodes.add(node)
        atoms[node]+=np.asarray(vector,float)
        fields=result[info['atom_locations'][node]].split()
        fields[4]=f'{atoms[node,0]:.10f}';fields[5]=f'{atoms[node,1]:.10f}'
        result[info['atom_locations'][node]]=' '.join(fields)+'\n'
        atoms[node]=[float(fields[4]),float(fields[5])]
        node_changes.append({'node_id':node,'requested_delta_xy':np.asarray(vector,float).tolist(),
            'actual_delta_xy':(atoms[node]-info['atoms'][node]).tolist()})
    stiffness_by_type={}
    for edge_id,bond_type,delta_k in stiffness_moves:
        bond_type=int(bond_type);edge_id=int(edge_id);delta_k=float(delta_k)
        if bond_type in stiffness_by_type or bond_type not in info['coeff']:
            raise ValueError(f'Duplicate/missing spring type {bond_type}')
        stiffness_by_type[bond_type]=(edge_id,delta_k)
    spring_changes=[]
    for (a,b),bond_type in info['bonds'].items():
        moved=a in changed_nodes or b in changed_nodes
        stiff=bond_type in stiffness_by_type
        if not moved and not stiff: continue
        line,old_k,old_rest=info['coeff'][bond_type]
        rest=periodic_length(atoms,a,b,info['box']) if moved else old_rest
        delta_k=stiffness_by_type[bond_type][1] if stiff else 0.0
        new_k=old_k+delta_k
        if not np.isfinite(rest) or rest<=0 or not np.isfinite(new_k) or new_k<.5*old_k-1e-9:
            raise ValueError(f'Invalid independent spring edit {bond_type}')
        rounded_k=round(new_k,10);rounded_rest=round(rest,10)
        result[line]=f'{bond_type:7d}{rounded_k:14.10f}{rounded_rest:14.10f}\n'
        spring_changes.append({'node_i':a,'node_j':b,'bond_type':bond_type,
            'original_k':old_k,'original_rest_length':old_rest,'requested_delta_k':delta_k,
            'edited_k':rounded_k,'edited_rest_length':rounded_rest,
            'moved_incident_node':moved,'explicit_stiffness_edit':stiff})
    if set(stiffness_by_type)!={row['bond_type'] for row in spring_changes if row['explicit_stiffness_edit']}:
        raise ValueError('Stiffness edit not mapped to a physical spring')
    parsed,bonds=parse_lammps_data(result)
    if bonds!=info['bonds']:
        raise ValueError('Export changed physical topology')
    for bond_type,(line,old_k,old_rest) in info['coeff'].items():
        _,seen_k,seen_rest=parsed[bond_type]
        row=next((item for item in spring_changes if item['bond_type']==bond_type),None)
        expected_k=old_k if row is None else row['edited_k']
        expected_rest=old_rest if row is None else row['edited_rest_length']
        if abs(seen_k-expected_k)>1e-10 or abs(seen_rest-expected_rest)>1e-10:
            raise ValueError(f'Physical export parse-back mismatch {bond_type}')
        if row is None and result[line]!=info['lines'][line]:
            raise ValueError(f'Untouched spring bytes changed {bond_type}')
        if row is not None and not row['explicit_stiffness_edit'] and abs(seen_k-old_k)>1e-10:
            raise ValueError(f'Node movement changed K {bond_type}')
        if row is not None and not row['moved_incident_node'] and abs(seen_rest-old_rest)>1e-10:
            raise ValueError(f'Stiffness edit changed rest length {bond_type}')
    return result,node_changes,spring_changes
