"""Load raw node_low networks without assuming exact K*L0=1 after rounding."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),str(ROOT/'tools/analysis'),
              str(ROOT/'hpc/experiments/mini_temperature200_frames500'),
              str(ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry')]
from lss.data import normalize_dataset_edges,normalize_dataset_coordinates
from lss.engineering.geometry import boundary_constraints,local_length_scales,valid_geometry
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_physical import parse_lammps_data,sha
from prepare_rc_node_geometry import original_box
from select_rc_node_geometry import original_atoms

def read_network(index,manifest):
    record=manifest['datasets']['node_low']['records'][index]
    if index!=record['source_index'] or sha(Path(record['trajectory_path']))!=record['trajectory_sha256']:
        raise ValueError(f'Node source identity/hash mismatch {index}')
    source=Path(record['trajectory_path']).parent.parent/'runs'/f'network_{index:05d}'
    network=source/'network.lmp';script=source/'in.compression'
    lines=network.read_text().splitlines(keepends=True)
    coeff,bonds=parse_lammps_data(lines)
    n=int(next(line.split()[0] for line in lines[:12] if line.strip().endswith('atoms')))
    atoms,locations=original_atoms(lines,n);lower,box=original_box(lines)
    physical=torch.load(record['trajectory_path'],weights_only=False,map_location='cpu')[0]
    if len(physical.x)!=n or {tuple(sorted(map(int,p))) for p in physical.edge_index.T.tolist()}!=set(bonds):
        raise ValueError(f'Node physical topology mismatch {index}')
    raw=physical.clone();sim=[physical]
    normalize_dataset_edges([sim],edge_multiplicity=1,edge_vector_dim=2)
    normalize_dataset_coordinates([sim],mode='position_normalization',pos_dim=2)
    ref=sim[0];sides,fixed,lo,hi=boundary_constraints(ref,raw)
    model_planar=PlanarConstraints(ref.reference_context_positions[:,:2].numpy(),ref.edge_index.numpy(),box,.05)
    physical_planar=PlanarConstraints(atoms,ref.edge_index.numpy(),box,.05)
    zero=torch.zeros((n,2),dtype=ref.x.dtype)
    if not valid_geometry(ref,raw,torch.zeros(len(ref.edge_attr)),zero,sides,model_planar,
                          ref.reference_context_positions[:,:2]):
        raise ValueError(f'Pristine model geometry invalid {index}')
    if physical_planar.blocked_nodes(atoms,atoms).any():
        raise ValueError(f'Pristine physical geometry invalid {index}')
    degree=np.zeros(n,dtype=int)
    for a,b in bonds: degree[a]+=1;degree[b]+=1
    margin=np.min(np.stack(((atoms-lower)/box,(lower+box-atoms)/box)),axis=(0,2))
    text=script.read_text()
    if text.count('run 299800')!=1 or text.count('run 20000')!=1 or \
       f'velocity all create 1e-07 {record["thermal_seed"]}' not in text:
        raise ValueError(f'Unexpected raw node thermal script {index}')
    w=np.asarray([k*rest for _,k,rest in coeff.values()])
    if not np.isfinite(w).all() or any(k<=0 or rest<=0 for _,k,rest in coeff.values()):
        raise ValueError(f'Invalid original K/rest products {index}')
    return {'index':index,'source':source,'network':network,'script':script,'lines':lines,
            'coeff':coeff,'bonds':bonds,'atoms':atoms,'atom_locations':locations,'lower':lower,
            'box':box,'ref':ref,'physical':raw,'sides':sides,'fixed':fixed,'lo':lo,'hi':hi,
            'model_planar':model_planar,'physical_planar':physical_planar,'degree':degree,
            'margin':margin,'scales':local_length_scales(ref),'record':record,
            'original_w_max_abs_from_one':float(np.max(np.abs(w-1)))}

