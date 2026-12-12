"""Targeted exact-zero physical export and directed-copy mapping check."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_autonomous_within_joint_v1.route import spring_mapping
from hpc.experiments.ae40_coordinate_joint_zero_v1 import export_design

def main():
    index=85
    manifest=json.loads(base.MANIFEST.read_text())
    info=base.old_rank.read_network(index,manifest)
    sim,_=observed.load_prefix({'params':{'edge_multiplicity':1,'edge_vector_dim':2}},manifest,index,(0,))
    graph=sim[0]
    bonds,mapping,baseline=spring_mapping(info,graph)
    spring=0;typ=bonds[spring][1];old_k=float(baseline[spring])
    lines,nodes,changed=export_design.edited_file(info,[],[(spring,typ,-old_k)])
    zero=next(row for row in changed if row['bond_type']==typ)
    if nodes or zero['edited_k']!=0.0 or zero['edited_rest_length']!=zero['original_rest_length']:
        raise ValueError('Exact-zero spring export changed geometry or failed')
    edge_k=graph.reference_context_edge_attr[:,3].double().clone()
    old_route_residual=float((edge_k[mapping==spring]-baseline[spring]).abs().max())
    edge_k[mapping==spring]=0.0
    if int((mapping==spring).sum())<1 or not bool((edge_k[mapping==spring]==0).all()) or \
       int(graph.edge_index.shape[1])!=len(mapping) or len(bonds)!=len(info['bonds']):
        raise ValueError('Directed graph copy mapping or topology changed')
    parsed,parsed_bonds=export_design.parse_lammps_data(lines)
    if parsed_bonds!=info['bonds'] or parsed[typ][1]!=0.0 or len(parsed)!=len(info['coeff']):
        raise ValueError('Zero-K parse-back or topology changed')
    out={'trajectory_id':index,'physical_springs':len(bonds),'directed_graph_edges':len(mapping),
         'zeroed_physical_spring_index':spring,'zeroed_bond_type':typ,'directed_copies_zeroed':int((mapping==spring).sum()),
         'old_route_zero_residual_abs':old_route_residual,'exported_k':zero['edited_k'],'source_network_sha256':base.sha(info['network']),
         'exporter_sha256':base.sha(Path(export_design.__file__))}
    base.dump(ROOT/'notebooks/results/ae40_coordinate_joint_zero_v1/zero_export_audit.json',out)
    print(out,flush=True)

if __name__=='__main__':main()
