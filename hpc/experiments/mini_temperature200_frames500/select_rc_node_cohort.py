"""Choose five node-low development IDs by response-blind static diversity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from prepare_rc_physical import parse_lammps_data,sha,dump

ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT.parent/"MetaForge/results/mini_temperature_200_1500frames/low/mini_node_optimized_200_500/runs"
OUT=ROOT/"notebooks/results/mini_temperature200_rc_edge_sensitivity/node_geometry_diverse5_mean01"
COLUMNS=("mean_rest_length","cv_rest_length","mean_degree","sd_degree")


def main():
    if OUT.exists():
        raise FileExistsError(f"Existing cohort artifact: {OUT}")
    rows=[]
    for index in range(80,120):
        network=RUNS/f"network_{index:05d}"/"network.lmp"
        lines=network.read_text().splitlines(keepends=True)
        coeff,bonds=parse_lammps_data(lines)
        atom_count=int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms")))
        degrees=np.zeros(atom_count,dtype=float)
        for a,b in bonds:
            degrees[a]+=1;degrees[b]+=1
        lengths=np.asarray([value[2] for value in coeff.values() if value[1]>0],dtype=float)
        if len(lengths)!=len(bonds) or not np.isfinite(lengths).all() or (lengths<=0).any():
            raise ValueError(f"Invalid original positive network {index}")
        rows.append({"source":"node_low","trajectory_id":index,"nodes":atom_count,
                     "positive_springs":len(lengths),"mean_rest_length":float(lengths.mean()),
                     "cv_rest_length":float(lengths.std(ddof=0)/lengths.mean()),
                     "mean_degree":float(degrees.mean()),"sd_degree":float(degrees.std(ddof=0)),
                     "original_network_sha256":sha(network)})
    matrix=np.asarray([[row[column] for column in COLUMNS] for row in rows],dtype=float)
    mean=matrix.mean(0);std=matrix.std(0,ddof=0)
    active=std>1e-12
    if not active.any():
        raise ValueError("All static cohort descriptors have zero variance")
    standardized=(matrix[:,active]-mean[active])/std[active]
    selected=[93];steps=[]
    while len(selected)<5:
        scored=[]
        for row,vector in zip(rows,standardized):
            index=row["trajectory_id"]
            if index in selected:
                continue
            nearest=min(float(np.linalg.norm(vector-standardized[prior-80])) for prior in selected)
            scored.append((nearest,index))
        distance,index=min(scored,key=lambda item:(-item[0],item[1]))
        selected.append(index)
        steps.append({"selected_id":index,"minimum_standardized_distance_to_existing":distance})
    OUT.mkdir(parents=True)
    for row,vector in zip(rows,standardized):
        row["standardized_active_descriptors"]=vector.tolist()
    dump(OUT/"cohort_selection.json",{"status":"frozen_before_geometry_ranking_or_physics",
         "candidate_ids":list(range(80,120)),"start_id":93,"selected_ids":selected,
         "selection_rule":"greedy farthest-first Euclidean distance in standardized static descriptors, tie lowest ID",
         "descriptors":list(COLUMNS),"active_descriptors":[name for name,flag in zip(COLUMNS,active) if flag],
         "dropped_zero_variance_descriptors":[name for name,flag in zip(COLUMNS,active) if not flag],
         "candidate_mean":mean.tolist(),"candidate_sd":std.tolist(),
         "selection_steps":steps,"candidates":rows,"script_sha256":sha(Path(__file__))})
    print(json.dumps({"selected_ids":selected,"steps":steps},indent=2))


if __name__=="__main__":
    main()
