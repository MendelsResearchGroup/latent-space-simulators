"""Freeze five-node-low geometry/K=1/L physical designs before any LAMMPS run."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from prepare_rc_physical import parse_lammps_data,sha,dump
from select_rc_node_geometry import original_atoms,ROOT,ORIGINAL_ROOT

import sys
sys.path[:0]=[str(ROOT/"src"),str(ROOT.parent/"MetaForge/src"),str(ROOT/"tools/analysis")]
from graph_utils.box import Box
from graph_utils import directional_side_indices_from_box
from lss.data import normalize_dataset_edges,normalize_dataset_coordinates
from lss.engineering.geometry import boundary_constraints,local_length_scales,valid_geometry
from lss.engineering.planarity import PlanarConstraints

OUT=ROOT/"notebooks/results/mini_temperature200_rc_edge_sensitivity/node_geometry_diverse5_mean01"
MODEL=ROOT/"notebooks/results/mini_temperature200_frames500/joint_low"
TRIALS=10
MAX_HALVINGS=16


def original_box(lines):
    def bounds(axis):
        fields=next(line.split() for line in lines if line.strip().endswith(f"{axis}lo {axis}hi"))
        return float(fields[0]),float(fields[1])
    x0,x1=bounds("x");y0,y1=bounds("y")
    return np.asarray([x0,y0]),np.asarray([x1-x0,y1-y0])


def periodic_length(points,a,b,box):
    vector=points[b]-points[a]
    vector-=np.round(vector/box)*box
    return float(np.linalg.norm(vector))


def read_network(index,manifest):
    source=ORIGINAL_ROOT/f"network_{index:05d}"
    network=source/"network.lmp";script=source/"in.compression"
    lines=network.read_text().splitlines(keepends=True)
    coeff,bonds=parse_lammps_data(lines)
    n=int(next(line.split()[0] for line in lines[:12] if line.strip().endswith("atoms")))
    atoms,atom_locations=original_atoms(lines,n)
    lower,box=original_box(lines)
    record=manifest["datasets"]["node_low"]["records"][index]
    physical=torch.load(record["trajectory_path"],weights_only=False,map_location="cpu")[0]
    if len(physical.x)!=n or {tuple(sorted(map(int,p))) for p in physical.edge_index.T.tolist()}!=set(bonds):
        raise ValueError(f"Node/topology mismatch network {index}")
    source_physical=physical.clone()
    sim=[physical]
    normalize_dataset_edges([sim],edge_multiplicity=1,edge_vector_dim=2)
    normalize_dataset_coordinates([sim],mode="position_normalization",pos_dim=2)
    ref=sim[0]
    sides,fixed,lo,hi=boundary_constraints(ref,source_physical)
    if max(abs(np.asarray([float(source_physical.box.x),float(source_physical.box.y)])-box))>1e-4:
        raise ValueError(f"Source box differs from original network {index}")
    model_planar=PlanarConstraints(ref.reference_context_positions[:,:2].numpy(),ref.edge_index.numpy(),box,.05)
    physical_planar=PlanarConstraints(atoms,ref.edge_index.numpy(),box,.05)
    zero=torch.zeros((n,2),dtype=ref.x.dtype)
    if not valid_geometry(ref,source_physical,torch.zeros(len(ref.edge_attr)),zero,sides,model_planar,
                          ref.reference_context_positions[:,:2]):
        raise ValueError(f"Pristine model geometry invalid {index}")
    if physical_planar.blocked_nodes(atoms,atoms).any():
        raise ValueError(f"Pristine original physical geometry invalid {index}")
    degree=np.zeros(n,dtype=int)
    for a,b in bonds:
        degree[a]+=1;degree[b]+=1
    normalized_margin=np.min(np.stack([(atoms-lower)/box,(lower+box-atoms)/box]),axis=(0,2))
    return {"index":index,"source":source,"network":network,"script":script,
            "lines":lines,"coeff":coeff,"bonds":bonds,"atoms":atoms,"atom_locations":atom_locations,
            "lower":lower,"box":box,"ref":ref,"physical":source_physical,
            "sides":sides,"fixed":fixed,"lo":lo,"hi":hi,"model_planar":model_planar,
            "physical_planar":physical_planar,"degree":degree,"margin":normalized_margin,
            "scales":local_length_scales(ref),"record":record}


def candidate_groups(info,stage):
    index=info["index"];top_union={row["node_id"] for objective in ("intra","inter")
                                 for row in stage["objectives"][objective]["top_nodes"]}
    result={}
    rng=random.Random(123+index)
    for objective in ("intra","inter"):
        top=stage["objectives"][objective]["top_nodes"]
        if len(top)!=math.ceil(.01*len(info["atoms"])) or any(info["fixed"][r["node_id"]] for r in top):
            raise ValueError(f"Invalid selected top nodes {index}/{objective}")
        pools=[];pool_metadata=[]
        for row in top:
            target=row["node_id"]
            candidates=sorted((node for node in range(len(info["atoms"]))
                               if not info["fixed"][node] and node not in top_union
                               and info["degree"][node]==info["degree"][target]),
                              key=lambda node:(abs(info["margin"][node]-info["margin"][target]),node))
            if len(candidates)<TRIALS:
                raise ValueError(f"Fewer than ten degree-matched interior controls {index}/{objective}/{target}")
            pool=candidates[:TRIALS]
            pools.append(pool)
            pool_metadata.append([{"node_id":node,"degree":int(info["degree"][node]),
                                   "boundary_margin_fraction":float(info["margin"][node]),
                                   "absolute_margin_difference":float(abs(info["margin"][node]-info["margin"][target]))}
                                  for node in pool])
        draws=[];seen=set()
        for trial in range(TRIALS):
            for attempt in range(10000):
                nodes=tuple(rng.choice(pool) for pool in pools)
                if len(set(nodes))==len(top) and nodes not in seen:
                    break
            else:
                raise ValueError(f"Cannot sample unique matched controls {index}/{objective}")
            seen.add(nodes)
            draws.append(list(nodes))
        result[objective]={"top_nodes":top,"control_pools":pool_metadata,"random_trials":draws}
    return result


def displacement(selection,objective,kind,trial,polarity,radius):
    top=selection[objective]["top_nodes"]
    nodes=([row["node_id"] for row in top] if kind=="top" else selection[objective]["random_trials"][trial])
    return [(node,(polarity*radius*np.asarray(top[slot]["direction_xy"],dtype=float)))
            for slot,node in enumerate(nodes)]


def feasible(info,moves):
    delta=np.zeros_like(info["atoms"])
    for node,vector in moves:
        delta[node]+=vector
    ref=info["ref"]
    q=torch.tensor(delta,dtype=ref.x.dtype)/info["scales"][:,None]
    previous=ref.reference_context_positions[:,:2]
    if not valid_geometry(ref,info["physical"],torch.zeros(len(ref.edge_attr)),q,
                          info["sides"],info["model_planar"],previous):
        return False,"model_geometry"
    edited=info["atoms"]+delta
    if info["physical_planar"].blocked_nodes(info["atoms"],edited).any():
        return False,"physical_planarity"
    # Recheck the physical original-geometry length and separation bounds.
    lengths=np.asarray([periodic_length(edited,a,b,info["box"]) for a,b in info["bonds"]])
    original=np.asarray([periodic_length(info["atoms"],a,b,info["box"]) for a,b in info["bonds"]])
    if (lengths<.25*original).any() or (lengths>1.75*original).any():
        return False,"physical_length"
    if ((edited<info["lower"]-1e-10)|(edited>info["lower"]+info["box"]+1e-10)).any():
        return False,"box_wrap"
    return True,"valid"


def edited_file(info,moves):
    result=list(info["lines"])
    new_atoms=info["atoms"].copy()
    node_changes=[]
    for node,vector in moves:
        new_atoms[node]+=vector
        fields=result[info["atom_locations"][node]].split()
        fields[4]=f"{new_atoms[node,0]:.10f}"
        fields[5]=f"{new_atoms[node,1]:.10f}"
        result[info["atom_locations"][node]]=" ".join(fields)+"\n"
        node_changes.append({"node_id":node,"original_xy":info["atoms"][node].tolist(),
                             "requested_delta_xy":vector.tolist(),
                             "edited_xy":[float(fields[4]),float(fields[5])],
                             "actual_delta_xy":(np.asarray([float(fields[4]),float(fields[5])])-info["atoms"][node]).tolist(),
                             "degree":int(info["degree"][node]),
                             "boundary_margin_fraction":float(info["margin"][node])})
    # The atom file is rounded at ten digits; compute rest/K from those exact
    # coordinates so the run file is self-consistent.
    for row in node_changes:
        new_atoms[row["node_id"]]=row["edited_xy"]
    selected={node for node,_ in moves}
    spring_changes=[]
    for (a,b),bond_type in info["bonds"].items():
        if a not in selected and b not in selected:
            continue
        line,old_k,old_rest=info["coeff"][bond_type]
        new_rest=periodic_length(new_atoms,a,b,info["box"])
        if new_rest<=0:
            raise ValueError("Collapsed edited spring")
        new_k=1/new_rest
        result[line]=f"{bond_type:7d}{new_k:14.10f}{new_rest:14.10f}\n"
        spring_changes.append({"node_i":a,"node_j":b,"bond_type":bond_type,
                               "original_k":old_k,"original_rest_length":old_rest,
                               "edited_k":round(new_k,10),"edited_rest_length":round(new_rest,10),
                               "edited_k_times_rest_minus_one":round(new_k,10)*round(new_rest,10)-1})
    return result,node_changes,spring_changes


def main():
    cohort=json.loads((OUT/"cohort_selection.json").read_text())
    ids=cohort["selected_ids"]
    if len(ids)!=5 or len(set(ids))!=5 or 93 not in ids:
        raise ValueError("Frozen five-network cohort changed")
    if (OUT/"frozen_designs.json").exists() or (OUT/"frozen_inputs").exists():
        raise FileExistsError("Refusing to overwrite node-geometry frozen designs")
    manifest=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    info={index:read_network(index,manifest) for index in ids}
    stage={index:json.loads((OUT/"stage1"/f"network_{index:05d}"/"selection_stage1.json").read_text()) for index in ids}
    for index, record in stage.items():
        if record["trajectory_id"] != index or record["ae_sha256"] != sha(MODEL/"ae.pt"):
            raise ValueError(f"Stage-one cohort/model mismatch for network {index}")
        if len(record["finite_diff_ladder"]) != 3 or sum(bool(row["within_tolerance"])
                 for row in record["finite_diff_ladder"]) < 2:
            raise ValueError(f"Stage-one finite-difference gate failed for network {index}")
        if max(float(value) for value in record["zero_edit_frame_parity_max_abs"].values()) > 1e-5:
            raise ValueError(f"Stage-one zero-edit parity failed for network {index}")
        if index == 107:
            diagnostic=record.get("precision_diagnostic")
            if not diagnostic or record["script_sha256"] != sha(Path(__file__).with_name("select_rc_node_geometry_precision.py")):
                raise ValueError("Network 107 precision diagnostic is absent or script changed")
            if diagnostic["analytic_relative_difference"] > .05:
                raise ValueError("Network 107 float64 analytic gradient shifted beyond 5%")
            if record["float32_failure_log_sha256"] != sha(OUT/"logs/stage1_4713223.zeus-master.log"):
                raise ValueError("Network 107 original precision failure log changed")
    selection={index:candidate_groups(info[index],stage[index]) for index in ids}
    initial_radius={index:stage[index]["candidate_radius"] for index in ids}
    checks=[];factor=None
    for halving in range(MAX_HALVINGS+1):
        trial_factor=2.0**(-halving)
        failures=[]
        for index in ids:
            for objective in ("intra","inter"):
                for kind,trial in [("top",-1)]+[("random",i) for i in range(TRIALS)]:
                    for polarity in (-1,1):
                        moves=displacement(selection[index],objective,kind,trial,polarity,
                                           initial_radius[index]*trial_factor)
                        okay,reason=feasible(info[index],moves)
                        if not okay:
                            failures.append({"trajectory_id":index,"objective":objective,"kind":kind,
                                             "trial":trial,"polarity":polarity,"reason":reason})
        checks.append({"halving":halving,"factor":trial_factor,"failed_count":len(failures),"failures":failures})
        if not failures:
            factor=trial_factor
            break
    dump(OUT/"geometry_attempts.json",{"status":"valid" if factor is not None else "blocked",
         "max_halvings":MAX_HALVINGS,"attempts":checks})
    if factor is None:
        raise ValueError("No common feasible radius scale for entire five-network cohort")
    inputs=OUT/"frozen_inputs"
    inputs.mkdir()
    designs=[];conditions=[];record_selection={}
    for index in ids:
        network=info[index]
        record_selection[str(index)]={"source":"node_low","trajectory_id":index,
            "partner_id":stage[index]["partner_id"],"nodes_total":len(network["atoms"]),
            "fixed_nodes":int(network["fixed"].sum()),"top_count":stage[index]["top_count"],
            "initial_radius":initial_radius[index],"actual_radius":initial_radius[index]*factor,
            "random_seed":123+index,"objectives":selection[index],
            "stage1_sha256":sha(OUT/"stage1"/f"network_{index:05d}"/"selection_stage1.json")}
        baseline_id=f"node_low_{index:05d}_000"
        baseline_dir=inputs/baseline_id
        baseline_dir.mkdir()
        baseline_file=baseline_dir/"network.lmp";baseline_script=baseline_dir/"in.compression"
        baseline_file.write_bytes(network["network"].read_bytes())
        baseline_script.write_bytes(network["script"].read_bytes())
        designs.append({"design_id":baseline_id,"source":"node_low","trajectory_id":index,
                        "network_path":str(baseline_file.relative_to(OUT)),"network_sha256":sha(baseline_file),
                        "script_path":str(baseline_script.relative_to(OUT)),"script_sha256":sha(baseline_script),
                        "node_changes":[],"spring_changes":[],"edit_count":0,
                        "source_trajectory_sha256":network["record"]["trajectory_sha256"]})
        for objective in ("intra","inter"):
            conditions.append({"source":"node_low","trajectory_id":index,"objective":objective,
                               "kind":"baseline","trial":-1,"polarity":0,"design_id":baseline_id,
                               "node_ids":[],"delta_xy":[]})
            for kind,trial in [("top",-1)]+[("random",i) for i in range(TRIALS)]:
                for polarity in (-1,1):
                    moves=displacement(selection[index],objective,kind,trial,polarity,
                                       initial_radius[index]*factor)
                    design_id=f"node_low_{index:05d}_{len([r for r in designs if r['trajectory_id']==index]):03d}"
                    directory=inputs/design_id;directory.mkdir()
                    lines,node_changes,spring_changes=edited_file(network,moves)
                    file=directory/"network.lmp";script=directory/"in.compression"
                    file.write_text("".join(lines));script.write_bytes(network["script"].read_bytes())
                    if any(abs(row["edited_k_times_rest_minus_one"])>1e-8 for row in spring_changes):
                        raise ValueError("Edited physical bond violates K=1/L")
                    designs.append({"design_id":design_id,"source":"node_low","trajectory_id":index,
                                    "network_path":str(file.relative_to(OUT)),"network_sha256":sha(file),
                                    "script_path":str(script.relative_to(OUT)),"script_sha256":sha(script),
                                    "node_changes":node_changes,"spring_changes":spring_changes,
                                    "edit_count":len(node_changes),"source_trajectory_sha256":network["record"]["trajectory_sha256"]})
                    conditions.append({"source":"node_low","trajectory_id":index,"objective":objective,
                                       "kind":kind,"trial":trial,"polarity":polarity,"design_id":design_id,
                                       "node_ids":[node for node,_ in moves],
                                       "delta_xy":[vector.tolist() for _,vector in moves]})
    if len(designs)!=225 or len(conditions)!=230:
        raise ValueError(f"Expected 225 designs /230 mappings, got {len(designs)}/{len(conditions)}")
    dump(OUT/"frozen_selection.json",{"status":"frozen_before_lammps","cohort_sha256":sha(OUT/"cohort_selection.json"),
         "global_radius_factor":factor,"geometry_attempts_sha256":sha(OUT/"geometry_attempts.json"),
         "ranking":"frozen AE physical-node derivative including geometry and K=1/L; intra mean gradient norm frames1/5/10/20; inter initial directional gradient norm",
         "controls":"ten degree-matched, nearest normalized boundary-margin interior nodes per slot; copy top displacement vectors; seed 123+network ID",
         "networks":record_selection})
    wrapper=ROOT.parent/"DL-course-project/.runtime/lammps/bin/lmp"
    binary=ROOT.parent/"DL-course-project/.runtime/lammps-2023/lammps/lmp"
    dump(OUT/"physical_protocol.json",{"status":"frozen_before_lammps",
         "source":"node_low","selected_ids":ids,"full_frames":1500,"primary_frames":[0,199],
         "fit_frames":[30,199],"primary_response":"box εy versus box εx, with separate OLS slopes vs frame",
         "model_reference_geometry":"observed x_t shifted by fixed physical node displacement for conditional attribution; K anchored to saved value plus (1/L_edited_original−1/L_original), no physical trajectory implied",
         "physical_input":"exact original per-network script/thermal seed and network except edited initial atoms and all incident Bond Coeffs rest/K=1/L; baseline byte-identical",
         "selection_sha256":sha(OUT/"frozen_selection.json"),
         "lammps_wrapper_sha256":sha(wrapper),"lammps_binary_sha256":sha(binary),
         "prepare_script_sha256":sha(Path(__file__)),
         "source_inputs":{str(index):{"network_sha256":sha(info[index]["network"]),
                                      "script_sha256":sha(info[index]["script"]),
                                      "trajectory_sha256":info[index]["record"]["trajectory_sha256"]}
                          for index in ids}})
    dump(OUT/"frozen_designs.json",{"protocol_sha256":sha(OUT/"physical_protocol.json"),
         "designs":designs,"conditions":conditions})
    print(json.dumps({"selected_ids":ids,"designs":len(designs),"mappings":len(conditions),
                      "global_radius_factor":factor},indent=2))


if __name__=="__main__":
    main()
