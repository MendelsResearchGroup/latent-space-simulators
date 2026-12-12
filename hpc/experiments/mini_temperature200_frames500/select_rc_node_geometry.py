"""Frozen-AE node-position derivatives with consistent geometry and K=1/L."""
from __future__ import annotations

import copy
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"src"),str(ROOT.parent/"MetaForge/src"),str(ROOT/"tools/analysis")]
from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.simulation import batch_delta_graphs
from lss.dynamics.training import encode_frame_latent
from lss.engineering.geometry import boundary_constraints
from run_200md_rc_edge_sensitivity import load_one
from prepare_rc_physical import parse_lammps_data,sha,dump

BASE=ROOT/"notebooks/results/mini_temperature200_rc_edge_sensitivity"
MODEL=ROOT/"notebooks/results/mini_temperature200_frames500/joint_low"
ORIGINAL_ROOT=ROOT.parent/"MetaForge/results/mini_temperature_200_1500frames/low/mini_node_optimized_200_500/runs"
FRAMES=(1,5,10,20)


def original_atoms(lines,n):
    header=next(i for i,line in enumerate(lines) if line.startswith("Atoms #"))
    atoms=np.empty((n,2),dtype=np.float64)
    locations={}
    for line in range(header+2,header+2+n):
        fields=lines[line].split()
        atom=int(fields[0])-1
        atoms[atom]=[float(fields[4]),float(fields[5])]
        locations[atom]=line
    if set(locations)!=set(range(n)):
        raise ValueError("Unexpected original atom IDs")
    return atoms,locations


def min_image(position,index,box):
    vector=position[index[1]]-position[index[0]]
    vector=vector-torch.round(vector/box)*box
    return vector,torch.linalg.vector_norm(vector,dim=1)


def latent_for_delta(bundle,sim,original,delta,frame):
    """Shift observed x_t and reference x0 alike; rebuild both feature routes."""
    ref=sim[0]
    index=ref.edge_index.long()
    half=ref.reference_box_half_extent.to(delta)
    original_t=torch.as_tensor(original,dtype=delta.dtype)
    physical_box=2*half
    baseline_rest=min_image(original_t,index,physical_box)[1]
    edited_rest=min_image(original_t+delta,index,physical_box)[1]
    if (edited_rest<=0).any():
        raise ValueError("Collapsed original rest length")
    # Anchoring retains exact serialized zero-edit K despite six-digit source
    # rounding, while dK/dx is that of the desired 1/L law.
    stiffness=ref.reference_context_edge_attr[:,3]+(1/edited_rest-1/baseline_rest)
    shifted=[]
    for graph in sim[:frame+1]:
        result=copy.copy(graph)
        result.x=graph.x.clone()
        result.x[:,:2]=graph.x[:,:2]+delta/half
        if hasattr(graph,"pos") and isinstance(graph.pos,torch.Tensor):
            result.pos=result.x[:,:2]
        vector,length=min_image(result.x[:,:2],index,graph.box_tensor.to(delta))
        result.edge_attr=torch.cat([vector,length[:,None],stiffness[:,None]],dim=1)
        shifted.append(result)
    physical_ref=ref.reference_context_positions[:,:2]+delta
    vector,length=min_image(physical_ref,index,physical_box)
    shifted[0].reference_context_positions=physical_ref
    shifted[0].reference_context_edge_attr=torch.cat([vector,length[:,None],stiffness[:,None]],dim=1)
    packed=batch_delta_graphs([shifted],[(0,frame)],pos_dim=2,device="cpu",
                              node_feature_mode=bundle["params"]["node_feature_mode"],
                              edge_mode=bundle["params"]["edge_mode"])
    norm=bundle["normalizers"]
    node=(packed["node_feature"]-norm["node_feature_mean"])/norm["node_feature_std"]
    edge=(packed["edge_attr"]-norm["edge_mean"])/norm["edge_std"]
    reference=(packed["ref_edge_attr"]-norm["ref_edge_mean"])/norm["ref_edge_std"]
    z,_=bundle["ae"].encode(node,packed["ref_pos"],edge,reference,
                            packed["edge_index"],packed["batch"])
    return z[0]


def main(index, out):
    original=ORIGINAL_ROOT/f"network_{index:05d}"/"network.lmp"
    OUT=out
    if OUT.exists():
        raise FileExistsError(f"Node geometry study already exists: {OUT}")
    torch.set_num_threads(4)
    recipe=json.loads((MODEL/"propagator_recipe.json").read_text())
    bundle=load_experiment_bundle(MODEL/"propagator.pt",cfg=recipe["config"],device="cpu")
    bundle["ae"].eval()
    for p in bundle["ae"].parameters():
        p.requires_grad_(False)
    manifest=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    sim=load_one(bundle,manifest,"node_low",index)[:21]
    raw=copy.deepcopy(sim[0])
    # The physical graph for boundary classification is the stored frame0
    # physical-coordinate reference, reconstructed from preserved context.
    raw.x=sim[0].reference_context_positions.detach().clone()
    raw.edge_attr=sim[0].reference_context_edge_attr.detach().clone()
    from graph_utils.box import Box
    half=sim[0].reference_box_half_extent
    center=sim[0].reference_box_center
    raw.box=Box(float(center[0]-half[0]),float(center[0]+half[0]),
                float(center[1]-half[1]),float(center[1]+half[1]),-.1,.1)
    sides,fixed,lower,upper=boundary_constraints(sim[0],raw)
    nodes=len(raw.x)
    top_count=math.ceil(.01*nodes)
    if top_count>int((~fixed).sum()):
        raise ValueError("Fewer movable nodes than top-one-percent count")
    lines=original.read_text().splitlines(keepends=True)
    atoms,_=original_atoms(lines,nodes)
    coeff,bonds=parse_lammps_data(lines)
    pairs={tuple(sorted(map(int,edge))) for edge in sim[0].edge_index.T.tolist()}
    if pairs!=set(bonds):
        raise ValueError("Original LAMMPS/model topology mismatch")
    physical_box=np.asarray([float(2*half[0]),float(2*half[1])])
    rest=np.asarray([value[2] for value in coeff.values()])
    radius=.01*float(rest.mean())
    expected_k=max(abs(coeff[bonds[p]][1]-float(sim[0].reference_context_edge_attr[i,3]))
                   for i,p in enumerate(map(lambda edge:tuple(sorted(map(int,edge))),sim[0].edge_index.T.tolist())))
    if expected_k>5.1e-7:
        raise ValueError("Model/physical original K mismatch")
    delta=torch.zeros((nodes,2),dtype=sim[0].x.dtype,requires_grad=True)
    z0=latent_for_delta(bundle,sim,atoms,delta,0)
    standard=encode_frame_latent(bundle["ae"],sim,0,pos_dim=2,
                                 node_feature_mode=bundle["params"]["node_feature_mode"],
                                 normalizers=bundle["normalizers"],device="cpu")
    initial=pd.read_csv(MODEL/"test/low_temperature_latents.csv")
    target=initial.loc[(initial.source=="node_low")&(initial.trajectory_id==index)&(initial.frame==0)]
    if len(target)!=1:
        raise ValueError("Frozen target latent missing")
    saved=torch.tensor(target[["z0","z1"]].iloc[0].to_numpy(float),dtype=z0.dtype)
    candidates=[]
    for candidate_index in range(40,80):
        candidate=initial.loc[(initial.source=="node_low")&(initial.trajectory_id==candidate_index)&(initial.frame==0)]
        if len(candidate)!=1:
            raise ValueError(f"Frozen calibration partner {candidate_index} missing")
        candidate_z=torch.tensor(candidate[["z0","z1"]].iloc[0].to_numpy(float),dtype=z0.dtype)
        candidates.append((float((z0.detach()-candidate_z).norm()),candidate_index,candidate_z))
    _,partner_id,partner_z=min(candidates,key=lambda value:(value[0],value[1]))
    parity=float((z0.detach()-standard.detach()).abs().max())
    saved_parity=float((z0.detach()-saved).abs().max())
    if parity>1e-5 or saved_parity>1e-5:
        raise ValueError(f"Zero-edit AE parity failed: standard {parity}, saved {saved_parity}")
    frame_parity={0:parity}
    for frame in FRAMES:
        custom=latent_for_delta(bundle,sim,atoms,delta,frame).detach()
        standard_frame=encode_frame_latent(bundle["ae"],sim,frame,pos_dim=2,
                            node_feature_mode=bundle["params"]["node_feature_mode"],
                            normalizers=bundle["normalizers"],device="cpu").detach()
        frame_parity[frame]=float((custom-standard_frame).abs().max())
    if max(frame_parity.values())>1e-5:
        raise ValueError(f"Zero-edit AE frame parity failed: {frame_parity}")
    inter=(z0.detach()-partner_z);inter=inter/inter.norm()
    inter_gradient=torch.autograd.grad(z0.dot(inter),delta,retain_graph=True)[0].detach()
    intra=[];tangents={}
    for frame in FRAMES:
        z=latent_for_delta(bundle,sim,atoms,delta,frame)
        prev=latent_for_delta(bundle,sim,atoms,delta,frame-1)
        tangent=(z.detach()-prev.detach());tangent=tangent/tangent.norm()
        tangents[frame]=tangent
        projected=(z-z0).dot(tangent)
        intra.append(torch.autograd.grad(projected,delta,retain_graph=True)[0].detach())
    intra=torch.stack(intra)
    scores={"intra":intra.norm(dim=2).mean(0),"inter":inter_gradient.norm(dim=1)}
    signed={"intra":intra.mean(0),"inter":inter_gradient}
    rows=[];selection={}
    for objective in ("intra","inter"):
        rank=sorted((i for i in range(nodes) if not fixed[i]),
                    key=lambda i:(-float(scores[objective][i]),i))
        selected=rank[:top_count]
        items=[]
        for node in selected:
            gradient=signed[objective][node]
            if gradient.norm()<1e-12:
                raise ValueError("Selected node has zero signed direction")
            direction=(gradient/gradient.norm()).tolist()
            items.append({"node_id":node,"score":float(scores[objective][node]),
                          "signed_gradient_xy":gradient.tolist(),"direction_xy":direction})
        selection[objective]={"top_nodes":items}
        for node in range(nodes):
            rows.append({"objective":objective,"node_id":node,"fixed":bool(fixed[node]),
                         "score":float(scores[objective][node]),
                         "signed_gradient_x":float(signed[objective][node,0]),
                         "signed_gradient_y":float(signed[objective][node,1]),
                         "selected":node in selected,
                         **{f"frame{frame}_gradient_norm":float(intra[j,node].norm()) for j,frame in enumerate(FRAMES)}})
    # A directional finite difference checks the entire geometry/K route.
    node=selection["intra"]["top_nodes"][0]["node_id"]
    direction=torch.tensor(selection["intra"]["top_nodes"][0]["direction_xy"],dtype=delta.dtype)
    def scalar(offset):
        trial=torch.zeros_like(delta)
        trial[node]=offset*direction
        z=latent_for_delta(bundle,sim,atoms,trial,10)
        zref=latent_for_delta(bundle,sim,atoms,trial,0)
        return float((z-zref).dot(tangents[10]))
    analytic=float(intra[FRAMES.index(10),node].dot(direction))
    finite_differences=[]
    for fraction in (.001,.002,.005):
        epsilon=fraction*float(rest.mean())
        finite=(scalar(epsilon)-scalar(-epsilon))/(2*epsilon)
        error=abs(finite-analytic)
        finite_differences.append({"epsilon_fraction_mean_rest":fraction,"epsilon_physical":epsilon,
                                   "numeric":finite,"analytic":analytic,"abs_error":error,
                                   "within_tolerance":error<=max(1e-4,.05*abs(analytic))})
    if sum(row["within_tolerance"] for row in finite_differences)<2:
        raise ValueError(f"Geometry finite-difference ladder insufficient: {finite_differences}")
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT/"node_gradients.csv",index=False)
    dump(OUT/"selection_stage1.json",{"source":"node_low","trajectory_id":index,"partner_id":partner_id,
         "nodes_total":nodes,"fixed_boundary_nodes":int(fixed.sum()),"movable_nodes":int((~fixed).sum()),
         "top_count":top_count,"original_mean_rest_length":float(rest.mean()),"candidate_radius":radius,
         "zero_edit_standard_parity_max_abs":parity,"zero_edit_saved_parity_max_abs":saved_parity,
         "zero_edit_frame_parity_max_abs":{str(k):v for k,v in frame_parity.items()},
         "finite_diff_node":node,"finite_diff_ladder":finite_differences,
         "max_model_vs_physical_original_k_abs":expected_k,
         "original_initial_vs_postequil_frame0_max_abs":float(np.abs(atoms-raw.x[:,:2].numpy()).max()),
         "fixed_node_ids":torch.where(fixed)[0].tolist(),
         "original_network_sha256":sha(original),
         "ae_sha256":sha(MODEL/"ae.pt"),"script_sha256":sha(Path(__file__)),
         "objectives":selection})
    print(json.dumps({"parity":parity,"saved_parity":saved_parity,"frame_parity":frame_parity,"finite_differences":finite_differences,
                      "radius":radius,"selection":selection},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--index",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    main(args.index,args.out)
