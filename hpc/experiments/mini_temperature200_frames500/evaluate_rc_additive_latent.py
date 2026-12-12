"""Check finite edited-reference AE latent projections for the frozen additive batch.

This is conditional encoding of original positions, not a physical trajectory or
an autonomous position forecast. It does not influence the frozen designs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prepare_rc_physical import parse_lammps_data, sha

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"notebooks/results/mini_temperature200_rc_edge_sensitivity"
OUT=BASE/"additive_mean05"


def main():
    import sys
    sys.path[:0]=[str(ROOT/"tools/analysis"),str(ROOT/"src"),str(ROOT.parent/"MetaForge/src")]
    from run_200md_rc_edge_sensitivity import load_one,grouped_springs,latent_at
    from lss.dynamics.capacity import load_experiment_bundle
    model=ROOT/"notebooks/results/mini_temperature200_frames500/joint_low"
    torch.set_num_threads(4)
    recipe=json.loads((model/"propagator_recipe.json").read_text())
    bundle=load_experiment_bundle(model/"propagator.pt",cfg=recipe["config"],device="cpu")
    bundle["ae"].eval()
    manifest=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    sim=load_one(bundle,manifest,"stiffness_low",119)
    pairs,group_index,graph_k=grouped_springs(sim)
    pair_index={pair:i for i,pair in enumerate(pairs)}
    frozen=json.loads((OUT/"frozen_designs.json").read_text())
    selection=json.loads((OUT/"frozen_selection.json").read_text())
    baseline=next(row for row in frozen["designs"] if row["edit_count"]==0)
    lines=(OUT/baseline["network_path"]).read_text().splitlines(keepends=True)
    coeff,bonds=parse_lammps_data(lines)
    baseline_k={pair:coeff[bonds[pair]][1] for pair in pairs}
    with torch.no_grad():
        theta_raw=torch.zeros(len(pairs))
        z0_raw=latent_at(bundle,sim,0,theta_raw,group_index,graph_k)
        table=pd.read_csv(model/"test/low_temperature_latents.csv")
        partner=table.loc[(table.source=="stiffness_low")&(table.trajectory_id==72)&(table.frame==0)]
        if len(partner)!=1:
            raise ValueError("Frozen partner-72 latent absent")
        partner_z=torch.tensor(partner[["z0","z1"]].iloc[0].to_numpy(float),dtype=z0_raw.dtype)
        inter_vec=z0_raw-partner_z
        inter_vec/=torch.linalg.vector_norm(inter_vec)
        tangents={}
        for frame in (1,5,10,20):
            z=latent_at(bundle,sim,frame,theta_raw,group_index,graph_k)
            zprev=latent_at(bundle,sim,frame-1,theta_raw,group_index,graph_k)
            tangents[frame]=(z-zprev)/torch.linalg.vector_norm(z-zprev)
        rows=[]
        for design in frozen["designs"]:
            kmap=baseline_k.copy()
            for change in design["changes"]:
                kmap[(change["node_i"],change["node_j"])]=change["edited_k"]
            theta=torch.zeros(len(pairs))
            for pair,i in pair_index.items():
                original=float(graph_k[i]);physical=kmap[pair]
                if original>0:
                    theta[i]=math.log(physical/original) if physical>0 else -math.inf
                elif physical!=0:
                    raise ValueError("Edited originally-zero spring")
            z0=latent_at(bundle,sim,0,theta,group_index,graph_k)
            intra=[]
            for frame in (1,5,10,20):
                z=latent_at(bundle,sim,frame,theta,group_index,graph_k)
                intra.append(float((z-z0).dot(tangents[frame])))
            rows.append({"design_id":design["design_id"],"inter_initial_projection":float(z0.dot(inter_vec)),
                         "intra_mean_movement_projection":float(np.mean(intra)),
                         "intra_frame1":intra[0],"intra_frame5":intra[1],
                         "intra_frame10":intra[2],"intra_frame20":intra[3],
                         "z0":float(z0[0]),"z1":float(z0[1])})
    designs=pd.DataFrame(rows)
    mapped=pd.DataFrame(frozen["conditions"])[["design_id","objective","kind","trial","polarity"]]
    result=mapped.merge(designs,on="design_id",validate="many_to_one")
    base=result.loc[result.kind=="baseline"].iloc[0]
    for field in ("inter_initial_projection","intra_mean_movement_projection"):
        result["delta_"+field]=result[field]-float(base[field])
    result.to_csv(OUT/"conditional_ae_latent_effects.csv",index=False)
    provenance={"status":"post-freeze descriptive model check, excluded from selection and physical simulation",
                "model":"joint_low seed123 conditional AE", "source":"stiffness_low", "trajectory_id":119,
                "partner_id":72,"positions":"original unedited frames; only reference physical K changed",
                "frozen_designs_sha256":sha(OUT/"frozen_designs.json"),
                "script_sha256":sha(Path(__file__)),"ae_checkpoint_sha256":sha(model/"ae.pt"),
                "conditional_ae_latent_effects_sha256":sha(OUT/"conditional_ae_latent_effects.csv")}
    (OUT/"conditional_ae_latent_provenance.json").write_text(json.dumps(provenance,indent=2,sort_keys=True)+"\n")
    print(result.loc[result.kind=="top",["objective","polarity","delta_inter_initial_projection",
                                      "delta_intra_mean_movement_projection"]].to_string(index=False))


if __name__=="__main__":
    main()
