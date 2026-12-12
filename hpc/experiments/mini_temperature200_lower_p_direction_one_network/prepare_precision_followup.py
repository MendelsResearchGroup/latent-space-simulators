#!/usr/bin/env python3
"""Freeze output-precision scripts and one separately declared larger K edit."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
STUDY=ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network"
PHYSICAL=STUDY/"physical_v1"
PREC=PHYSICAL/"precision_replay"
STRONG=PHYSICAL/"stronger_step_v1"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def dump(path,x):
    Path(path).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")


def precision_script(path):
    original=Path(path).read_text()
    anchor="dump_modify trajectory first yes\n"
    addition="dump_modify trajectory format float %.17g\n"
    if original.count(anchor)!=1 or addition in original:
        raise ValueError("Cannot make declared output-only precision amendment")
    revised=original.replace(anchor,anchor+addition)
    if revised.replace(addition,"")!=original:
        raise ValueError("Precision amendment changed other script text")
    return revised


def physical_pairs(lines):
    at=next(i for i,line in enumerate(lines) if line.strip().startswith("Bond Coeffs"))
    coeff={}
    for i in range(at+1,len(lines)):
        tokens=lines[i].split("#")[0].split()
        if not tokens:
            if coeff:break
            continue
        coeff[int(tokens[0])]=(i,float(tokens[1]),float(tokens[2]))
    at=next(i for i,line in enumerate(lines) if line.strip().startswith("Bonds #"))
    bonds={}
    for line in lines[at+1:]:
        tokens=line.split("#")[0].split()
        if not tokens:
            if bonds:break
            continue
        bonds[tuple(sorted((int(tokens[2])-1,int(tokens[3])-1)))]=int(tokens[1])
    if len(coeff)!=517 or len(bonds)!=517:
        raise ValueError("Unexpected original physical bond mapping")
    return coeff,bonds


def main():
    precision=json.loads((PREC/"protocol.json").read_text())
    strong=json.loads((STRONG/"protocol.json").read_text())
    frozen=json.loads((PHYSICAL/"frozen_designs.json").read_text())
    if sha(PHYSICAL/"protocol.json")!=precision["prior_physical_protocol_sha256"] or sha(PHYSICAL/"frozen_designs.json")!=precision["frozen_design_manifest_sha256"]:
        raise ValueError("Prior physical freeze changed")
    if precision["designs"]!=["original","top4_delta_w_001"]:
        raise ValueError("Precision pair changed")
    if sha(PREC/"protocol.json")!=strong["precision_protocol_sha256"] or sha(PHYSICAL/"protocol.json")!=strong["parent_physical_protocol_sha256"]:
        raise ValueError("Stronger-step parent protocols changed")
    if (PREC/"inputs").exists() or (STRONG/"inputs").exists():
        raise FileExistsError("Follow-up physical inputs already frozen")
    precise_designs=[]
    for design in frozen["designs"]:
        name=design["design_id"]
        network=PHYSICAL/design["network_path"]
        script=PHYSICAL/design["script_path"]
        if sha(network)!=design["network_sha256"] or sha(script)!=design["script_sha256"]:
            raise ValueError("Prior physical design changed")
        folder=PREC/"inputs"/name
        folder.mkdir(parents=True)
        shutil.copyfile(network,folder/"network.lmp")
        (folder/"in.compression").write_text(precision_script(script))
        if sha(folder/"network.lmp")!=sha(network):
            raise ValueError("Precision replay network changed")
        precise_designs.append({"design_id":name,"network_path":str((folder/"network.lmp").relative_to(PREC)),
            "script_path":str((folder/"in.compression").relative_to(PREC)),
            "network_sha256":sha(folder/"network.lmp"),"script_sha256":sha(folder/"in.compression")})
    dump(PREC/"frozen_inputs.json",{"status":"frozen_before_lammps","protocol_sha256":sha(PREC/"protocol.json"),
        "prior_frozen_designs_sha256":sha(PHYSICAL/"frozen_designs.json"),"designs":precise_designs})
    prior_designs=STUDY/"designs.csv"
    if sha(prior_designs)!=strong["prior_designs_csv_sha256"]:
        raise ValueError("Prior model-only design table changed")
    if sha(STUDY/"edited_latents.csv")!=strong["prior_model_results_sha256"]:
        raise ValueError("Prior model-only edit results changed")
    selected=pd.read_csv(prior_designs).query("budget==0.05 and design_id=='top4_collective'")
    prior={(int(row.node_i),int(row.node_j)):row for row in selected.itertuples()}
    pair_order=[tuple(p) for p in strong["pairs_zero_based"]]
    if len(prior)!=4 or set(prior)!=set(pair_order):
        raise ValueError("Stronger-step pair selection changed")
    original_net=PHYSICAL/frozen["designs"][0]["network_path"]
    original_script=PHYSICAL/frozen["designs"][0]["script_path"]
    lines=original_net.read_text().splitlines(keepends=True)
    coeff,bonds=physical_pairs(lines)
    edited=lines.copy();changes=[]
    for pair,new_k in zip(pair_order,strong["new_physical_K"]):
        row=prior[pair]
        if abs(float(row.new_K)-float(new_k))>1e-14 or abs(float(row.delta_w)-.05)>1e-12:
            raise ValueError("Stronger-step K is not exact prior design")
        line_i,old_k,l0=coeff[bonds[pair]]
        match=re.fullmatch(r"(\s*\d+\s+)(\S+)(.*\n)",lines[line_i])
        if match is None:raise ValueError("Cannot replace physical K token")
        edited[line_i]=match.group(1)+format(float(row.new_K),".17g")+match.group(3)
        changes.append({"pair":pair,"old_K_lammps":old_k,"L0_lammps":l0,
                        "new_K_prior":float(row.new_K),"effective_delta_w_vs_lammps":(float(row.new_K)-old_k)*l0})
    changed=[i for i,(old,new) in enumerate(zip(lines,edited)) if old!=new]
    if len(changed)!=4:
        raise ValueError("Stronger network did not change exactly four K lines")
    folder=STRONG/"inputs/top4_delta_w_005"
    folder.mkdir(parents=True)
    (folder/"network.lmp").write_text("".join(edited))
    (folder/"in.compression").write_text(precision_script(original_script))
    design={"design_id":"top4_delta_w_005","network_path":str((folder/"network.lmp").relative_to(STRONG)),
      "script_path":str((folder/"in.compression").relative_to(STRONG)),
      "network_sha256":sha(folder/"network.lmp"),"script_sha256":sha(folder/"in.compression")}
    dump(STRONG/"frozen_inputs.json",{"status":"frozen_before_lammps","protocol_sha256":sha(STRONG/"protocol.json"),
        "prior_designs_sha256":sha(prior_designs),"designs":[design],"changes":changes,"changed_line_indices":changed})
    snapshot=PREC/"code_snapshot"
    snapshot.mkdir()
    for name in ("run_precision_followup.py","recover_physical_evaluation.py","collect_stronger.py"):
        shutil.copy2(CODE/name,snapshot/name)
    dump(PREC/"code_manifest.json",{"files":{p.name:sha(p) for p in snapshot.glob("*.py")},
        "base_source_manifest_sha256":sha(PHYSICAL/"source_manifest.json"),
        "base_frozen_evaluator_sha256":sha(PHYSICAL/"code_snapshot/run_physical.py"),
        "pbs_sha256":sha(CODE/"precision_followup.pbs")})
    print(json.dumps({"precision_designs":precise_designs,"strong_design":design,"changed_strong_lines":changed},indent=2))


if __name__=="__main__":main()
