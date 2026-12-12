"""Freeze stiffness-119 absolute-K ranking and faithful additive LAMMPS inputs."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pandas as pd

from prepare_rc_physical import parse_lammps_data, sha, dump

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity"
OLD = BASE / "physical_v2"
OUT = BASE / "additive_mean05"
ORIGINAL = ROOT.parent / "MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs/network_00119"
PAIRS = 4
RANDOM_TRIALS = 10
SEED = 123


def pair(row):
    return (int(row.node_i), int(row.node_j))


def edit(lines, coeff, bonds, values):
    edited = list(lines)
    changes = []
    for spring, signed_delta in values:
        bond_type = bonds[spring]
        line, baseline_k, rest = coeff[bond_type]
        new_k = round(baseline_k + signed_delta, 10)
        if new_k < 0 or not math.isfinite(new_k):
            raise ValueError(f"Nonphysical additive spring {spring}: {new_k}")
        edited[line] = f"{bond_type:7d}{new_k:14.10f}{rest:11.6f}\n"
        changes.append({"node_i":spring[0], "node_j":spring[1],
                        "bond_type":bond_type, "baseline_k":baseline_k,
                        "requested_delta_k":signed_delta, "actual_delta_k":new_k-baseline_k,
                        "edited_k":new_k})
    if len(set(v["bond_type"] for v in changes)) != len(values):
        raise ValueError("Duplicate spring in additive edit")
    return edited, changes


def main():
    if OUT.exists():
        raise FileExistsError(f"Frozen study exists: {OUT}")
    prior = json.loads((OLD / "physical_protocol.json").read_text())
    source_prior = prior["sources"]["stiffness_low"]
    network = ORIGINAL / "network.lmp"
    script = ORIGINAL / "in.compression"
    if sha(network) != source_prior["original_network_sha256"] or sha(script) != source_prior["original_script_sha256"]:
        raise ValueError("Original stiffness-119 LAMMPS inputs changed")
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_lammps_data(lines)
    physical_k = {spring:coeff[bond_type][1] for spring,bond_type in bonds.items()}
    positive = {spring:k for spring,k in physical_k.items() if k>0}
    if len(positive) != 342:
        raise ValueError(f"Expected 342 positive springs, found {len(positive)}")
    mean_k = sum(positive.values())/len(positive)
    delta = .05*mean_k
    gradients_path = BASE / "edge_gradients.csv"
    raw = pd.read_csv(gradients_path)
    raw = raw.loc[(raw.source=="stiffness_low") & (raw.trajectory_id==119) & raw.editable].copy()
    if len(raw) != 2*len(positive) or set(raw.objective)!={"intra","inter"}:
        raise ValueError("Saved gradient table does not match 342 positive physical springs x two objectives")
    if any(abs(float(row.physical_k)-physical_k[pair(row)])>5.1e-7 for row in raw.itertuples()):
        raise ValueError("Saved graph K and original LAMMPS K disagree")
    selection = {}
    all_top = set()
    for objective, frame in raw.groupby("objective"):
        frame = frame.copy()
        frame["absolute_k_score"] = frame.score / frame.physical_k
        ranked = sorted(frame.itertuples(), key=lambda r:(-r.absolute_k_score,pair(r)))
        chosen = ranked[:PAIRS]
        all_top.update(pair(row) for row in chosen)
        selection[objective] = {"top":[{"pair":list(pair(row)),"raw_graph_k":float(row.physical_k),
                                 "baseline_physical_k":physical_k[pair(row)],
                                 "logk_score":float(row.score),
                                 "absolute_k_score":float(row.absolute_k_score),
                                 "absolute_k_signed_gradient":float(row.signed_gradient/row.physical_k),
                                 "gradient_sign":1 if row.signed_gradient>=0 else -1}
                                for row in chosen]}
    randomizer = random.Random(SEED)
    for objective in ("intra","inter"):
        top = selection[objective]["top"]
        pools = []
        for slot,target in enumerate(top):
            base_k = target["baseline_physical_k"]
            actual = {pol: max(0.,base_k+pol*delta*target["gradient_sign"])-base_k for pol in (-1,1)}
            target["actual_delta_k"] = {str(pol):actual[pol] for pol in (-1,1)}
            required_negative = max(-v for v in actual.values())
            candidates = sorted(((abs(math.log(k/base_k)),p,k) for p,k in positive.items()
                                 if p not in all_top and k+min(actual.values())>=-1e-12),
                                key=lambda item:(item[0],item[1]))
            if len(candidates)<RANDOM_TRIALS:
                raise ValueError(f"Fewer than ten feasible stiffness matches for {objective} slot {slot}")
            pool = candidates[:RANDOM_TRIALS]
            pools.append([p for _,p,_ in pool])
            target["control_pool"] = [{"pair":list(p),"baseline_physical_k":k,
                                       "absolute_log_k_distance":distance} for distance,p,k in pool]
            target["negative_delta_magnitude"] = required_negative
        draws = []
        seen = set()
        for trial in range(RANDOM_TRIALS):
            for attempt in range(10000):
                selected = [randomizer.choice(pool) for pool in pools]
                signature = tuple(selected)
                if len(set(selected))==PAIRS and signature not in seen:
                    break
            else:
                raise ValueError(f"Cannot sample ten unique matched controls for {objective}")
            seen.add(signature)
            draws.append([{"slot":slot,"pair":list(spring),"baseline_physical_k":positive[spring],
                           "target_baseline_physical_k":top[slot]["baseline_physical_k"],
                           "absolute_log_k_distance":abs(math.log(positive[spring]/top[slot]["baseline_physical_k"]))}
                          for slot,spring in enumerate(selected)])
        selection[objective]["random_trials"] = draws
    inputs = OUT / "frozen_inputs"
    inputs.mkdir(parents=True)
    designs = []
    conditions = []
    signatures = {}
    for objective in ("intra","inter"):
        for kind,trial,slot_rows in [("baseline",-1,[]),("top",-1,selection[objective]["top"])]+[("random",i,rows) for i,rows in enumerate(selection[objective]["random_trials"])]:
            for polarity in ((0,) if kind=="baseline" else (-1,1)):
                values = []
                for slot,row in enumerate(slot_rows):
                    spring = tuple(row["pair"])
                    signed_delta = selection[objective]["top"][slot]["actual_delta_k"][str(polarity)]
                    values.append((spring,signed_delta))
                signature = tuple(sorted(values))
                if signature not in signatures:
                    design_id = f"stiffness_low_{len(designs):03d}"
                    directory = inputs / design_id
                    directory.mkdir()
                    edited, changes = edit(lines,coeff,bonds,values)
                    data_path=directory/"network.lmp"; script_path=directory/"in.compression"
                    data_path.write_text("".join(edited))
                    script_path.write_bytes(script.read_bytes())
                    designs.append({"design_id":design_id,"source":"stiffness_low","trajectory_id":119,
                                    "network_path":str(data_path.relative_to(OUT)),"network_sha256":sha(data_path),
                                    "script_path":str(script_path.relative_to(OUT)),"script_sha256":sha(script_path),
                                    "changes":changes,"edit_count":len(changes)})
                    signatures[signature]=design_id
                conditions.append({"source":"stiffness_low","trajectory_id":119,"objective":objective,
                                   "kind":kind,"trial":trial,"polarity":polarity,
                                   "pairs":[list(spring) for spring,_ in values],
                                   "signed_delta_k":[value for _,value in values],
                                   "design_id":signatures[signature]})
    if len(designs)!=45 or len(conditions)!=46:
        raise ValueError(f"Unexpected additive batch size: {len(designs)} designs, {len(conditions)} mappings")
    for objective in ("intra","inter"):
        for trial in range(-1,RANDOM_TRIALS):
            group=[c for c in conditions if c["objective"]==objective and c["trial"]==trial and c["kind"]!="baseline"]
            if len(group)!=2 or {c["polarity"] for c in group}!={-1,1}:
                raise ValueError("Missing paired condition")
            for c in group:
                target=selection[objective]["top"]
                expected=[v["actual_delta_k"][str(c["polarity"])] for v in target]
                if max(abs(a-b) for a,b in zip(c["signed_delta_k"],expected))>1e-12:
                    raise ValueError("Random additive edit does not copy the target edit vector")
    dump(OUT/"frozen_selection.json",{"source":"stiffness_low","trajectory_id":119,"partner_id":72,
         "ranking":"saved per-edge d/dlogK divided by original graph K; intra mean absolute frames1,5,10,20; inter absolute initial directional derivative",
         "mean_positive_original_physical_k":mean_k,"delta_k":delta,"positive_springs":len(positive),
         "top_count":PAIRS,"random_seed":SEED,"random_trials":RANDOM_TRIALS,
         "gradient_csv_sha256":sha(gradients_path),"selection":selection})
    wrapper=ROOT.parent/"DL-course-project/.runtime/lammps/bin/lmp"
    binary=ROOT.parent/"DL-course-project/.runtime/lammps-2023/lammps/lmp"
    protocol={"status":"frozen_before_lammps","source":"stiffness_low","trajectory_id":119,
              "original_network_sha256":sha(network),"original_script_sha256":sha(script),
              "original_trajectory_sha256":source_prior["original_trajectory_sha256"],
              "lammps_wrapper_sha256":sha(wrapper),"lammps_binary_sha256":sha(binary),
              "selection_sha256":sha(OUT/"frozen_selection.json"),
              "preparation_script_sha256":sha(Path(__file__)),
              "full_frames":1500,"primary_frames":[0,199],"fit_frames":[30,199],
              "physical_edit":"max(0,K+polarity*delta*sign(signed absolute-K gradient)) for target; random controls copy target actual signed delta-K by slot; save ten-decimal coefficients",
              "effect":"per-polarity p_edit-p_baseline and full-curve edit-minus-baseline; ± half contrast is descriptive only, not a symmetric derivative",
              "thermal_protocol":"exact original stiffness-119 network/script/seed and full 1500-frame MetaForge low-T compression"}
    dump(OUT/"physical_protocol.json",protocol)
    dump(OUT/"frozen_designs.json",{"protocol_sha256":sha(OUT/"physical_protocol.json"),
         "designs":designs,"conditions":conditions})
    print(json.dumps({"designs":len(designs),"conditions":len(conditions),
                      "mean_k":mean_k,"delta_k":delta,
                      "top":{key:val["top"] for key,val in selection.items()}},indent=2))


if __name__=="__main__":
    main()
