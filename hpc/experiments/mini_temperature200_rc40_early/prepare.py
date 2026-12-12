"""Freeze AE40 raw-K spring rankings and every stiffness-119 physical input."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500")]

from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.training import encode_frame_latent
from run_200md_rc_edge_sensitivity import grouped_springs, latent_at, load_one
from prepare_rc_physical import dump, parse_lammps_data, sha
from prepare_rc_additive_mean05 import edit

OUT = ROOT / "notebooks/results/mini_temperature200_rc40_early"
MODEL = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
ORIGINAL = ROOT.parent / "MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs/network_00119"
SOURCE, TARGET = "stiffness_low", 119
FRAMES = (1, 5, 10, 20, 50)
CAL = tuple(range(60, 80))
TOP, RANDOM, SEED = 4, 10, 123


def code(bundle, sim, frame):
    return encode_frame_latent(bundle["ae"], sim, frame, pos_dim=2,
                               node_feature_mode=bundle["params"]["node_feature_mode"],
                               normalizers=bundle["normalizers"], device="cpu").detach().reshape(-1)


def main():
    if OUT.exists():
        raise FileExistsError(f"Frozen output exists: {OUT}")
    torch.set_num_threads(8)
    recipe = json.loads((MODEL / "recipe.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    bundle = _load_ae_cache(MODEL / "ae.pt", recipe["config"], device="cpu")
    if bundle["params"]["edge_mode"] != "compact_stored":
        raise ValueError("Expected compact_stored reference edges")
    sim = load_one(bundle, manifest, SOURCE, TARGET)
    pairs, group_index, k = grouped_springs(sim)
    editable = [i for i, value in enumerate(k) if value > 0]
    if len(editable) != 342:
        raise ValueError(f"Expected 342 editable physical springs, got {len(editable)}")
    zeros = torch.zeros(len(pairs))
    base0 = code(bundle, sim, 0)
    route0 = latent_at(bundle, sim, 0, zeros, group_index, k).detach()
    parity = float(torch.max(torch.abs(base0-route0)))
    if parity > 1e-5:
        raise ValueError(f"Zero-edit encoder parity {parity}")
    candidates = []
    partner_hashes = {}
    for index in CAL:
        record = manifest["datasets"][SOURCE]["records"][index]
        path = Path(record["trajectory_path"])
        if int(record["source_index"]) != index or sha(path) != record["trajectory_sha256"]:
            raise ValueError(f"Calibration trajectory mismatch {index}")
        partner_hashes[str(index)] = sha(path)
        other = load_one(bundle, manifest, SOURCE, index)
        z = code(bundle, other, 0)
        candidates.append((float(torch.linalg.vector_norm(base0-z)), index, z))
    partner_distance, partner_id, partner_z = min(candidates, key=lambda item: (item[0], item[1]))
    between = (base0-partner_z)/torch.linalg.vector_norm(base0-partner_z)
    tangent = {}
    for frame in FRAMES:
        displacement = code(bundle, sim, frame)-code(bundle, sim, frame-1)
        norm = torch.linalg.vector_norm(displacement)
        if not bool(torch.isfinite(norm)) or norm <= 1e-10:
            raise ValueError(f"Undefined within-path tangent at {frame}")
        tangent[frame] = displacement/norm
    theta = torch.zeros(len(pairs), requires_grad=True)
    z0 = latent_at(bundle, sim, 0, theta, group_index, k)
    inter = torch.autograd.grad(z0.dot(between), theta, retain_graph=True)[0].detach()
    per_frame = []
    for frame in FRAMES:
        z = latent_at(bundle, sim, frame, theta, group_index, k)
        per_frame.append(torch.autograd.grad((z-z0).dot(tangent[frame]), theta, retain_graph=True)[0].detach())
    intra = torch.stack(per_frame)
    scores = {"intra": intra.abs().mean(0)/k, "inter": inter.abs()/k}
    signs = {"intra": intra.mean(0), "inter": inter}
    for objective in scores:
        if not bool(torch.isfinite(scores[objective][editable]).all()):
            raise ValueError(f"Nonfinite {objective} raw-K gradients")
    network = ORIGINAL / "network.lmp"
    script = ORIGINAL / "in.compression"
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_lammps_data(lines)
    physical = {pair: coeff[bond_type][1] for pair, bond_type in bonds.items()}
    if set(pairs) != set(physical) or max(abs(float(k[i])-physical[pair]) for i,pair in enumerate(pairs)) > 5.1e-7:
        raise ValueError("AE graph/original LAMMPS spring mismatch")
    mean_k = sum(physical[pairs[i]] for i in editable)/len(editable)
    delta = .05*mean_k
    ranked = {}
    selected = {}
    for objective in ("intra", "inter"):
        order = sorted(editable, key=lambda i: (-float(scores[objective][i]), pairs[i]))
        ranked[objective] = order
        selected[objective] = []
        for index in order[:TOP]:
            pair = pairs[index]
            sign = 1 if float(signs[objective][index]) >= 0 else -1
            old = physical[pair]
            changes = {str(pol): round(max(0., old+pol*sign*delta),10)-old for pol in (-1,1)}
            selected[objective].append({"pair": list(pair), "baseline_physical_k": old,
                "raw_k_score": float(scores[objective][index]),
                "signed_raw_k_gradient": float(signs[objective][index]/k[index]),
                "sign": sign, "actual_delta_k": changes})
    # One finite difference for each objective, using the same frozen scalar field.
    finite_difference = {}
    for objective in ("intra", "inter"):
        index = ranked[objective][0]
        values = []
        for direction in (-1,1):
            perturb = zeros.clone()
            perturb[index] = direction*.001
            start = latent_at(bundle, sim, 0, perturb, group_index, k)
            scalar = (start.dot(between) if objective == "inter" else
                      (latent_at(bundle, sim, 10, perturb, group_index, k)-start).dot(tangent[10]))
            values.append(float(scalar))
        analytic = float(inter[index] if objective == "inter" else intra[FRAMES.index(10),index])
        numeric = (values[1]-values[0])/.002
        if not math.isfinite(numeric) or abs(numeric-analytic) > max(.002, .1*abs(analytic)):
            raise ValueError(f"{objective} finite difference mismatch: {analytic}, {numeric}")
        finite_difference[objective] = {"pair": list(pairs[index]), "analytic_dlogk": analytic,
                                         "numeric_dlogk": numeric}
    forbidden = {tuple(item["pair"]) for rows in selected.values() for item in rows}
    generator = random.Random(SEED)
    controls = {}
    for objective in ("intra", "inter"):
        pools = []
        for target in selected[objective]:
            old = target["baseline_physical_k"]
            negative = min(target["actual_delta_k"].values())
            candidates = sorted((abs(math.log(value/old)), pair) for pair,value in physical.items()
                                if value > 0 and pair not in forbidden and value+negative >= -1e-12)
            if len(candidates) < RANDOM:
                raise ValueError("Insufficient stiffness-matched controls")
            pools.append([pair for _,pair in candidates[:RANDOM]])
            target["control_pool"] = [{"pair":list(pair), "baseline_physical_k":physical[pair],
                "absolute_log_k_distance":distance} for distance,pair in candidates[:RANDOM]]
        draws, seen = [], set()
        for _ in range(RANDOM):
            for attempt in range(10000):
                group = tuple(generator.choice(pool) for pool in pools)
                if len(set(group)) == TOP and group not in seen:
                    break
            else:
                raise ValueError("Cannot draw unique matched control groups")
            seen.add(group)
            draws.append([list(pair) for pair in group])
        controls[objective] = draws
    original_script = script.read_text()
    if original_script.count("run 299800") != 1 or "run 20000" not in original_script or "velocity all create 1e-07 904417" not in original_script:
        raise ValueError("Unexpected source thermal/compression script")
    short_script = original_script.replace("run 299800", "run 10000")
    OUT.mkdir(parents=True)
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    designs, conditions, signatures = [], [], {}
    for objective in ("intra", "inter"):
        groups = [("baseline",-1,[]),("top",-1,[row["pair"] for row in selected[objective]])]
        groups += [("random",trial,group) for trial,group in enumerate(controls[objective])]
        for kind,trial,group in groups:
            for pol in ((0,) if kind == "baseline" else (-1,1)):
                values = [(tuple(pair),selected[objective][slot]["actual_delta_k"][str(pol)])
                          for slot,pair in enumerate(group)]
                signature = tuple(sorted(values))
                if signature not in signatures:
                    design_id = f"stiffness_low_{len(designs):03d}"
                    directory = inputs / design_id
                    directory.mkdir()
                    edited, changes = edit(lines,coeff,bonds,values)
                    data_path, script_path = directory/"network.lmp", directory/"in.compression"
                    data_path.write_text("".join(edited))
                    script_path.write_text(short_script)
                    designs.append({"design_id":design_id,"source":SOURCE,"trajectory_id":TARGET,
                                    "network_path":str(data_path.relative_to(OUT)),"network_sha256":sha(data_path),
                                    "script_path":str(script_path.relative_to(OUT)),"script_sha256":sha(script_path),
                                    "changes":changes,"edit_count":len(changes)})
                    signatures[signature] = design_id
                conditions.append({"source":SOURCE,"trajectory_id":TARGET,"objective":objective,
                                   "kind":kind,"trial":trial,"polarity":pol,"pairs":[list(p) for p,_ in values],
                                   "signed_delta_k":[float(v) for _,v in values],"design_id":signatures[signature]})
    if len(designs) != 45 or len(conditions) != 46:
        raise ValueError(f"Wrong matrix {len(designs)} designs/{len(conditions)} conditions")
    source_record = manifest["datasets"][SOURCE]["records"][TARGET]
    if sha(Path(source_record["trajectory_path"])) != source_record["trajectory_sha256"]:
        raise ValueError("Original cached trajectory hash mismatch")
    wrapper = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
    binary = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
    dump(OUT/"selection.json", {"model":"count40_seed123 AE", "model_sha256":sha(MODEL/"ae.pt"),
        "job_id":os.environ.get("PBS_JOBID"),
        "recipe_sha256":sha(MODEL/"recipe.json"),"manifest_sha256":sha(MANIFEST),
        "source":SOURCE,"trajectory_id":TARGET,"partner_id":partner_id,"partner_distance":partner_distance,
        "partner_trajectory_sha256":partner_hashes,"calibration_ids":list(CAL),"frames":list(FRAMES),
        "encoder_zero_edit_parity":parity,"finite_difference":finite_difference,
        "mean_positive_physical_k":mean_k,"delta_k":delta,"positive_springs":len(editable),
        "ranking":"absolute d/dlogK divided by original physical K; mean of within frame scores; pair tie break",
        "top_count":TOP,"random_trials":RANDOM,"random_seed":SEED,"top":selected,"controls":controls})
    dump(OUT/"physical_protocol.json", {"status":"frozen_before_lammps",
        "matching_propagator":"pending separate training and pre-physics prediction freeze",
        "source":SOURCE,"trajectory_id":TARGET,"frames":[0,50],"saved_frames":51,"md_cadence":200,
        "fit_frames":[10,50],"endpoints":[5,10,20,30,40,50],
        "physical_metric":"fixed original side p endpoints and OLS frame10-50; box analog; all per-condition raw and edit-minus-baseline DeltaLy frame0-50",
        "original_script_sha256":sha(script),"original_network_sha256":sha(network),
        "original_trajectory_sha256":sha(Path(source_record["trajectory_path"])),
        "lammps_wrapper_sha256":sha(wrapper),"lammps_binary_sha256":sha(binary),
        "selection_sha256":sha(OUT/"selection.json"),"prepare_sha256":sha(Path(__file__)),
        "thermal_protocol":"original stiffness119 equilibration, 904417 velocity/thermostat seeds, dt, compression rate; final compression run shortened from299800 to10000 MD steps",
        "selection_boundary":"AE-only rankings, random draws and every final graph fixed before LAMMPS; physical metrics cannot select or revise designs"})
    dump(OUT/"frozen_designs.json", {"protocol_sha256":sha(OUT/"physical_protocol.json"),
        "designs":designs,"conditions":conditions})
    print(json.dumps({"designs":len(designs),"conditions":len(conditions),
                      "partner_id":partner_id,"finite_difference":finite_difference,
                      "frozen_designs_sha256":sha(OUT/"frozen_designs.json")},indent=2))


if __name__ == "__main__":
    main()
