"""Freeze the exact 200-MD low-T LAMMPS intervention inputs before simulation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
META = ROOT.parent / "MetaForge"
BASE = ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity"
OUT = BASE / "physical_v2"
ORIGINALS = {
    "stiffness_low": (119, "mini_stiff_optimized_200_1500"),
    "node_low": (93, "mini_node_optimized_200_500"),
}
SECTION = re.compile(r"^[A-Za-z][A-Za-z ]+\s*(?:#.*)?$")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def parse_lammps_data(lines: list[str]):
    sections: dict[str, list[tuple[int, list[str]]]] = {}
    current = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("Bond Coeffs"):
            current = "coeff"
        elif stripped.startswith("Bonds #"):
            current = "bonds"
        elif current and SECTION.fullmatch(stripped):
            current = None
        elif current and stripped and not stripped.startswith("#"):
            sections.setdefault(current, []).append((i, stripped.split()))
    coeff = {int(parts[0]): (line_idx, float(parts[1]), float(parts[2]))
             for line_idx, parts in sections["coeff"]}
    bonds = {tuple(sorted((int(parts[2])-1, int(parts[3])-1))): int(parts[1])
             for _, parts in sections["bonds"]}
    if len(coeff) != len(sections["coeff"]) or len(bonds) != len(sections["bonds"]):
        raise ValueError("Duplicate LAMMPS bond type or pair")
    if len(coeff) != len(bonds) or set(coeff) != set(bonds.values()):
        raise ValueError("Expected exactly one coefficient type per physical bond")
    return coeff, bonds


def graph_k_by_pair(graph):
    result = {}
    for (a, b), k in zip(graph.edge_index.T.tolist(), graph.edge_attr[:, 3].tolist()):
        pair = tuple(sorted((int(a), int(b))))
        if pair in result and abs(result[pair]-float(k)) > 1e-6:
            raise ValueError(f"Directed stiffness mismatch at {pair}")
        result[pair] = float(k)
    return result


def modified_data(lines, coeff, bonds, raw_k, edits):
    result = list(lines)
    change_rows = []
    for pair, theta in edits:
        if pair not in bonds or pair not in raw_k:
            raise ValueError(f"Selected spring absent from source graph: {pair}")
        old = raw_k[pair]
        if old <= 0 or not math.isfinite(old):
            raise ValueError(f"Selected spring is not positive: {pair}={old}")
        bond_type = bonds[pair]
        line_idx, rounded_old, rest = coeff[bond_type]
        # The original writer rounded the baseline K to six decimals.  Edit
        # that actual physical coefficient at higher precision so the saved
        # log change is preserved even for very soft springs.
        new = round(rounded_old*math.exp(theta), 10)
        if new <= 0 or new == rounded_old:
            raise ValueError(f"Edit vanished at physical coefficient precision: {pair}")
        result[line_idx] = f"{bond_type:7d}{new:14.10f}{rest:11.6f}\n"
        change_rows.append({"node_i":pair[0],"node_j":pair[1],"bond_type":bond_type,
                            "source_k":old,"original_lammps_k":rounded_old,
                            "signed_logk":theta,"edited_lammps_k":new,
                            "effective_logk":math.log(new/rounded_old)})
    if len({row["bond_type"] for row in change_rows}) != len(edits):
        raise ValueError("Repeated selected spring")
    return result, change_rows


def main():
    if OUT.exists():
        raise FileExistsError(f"Freeze output already exists: {OUT}")
    interventions_path = BASE / "interventions.json"
    interventions = json.loads(interventions_path.read_text())
    if len(interventions) != 92:
        raise ValueError(f"Expected 92 mapped conditions before baseline dedup, got {len(interventions)}")
    manifest = json.loads((ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())
    source_info = {}
    for source, (index, stem) in ORIGINALS.items():
        prefix = META / "results/mini_temperature_200_1500frames/low" / stem
        original_run = prefix / "runs" / f"network_{index:05d}"
        recipe = json.loads((prefix / "recipe.json").read_text())
        record = json.loads((prefix / "manifest.json").read_text())["records"][index]
        generated = manifest["datasets"][source]["records"][index]
        if int(record["source_index"]) != index or record["source_chunk"] != generated["source_chunk"]:
            raise ValueError("Source identity mismatch between original and model datasets")
        if record["temperature_K"] != 1e-7 or int(record["thermal_seed"]) != 904298+index:
            raise ValueError("Original thermal seed or temperature changed")
        cfg = recipe["config"]
        if (cfg["trajectory_frames"],cfg["sample_every"],cfg["equilibration_steps"],cfg["strain_rate"],
            cfg["lj_active"],cfg["mass"]) != (1500,200,20000,1e-5,False,1e6):
            raise ValueError("Original physical protocol changed")
        trajectory = torch.load(generated["trajectory_path"], weights_only=False, map_location="cpu")
        graph = trajectory[0]
        raw_k = graph_k_by_pair(graph)
        data_file = original_run / "network.lmp"
        script_file = original_run / "in.compression"
        lines = data_file.read_text().splitlines(keepends=True)
        coeff, bonds = parse_lammps_data(lines)
        if set(raw_k) != set(bonds):
            raise ValueError(f"Model/original topology mismatch: {source}")
        mismatch = max(abs(raw_k[p]-coeff[bonds[p]][1]) for p in raw_k)
        if mismatch > 5.1e-7:
            raise ValueError(f"Original LAMMPS coefficient differs from graph stiffness: {mismatch}")
        expected_script = (f"velocity all create 1e-07 {record['thermal_seed']} mom yes rot yes dist gaussian")
        if expected_script not in script_file.read_text() or "run 299800" not in script_file.read_text():
            raise ValueError("Original LAMMPS input disagrees with recipe")
        source_info[source] = dict(index=index, stem=stem, original_run=original_run,
                                   data_file=data_file, script_file=script_file, lines=lines,
                                   coeff=coeff,bonds=bonds,raw_k=raw_k,record=record,
                                   max_coefficient_rounding_error=mismatch)
    OUT.mkdir(parents=True)
    inputs = OUT / "frozen_inputs"
    inputs.mkdir()
    by_signature = {}
    condition_rows = []
    design_rows = []
    for condition in interventions:
        source = condition["source"]
        info = source_info[source]
        if condition["trajectory_id"] != info["index"]:
            raise ValueError("Intervention target mismatch")
        pairs = [tuple(map(int,p)) for p in condition["pairs"]]
        theta = [float(x) for x in condition["signed_logk"]]
        if len(pairs) != len(theta):
            raise ValueError("Edit/value count mismatch")
        if condition["kind"] == "baseline":
            if pairs or theta or condition["polarity"] != 0:
                raise ValueError("Invalid baseline")
        elif len(pairs)!=4 or any(abs(abs(x)-0.05)>2e-8 for x in theta):
            raise ValueError("Unexpected frozen top-1% intervention size or magnitude")
        edited, changes = modified_data(info["lines"],info["coeff"],info["bonds"],info["raw_k"],list(zip(pairs,theta)))
        signature = (source, tuple(sorted((pair, value) for pair,value in zip(pairs,theta))))
        if signature not in by_signature:
            design_id = f"{source}_{len([r for r in design_rows if r['source']==source]):03d}"
            design_dir = inputs / design_id
            design_dir.mkdir()
            network = design_dir / "network.lmp"
            script = design_dir / "in.compression"
            network.write_text("".join(edited))
            script.write_bytes(info["script_file"].read_bytes())
            row = {"design_id":design_id,"source":source,"trajectory_id":info["index"],
                   "source_chunk":info["record"]["source_chunk"],
                   "thermal_seed":info["record"]["thermal_seed"],
                   "temperature_K":info["record"]["temperature_K"],
                   "network_path":str(network.relative_to(OUT)),"network_sha256":sha(network),
                   "script_path":str(script.relative_to(OUT)),"script_sha256":sha(script),
                   "original_network_sha256":sha(info["data_file"]),
                   "original_script_sha256":sha(info["script_file"]),
                   "changes":changes,"edit_count":len(changes)}
            design_rows.append(row)
            by_signature[signature] = design_id
        condition_rows.append({**condition,"design_id":by_signature[signature]})
    if len(condition_rows)!=92 or len(design_rows)!=90:
        raise ValueError(f"Expected 92 conditions and 90 unique physical designs, got {len(condition_rows)}, {len(design_rows)}")
    binary = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"
    wrapper = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
    protocol = {
        "status":"frozen_before_lammps",
        "physical_source":"Original MetaForge low-T 200-MD compression scripts and network data files",
        "full_frames":1500,"primary_frames":[0,199],"primary_fit_frames":[30,199],
        "primary_metric":"p=-OLS_slope(epsilon_y vs frame)/OLS_slope(epsilon_x vs frame); both fits with intercept",
        "primary_response":"physical box epsilon_y versus physical box epsilon_x across frames0–199",
        "secondary_metrics":["frame199 endpoint p", "fixed baseline side-node position-strain fitted p", "full500-frame descriptive curves"],
        "side_indices":"directional_side_indices_from_box on each ORIGINAL stored frame0, quantile0.10, fixed across edits",
        "shape_residual":"r(t)=epsilon_y(t)+p_fit*epsilon_x(t)-r(0); compare edit-minus-baseline RMS over frames0–199",
        "curve_effects":"for each saved ± pair, odd=(plus−minus)/2 and even=(plus+minus)/2−baseline; compare top to all ten fixed random groups",
        "physical_edit_rule":"For saved zero-index physical pair, replace its unique LAMMPS Bond Coeffs K with round(original_lammps_k*exp(saved_signed_logk),10); baseline retains original six-decimal data file; all atoms, boxes, rest lengths, script, mass and seed unchanged",
        "original_script_and_runtime":"Original full299800-step compression, original input and per-network thermal seed; pinned original project LAMMPS wrapper",
        "baseline_validation":"Replay each source's unedited original network/script and compare 0–199 box strains and node positions against stored source trajectory; report quantitative mismatches, never screen edits",
        "model_comparison":"Compare saved model odd fitted-p effect to fixed-side physical odd fitted-p effect; box-fit is primary physical response",
        "lammps_wrapper_sha256":sha(wrapper),"lammps_binary_sha256":sha(binary),
        "interventions_sha256":sha(interventions_path),
        "prepare_script_sha256":sha(Path(__file__)),
        "sources":{s:{"index":v["index"],"source_chunk":v["record"]["source_chunk"],
                      "thermal_seed":v["record"]["thermal_seed"],
                      "original_network_sha256":sha(v["data_file"]),
                      "original_script_sha256":sha(v["script_file"]),
                      "original_trajectory_sha256":v["record"]["sha256"],
                      "max_graph_to_lammps_k_rounding_abs":v["max_coefficient_rounding_error"]}
                   for s,v in source_info.items()},
    }
    dump(OUT/"physical_protocol.json",protocol)
    dump(OUT/"frozen_designs.json",{"protocol_sha256":sha(OUT/"physical_protocol.json"),
                                     "designs":design_rows,"conditions":condition_rows})
    print(json.dumps({"designs":len(design_rows),"conditions":len(condition_rows),
                      "max_rounding_error":{s:v["max_coefficient_rounding_error"] for s,v in source_info.items()}},indent=2))


if __name__=="__main__":
    main()
