#!/usr/bin/env python3
"""Freeze the original and declared four-spring physical inputs before LAMMPS."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network"
OUT = STUDY / "physical_v1"
CODE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def parse_bonds(lines):
    def section(name):
        at = next(i for i, line in enumerate(lines) if line.strip().split(" #")[0] == name)
        rows = []
        for i in range(at + 1, len(lines)):
            tokens = lines[i].split("#")[0].split()
            if not tokens:
                if rows:
                    break
                continue
            rows.append((i, tokens))
        return rows
    coeff = {int(row[0]): (i, float(row[1]), float(row[2])) for i, row in section("Bond Coeffs")}
    bonds = {tuple(sorted((int(row[2]) - 1, int(row[3]) - 1))): int(row[1])
             for _, row in section("Bonds")}
    if len(coeff) != 517 or len(bonds) != 517 or len(set(bonds.values())) != 517:
        raise ValueError("Unexpected stiffness81 physical bond count or mapping")
    return coeff, bonds


def main():
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["source"] != "stiffness_low" or protocol["target_id"] != 81:
        raise ValueError("Unexpected physical target")
    for name, expected in protocol["prior_hashes"].items():
        if sha(STUDY / name) != expected:
            raise ValueError(f"Prior frozen artifact changed: {name}")
    checkpoint = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456/ae.pt"
    if sha(checkpoint) != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen AE checkpoint changed")
    original_dir = Path(protocol["original_input_directory"])
    network = original_dir / "network.lmp"
    script = original_dir / "in.compression"
    for name, path in (("network.lmp", network), ("in.compression", script)):
        if sha(path) != protocol["original_input_hashes"][name]:
            raise ValueError(f"Original physical input changed: {name}")
    selected = pd.read_csv(STUDY / "designs.csv").query("budget == 0.01 and design_id == 'top4_collective'")
    pair_order = [tuple(pair) for pair in protocol["edited_pairs_zero_based"]]
    prior = {(int(row.node_i), int(row.node_j)): row for row in selected.itertuples()}
    if len(prior) != 4 or set(prior) != set(pair_order):
        raise ValueError("Prior fixed top-four pair set changed")
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_bonds(lines)
    edited = lines.copy()
    changes = []
    for pair, declared_k in zip(pair_order, protocol["new_physical_K"]):
        row = prior[pair]
        if abs(float(row.new_K) - float(declared_k)) > 1e-14 or abs(float(row.delta_w) - .01) > 1e-12:
            raise ValueError(f"Declared K or delta-w differs from prior design: {pair}")
        bond_type = bonds[pair]
        line_i, old_k, rest = coeff[bond_type]
        if abs(old_k - float(row.old_K)) > 5.1e-7 or abs(rest - float(row.old_w / row.old_K)) > 5.1e-7:
            raise ValueError(f"Original physical coefficient differs from prior graph: {pair}")
        match = re.fullmatch(r"(\s*\d+\s+)(\S+)(.*\n)", lines[line_i])
        if match is None:
            raise ValueError(f"Cannot replace only K token for {pair}")
        edited[line_i] = match.group(1) + format(float(row.new_K), ".17g") + match.group(3)
        if edited[line_i] == lines[line_i]:
            raise ValueError(f"Physical edit vanished: {pair}")
        changes.append({"node_i": pair[0], "node_j": pair[1], "bond_type": bond_type,
                        "old_K_lammps": old_k, "old_L0_lammps": rest,
                        "new_K_prior": float(row.new_K), "new_w_prior": float(row.new_w),
                        "delta_w_prior": float(row.delta_w),
                        "effective_delta_w_vs_lammps": (float(row.new_K)-old_k)*rest})
    changed_lines = [i for i, (a, b) in enumerate(zip(lines, edited)) if a != b]
    if len(lines) != len(edited) or len(changed_lines) != 4:
        raise ValueError("Edited network changed other than four K lines")
    script_text = script.read_text()
    if script_text.count("run 299800\n") != 1 or "904379" not in script_text:
        raise ValueError("Original compression script differs from declared recipe")
    short_script = script_text.replace("run 299800\n", "run 99800\n")
    if short_script.count("run 99800\n") != 1 or short_script.replace("run 99800\n", "run 299800\n") != script_text:
        raise ValueError("Unexpected script modification")
    inputs = OUT / "inputs"
    if inputs.exists() or (OUT / "frozen_designs.json").exists():
        raise FileExistsError("Physical designs are already frozen")
    designs = []
    for name, content in (("original", lines), ("top4_delta_w_001", edited)):
        folder = inputs / name
        folder.mkdir(parents=True)
        (folder / "network.lmp").write_text("".join(content))
        (folder / "in.compression").write_text(short_script)
        designs.append({"design_id": name, "network_path": str((folder / "network.lmp").relative_to(OUT)),
                        "script_path": str((folder / "in.compression").relative_to(OUT)),
                        "network_sha256": sha(folder / "network.lmp"),
                        "script_sha256": sha(folder / "in.compression")})
    if sha(inputs / "original/network.lmp") != sha(network):
        raise ValueError("Original network is not byte-identical")
    dump(OUT / "frozen_designs.json", {"status": "frozen_before_lammps", "protocol_sha256": sha(protocol_path),
                                      "designs": designs, "changes": changes,
                                      "changed_network_line_indices_zero_based": changed_lines,
                                      "original_network_sha256": sha(network),
                                      "original_script_sha256": sha(script)})
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir()
    shutil.copytree(ROOT / "src/lss", snapshot / "src/lss", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    graph_utils = Path("/rg/mendels_prj/alexander.z/DL-course-project/.venv/lib/python3.10/site-packages/graph_utils")
    shutil.copytree(graph_utils, snapshot / "src/graph_utils", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT.parent / "MetaForge/src/auxetic", snapshot / "src/auxetic",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(CODE / "run_physical.py", snapshot / "run_physical.py")
    files = sorted(snapshot.rglob("*.py"))
    dump(OUT / "source_manifest.json", {"snapshot_root": "code_snapshot",
                                        "files": [{"path": str(p.relative_to(snapshot)), "sha256": sha(p)} for p in files],
                                        "physical_pbs_sha256": sha(CODE / "physical.pbs"),
                                        "prepare_sha256": sha(Path(__file__))})
    print(json.dumps({"designs": designs, "changed_lines": changed_lines,
                      "code_files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
