"""Freeze the reviewed thermal-replica generator, original inputs, and provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mixed200_max2k_thermal3_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1"
CODE = OUT / "code_v1"
METAFORGE = ROOT.parent / "MetaForge"
OWN_FILES = ("generate_replicates.py", "generate.pbs", "submit.py", "freeze.py", "protocol.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def freeze() -> None:
    if CODE.exists() or (OUT / "inputs_manifest.json").exists() or \
            (OUT / "job_ledger.json").exists() or (OUT / "physics").exists():
        raise FileExistsError("Thermal study has already been frozen or started")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if protocol["validation_ids_inclusive"] != [60, 99] or \
            protocol["new_seed_bases"] != [104729, 224737] or \
            protocol["existing_seed_base"] != 904297 or \
            protocol["physics"]["frames"] != 1500 or \
            protocol["physics"]["dump_every_steps"] != 200 or \
            protocol["physics"]["compression_steps"] != 299800:
        raise ValueError("Reviewed thermal-replica scope changed")
    for name in OWN_FILES:
        if name.endswith(".py"):
            compile((HERE / name).read_text(), str(HERE / name), "exec")
    lammps = Path(protocol["lammps"]["binary"])
    if sha256(lammps) != protocol["lammps"]["binary_sha256"]:
        raise ValueError("LAMMPS binary changed")
    if sha256(OUT / "generation_audit.json") != protocol["generation_audit_sha256"]:
        raise ValueError("Measured generation preparation audit changed")
    graph_utils_source = Path(protocol["graph_utils_source"]["package_path"])
    for name, digest in protocol["graph_utils_source"]["sha256_by_file"].items():
        if sha256(graph_utils_source / name) != digest:
            raise ValueError(f"graph_utils runtime source changed: {name}")

    manifest_data: dict = {
        "study": protocol["study"],
        "protocol_sha256": sha256(HERE / "protocol.json"),
        "sources": {},
    }
    for source in protocol["source_order"]:
        branch = protocol["source_branches"][source]
        original_root = Path(protocol["original_root"]) / branch
        original_manifest_path = original_root / "manifest.json"
        if sha256(original_manifest_path) != protocol["original_manifest_sha256"][source]:
            raise ValueError(f"Original manifest changed: {source}")
        original_manifest = json.loads(original_manifest_path.read_text())
        if original_manifest["status"] != "complete" or len(original_manifest["records"]) != 200:
            raise ValueError(f"Original dataset incomplete: {source}")
        if sha256(original_root / "recipe.json") != protocol["original_recipe_sha256"][source]:
            raise ValueError(f"Original recipe hash changed: {source}")
        recipe = json.loads((original_root / "recipe.json").read_text())
        if recipe["temperatures_K"] != protocol["temperature_grid_K"] or \
                recipe["assignment_seed"] != 904297 or \
                recipe["thermal_seed_base"] != 904297 or \
                recipe["config"]["trajectory_frames"] != 1500 or \
                recipe["config"]["sample_every"] != 200:
            raise ValueError(f"Original recipe changed: {source}")
        for name in ("compression.py", "thermal.py", "utils.py", "network.py"):
            relative = f"src/auxetic/{name}"
            if sha256(METAFORGE / relative) != recipe["code_sha256"][relative]:
                raise ValueError(f"Original MetaForge source changed: {relative}")
        source_dataset = Path(recipe["source"]).name
        rows = {}
        for index in range(60, 100):
            record = original_manifest["records"][index]
            if record["source_index"] != index or \
                    record["thermal_seed"] != 904297 + 1 + index or \
                    record["temperature_K"] not in protocol["temperature_grid_K"]:
                raise ValueError(f"Original validation identity changed: {source} ID{index}")
            label = f"network_{index:05d}"
            run_dir = original_root / "runs" / label
            network = run_dir / "network.lmp"
            script = run_dir / "in.compression"
            trajectory = Path(record["trajectory"])
            if not all(path.is_file() for path in (network, script, trajectory)) or \
                    sha256(trajectory) != record["sha256"]:
                raise ValueError(f"Original validation artifact changed: {source} ID{index}")
            text = script.read_text()
            seed = str(record["thermal_seed"])
            velocity = [line for line in text.splitlines() if line.startswith("velocity all create ")]
            thermostat = [line for line in text.splitlines() if line.startswith("fix thermostat all langevin ")]
            if len(velocity) != 1 or len(thermostat) != 1 or \
                    velocity[0].split()[4] != seed or thermostat[0].split()[-1] != seed or \
                    "run 20000" not in text or "run 299800" not in text or \
                    "dump trajectory all custom 200" not in text:
                raise ValueError(f"Archived LAMMPS protocol changed: {source} ID{index}")
            rows[str(index)] = {
                "record": {field: record[field] for field in (
                    "source_index", "source_chunk", "temperature_K", "thermal_seed",
                    "trajectory", "sha256")},
                "source_dataset": source_dataset,
                "network_sha256": sha256(network),
                "script_sha256": sha256(script),
            }
        manifest_data["sources"][source] = rows

    CODE.mkdir(parents=True)
    for name in OWN_FILES:
        shutil.copy2(HERE / name, CODE / name)
    package = METAFORGE / "src/auxetic"
    frozen_package = CODE / "auxetic"
    frozen_package.mkdir()
    for path in sorted(package.glob("*.py")):
        shutil.copy2(path, frozen_package / path.name)
    frozen_graph_utils = CODE / "graph_utils"
    frozen_graph_utils.mkdir()
    for name, digest in protocol["graph_utils_source"]["sha256_by_file"].items():
        shutil.copy2(graph_utils_source / name, frozen_graph_utils / name)
        if sha256(frozen_graph_utils / name) != digest:
            raise ValueError(f"Frozen graph_utils copy changed: {name}")
    for source in protocol["source_order"]:
        branch = protocol["source_branches"][source]
        original_root = Path(protocol["original_root"]) / branch
        for index in range(60, 100):
            label = f"network_{index:05d}"
            target = CODE / "inputs" / source / label
            target.mkdir(parents=True)
            for name, field in (("network.lmp", "network_sha256"),
                                ("in.compression", "script_sha256")):
                shutil.copy2(original_root / "runs" / label / name, target / name)
                if sha256(target / name) != manifest_data["sources"][source][str(index)][field]:
                    raise ValueError(f"Frozen input copy changed: {source} ID{index} {name}")
    code_hashes = {name: sha256(CODE / name) for name in OWN_FILES}
    code_hashes.update({f"auxetic/{path.name}": sha256(path) for path in frozen_package.glob("*.py")})
    code_hashes.update({f"graph_utils/{path.name}": sha256(path)
                        for path in frozen_graph_utils.glob("*.py")})
    write_json(CODE / "manifest.json", code_hashes)
    write_json(OUT / "inputs_manifest.json", manifest_data)
    write_json(OUT / "job_ledger.json", {
        "study": protocol["study"], "status": "frozen_before_submission",
        "code_manifest_sha256": sha256(CODE / "manifest.json"),
        "inputs_manifest_sha256": sha256(OUT / "inputs_manifest.json"),
        "jobs": [], "attempts": [], "physics_conditions_expected": 160,
        "existing_realizations_reused": 80,
    })
    print(f"Frozen inputs and code: {OUT}")


if __name__ == "__main__":
    freeze()
