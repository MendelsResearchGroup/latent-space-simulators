"""Freeze unchanged original ID81/82 reference acquisitions before physics."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort/reference_acquisition"
PRIOR = ROOT / "notebooks/results/mini_temperature200_early_path"
PRIOR_PREPARE = ROOT / "hpc/experiments/mini_temperature200_early_path/prepare.py"
SOURCE = ROOT.parent / "MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500"
HERE = Path(__file__).resolve().parent
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Reference acquisition already frozen: {OUT}")
    prior_manifest = json.loads((PRIOR / "source_manifest.json").read_text())
    prior_prepare_sha = next(row["sha256"] for row in prior_manifest["files"]
                             if row["path"] == "prepare.py")
    if sha(PRIOR_PREPARE) != prior_prepare_sha or \
       sha(PRIOR / "code_snapshot/prepare.py") != prior_prepare_sha:
        raise ValueError("Prior original script recipe changed")
    spec = importlib.util.spec_from_file_location("frozen_early_prepare", PRIOR_PREPARE)
    prior_prepare = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prior_prepare
    spec.loader.exec_module(prior_prepare)
    records = json.loads(DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    OUT.mkdir(parents=True)
    frozen = OUT / "frozen_inputs"
    frozen.mkdir()
    networks = {}
    for index in (81, 82):
        record = records[index]
        if record["source_index"] != index or record["thermal_seed"] != 904298 + index:
            raise ValueError(f"Original identity or thermal seed changed: {index}")
        network = SOURCE / f"runs/network_{index:05d}/network.lmp"
        script = SOURCE / f"runs/network_{index:05d}/in.compression"
        trajectory = Path(record["trajectory_path"])
        if sha(trajectory) != record["trajectory_sha256"]:
            raise ValueError(f"Cached original trajectory changed: {index}")
        original = script.read_text()
        seed = str(record["thermal_seed"])
        if original.count(seed) < 2:
            raise ValueError(f"Original script thermal seed changed: {index}")
        shortened = prior_prepare.script_for(original, [])
        directory = frozen / str(index)
        directory.mkdir()
        shutil.copy2(network, directory / "network.lmp")
        (directory / "in.compression").write_text(shortened)
        networks[str(index)] = {
            "source": "stiffness_low", "trajectory_id": index,
            "thermal_seed": record["thermal_seed"],
            "original_network": {"path": str(network), "sha256": sha(network)},
            "original_script": {"path": str(script), "sha256": sha(script)},
            "cached_trajectory": {"path": str(trajectory), "sha256": sha(trajectory)},
            "frozen_network": {"path": str(directory / "network.lmp"),
                               "sha256": sha(directory / "network.lmp")},
            "frozen_script": {"path": str(directory / "in.compression"),
                              "sha256": sha(directory / "in.compression")},
        }
        if networks[str(index)]["original_network"]["sha256"] != \
           networks[str(index)]["frozen_network"]["sha256"]:
            raise ValueError(f"Original network copy changed: {index}")
    protocol = {
        "status": "frozen_before_reference_acquisition",
        "purpose": "Unchanged original full-precision physical reference inputs for fixed nonauxetic IDs81/82; no engineering intervention or outcome-based selection",
        "cohort_rule": "IDs81,82 fixed from archived stiffness_low pfit80..100 before reference acquisition; both retained regardless new response",
        "network_ids": [81, 82], "networks": networks,
        "frame_count": 101, "dump_every": 200, "last_md_step": 20000,
        "recipe": "prior frozen early_path prepare.script_for(original, []): original minimization/20k equilibration and RNG unchanged; add %.17g dump precision; compression run 20000 after reset_timestep0; zero bond edits",
        "resources": {"queue": "mendels_q", "cpus": 2, "memory_gb": 4,
                      "place": "free:shared", "walltime": "00:15:00", "workers": 2,
                      "threads_per_lammps": 1},
        "dependencies": {
            "data_manifest": {"path": str(DATA_MANIFEST), "sha256": sha(DATA_MANIFEST)},
            "prior_prepare_sha256": prior_prepare_sha,
            "prior_source_manifest_sha256": sha(PRIOR / "source_manifest.json"),
            "prior_run_sha256": sha(PRIOR / "code_snapshot/run.py"),
            "frozen_physical_helper_sha256": sha(PRIOR / "code_snapshot/run_physical.py"),
            "lammps_wrapper_sha256": prior_manifest["lammps_wrapper_sha256"],
            "lammps_binary_sha256": prior_manifest["lammps_binary_sha256"],
        },
    }
    dump(OUT / "protocol.json", protocol)
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir()
    files = []
    for name in ("freeze_reference.py", "run_reference.py", "submit_reference.py", "reference.pbs"):
        shutil.copy2(HERE / name, snapshot / name)
        files.append({"path": name, "sha256": sha(snapshot / name)})
    dump(OUT / "source_manifest.json", {
        "snapshot_root": "code_snapshot", "files": files,
        "protocol_sha256": sha(OUT / "protocol.json"),
        "frozen_input_sha256": {index: {kind: data[f"frozen_{kind}"]["sha256"]
                                         for kind in ("network", "script")}
                                for index, data in networks.items()},
    })
    print(json.dumps({"protocol_sha256": sha(OUT / "protocol.json"),
                      "source_manifest_sha256": sha(OUT / "source_manifest.json"),
                      "network_ids": [81, 82]}, sort_keys=True))


if __name__ == "__main__":
    main()
