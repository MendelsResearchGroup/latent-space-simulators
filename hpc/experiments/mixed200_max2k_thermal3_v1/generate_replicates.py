"""Run the two missing max-2K thermal realizations on archived validation networks."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import torch


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OUT = ROOT / "notebooks/results/mixed200_max2k_thermal3_v1"
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import graph_utils
from auxetic.compression import compression_dump_to_trajectory


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def checked_sha(path: Path, digest: str) -> None:
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing or changed frozen input: {path}")


def render_seed(original: str, old_seed: int, new_seed: int) -> str:
    """Change exactly the velocity and Langevin RNG seeds in an archived script."""
    velocity = re.compile(
        rf"^(velocity all create [^\n ]+ ){old_seed}( mom yes rot yes dist gaussian)$",
        re.MULTILINE,
    )
    thermostat = re.compile(
        rf"^(fix thermostat all langevin [^\n ]+ [^\n ]+ [^\n ]+ ){old_seed}$",
        re.MULTILINE,
    )
    result, velocity_count = velocity.subn(rf"\g<1>{new_seed}\g<2>", original)
    result, thermostat_count = thermostat.subn(rf"\g<1>{new_seed}", result)
    if (velocity_count, thermostat_count) != (1, 1):
        raise ValueError("Archived script does not contain exactly the expected RNG lines")
    if result.replace(f" {new_seed} mom yes rot yes dist gaussian", f" {old_seed} mom yes rot yes dist gaussian").replace(
        f" {new_seed}\nfix transverse", f" {old_seed}\nfix transverse"
    ) != original:
        raise ValueError("Rendered compression script changed outside the two RNG seeds")
    return result


def worker_assignments(protocol: dict, worker: int) -> tuple[str, int, range]:
    if worker not in range(8):
        raise ValueError("Worker must be in 0..7")
    source = protocol["source_order"][worker // 4]
    base = protocol["new_seed_bases"][(worker % 4) // 2]
    ids = range(60, 80) if worker % 2 == 0 else range(80, 100)
    return source, base, ids


def validate_trajectory(trajectory: list, reference, *, temperature: float, seed: int,
                        source_index: int, source_chunk: str, source_dataset: str) -> None:
    if len(trajectory) != 1500:
        raise ValueError(f"Expected 1500 frames, got {len(trajectory)}")
    for frame_index, frame in enumerate(trajectory):
        if int(frame.time) != frame_index * 200:
            raise ValueError(f"Frame {frame_index} has incorrect MD step")
        if float(frame.temperature_K) != temperature or bool(frame.lj_active):
            raise ValueError(f"Frame {frame_index} has incorrect temperature or LJ flag")
        if int(frame.thermal_seed) != seed or int(frame.source_index) != source_index:
            raise ValueError(f"Frame {frame_index} has incorrect seed or source index")
        if frame.source_chunk != source_chunk or frame.source_dataset != source_dataset:
            raise ValueError(f"Frame {frame_index} has incorrect source identity")
        if not torch.equal(frame.edge_index, reference.edge_index):
            raise ValueError(f"Frame {frame_index} has changed graph topology")
        if frame.x.shape != reference.x.shape:
            raise ValueError(f"Frame {frame_index} has changed node count or coordinate rank")
        if not torch.equal(frame.edge_attr[:, -1], reference.edge_attr[:, -1]):
            raise ValueError(f"Frame {frame_index} has changed spring stiffness")
        if not torch.isfinite(frame.x).all() or not torch.isfinite(frame.edge_attr).all():
            raise ValueError(f"Frame {frame_index} contains nonfinite values")


def run_one(protocol: dict, inputs: dict, source: str, base: int, source_index: int) -> bool:
    label = f"network_{source_index:05d}"
    frozen = inputs["sources"][source][str(source_index)]
    old_record = frozen["record"]
    temperature = float(old_record["temperature_K"])
    old_seed = int(old_record["thermal_seed"])
    new_seed = base + 1 + source_index
    if old_seed != 904297 + 1 + source_index or temperature not in protocol["temperature_grid_K"]:
        raise ValueError(f"Incorrect archived assignment for {source} ID{source_index}")
    destination = OUT / "physics" / source / f"seed_{base}" / label
    destination.mkdir(parents=True, exist_ok=True)
    success = destination / "receipt.json"
    failure = destination / "failure.json"
    if success.exists():
        receipt = json.loads(success.read_text())
        if receipt["source"] != source or receipt["source_index"] != source_index or \
                receipt["thermal_seed"] != new_seed:
            raise ValueError(f"Existing receipt identity changed: {success}")
        for filename, digest in receipt["output_sha256"].items():
            checked_sha(destination / filename, digest)
        return True
    if failure.exists():
        return False
    if list(destination.iterdir()):
        raise ValueError(f"Unreceipted output exists; reconcile before rerun: {destination}")
    stage = "check_inputs"
    try:
        old_network = CODE / "inputs" / source / label / "network.lmp"
        old_script = CODE / "inputs" / source / label / "in.compression"
        old_trajectory = Path(old_record["trajectory"])
        checked_sha(old_network, frozen["network_sha256"])
        checked_sha(old_script, frozen["script_sha256"])
        checked_sha(old_trajectory, old_record["sha256"])
        if old_record["source_index"] != source_index:
            raise ValueError("Archived source index changed")

        stage = "prepare_lammps"
        shutil.copy2(old_network, destination / "network.lmp")
        script = render_seed(old_script.read_text(), old_seed, new_seed)
        (destination / "in.compression").write_text(script)
        checked_sha(destination / "network.lmp", frozen["network_sha256"])

        stage = "run_lammps"
        with (destination / "lmp.stdout").open("w") as stdout, \
                (destination / "lmp.stderr").open("w") as stderr:
            result = subprocess.run(
                [protocol["lammps"]["binary"], "-screen", "none", "-in", "in.compression"],
                cwd=destination, stdout=stdout, stderr=stderr, check=False,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "LSS_LAMMPS_THREADS": "1"},
            )
        if result.returncode:
            raise RuntimeError(f"LAMMPS exited {result.returncode}")

        stage = "convert_dump"
        original = torch.load(old_trajectory, map_location="cpu", weights_only=False)
        if len(original) != 1500 or int(original[0].time) != 0:
            raise ValueError("Original per-network trajectory is incomplete")
        reference = original[0]
        if int(reference.source_index) != source_index or \
                int(reference.thermal_seed) != old_seed or \
                float(reference.temperature_K) != temperature or \
                not torch.equal(reference.edge_attr[:, -1], original[-1].edge_attr[:, -1]):
            raise ValueError("Original template metadata or spring stiffness changed")
        del original
        gc.collect()
        trajectory = compression_dump_to_trajectory(
            destination / "trajectory.lammpstrj", reference,
            temperature=temperature, frame_count=1500, frame_selection="first",
        )
        for frame in trajectory:
            frame.source_index = source_index
            frame.source_dataset = frozen["source_dataset"]
            frame.source_chunk = old_record["source_chunk"]
            frame.md_timestep_ps = 0.01
            frame.thermal_seed = new_seed
        validate_trajectory(
            trajectory, reference, temperature=temperature, seed=new_seed,
            source_index=source_index, source_chunk=old_record["source_chunk"],
            source_dataset=frame.source_dataset,
        )
        pending = destination / "trajectory.pt.pending"
        torch.save(trajectory, pending)
        pending.replace(destination / "trajectory.pt")
        del trajectory
        gc.collect()

        stage = "receipt"
        output_files = ("network.lmp", "in.compression", "trajectory.lammpstrj",
                        "trajectory.pt", "log.lammps", "compression.dat",
                        "lmp.stdout", "lmp.stderr")
        for filename in output_files:
            if not (destination / filename).is_file():
                raise FileNotFoundError(destination / filename)
        save_json(success, {
            "status": "complete", "source": source, "source_index": source_index,
            "source_chunk": old_record["source_chunk"], "temperature_K": temperature,
            "seed_base": base, "thermal_seed": new_seed,
            "original_thermal_seed": old_seed,
            "original_trajectory_sha256": old_record["sha256"],
            "original_network_sha256": frozen["network_sha256"],
            "original_script_sha256": frozen["script_sha256"],
            "original_recipe_sha256": protocol["original_recipe_sha256"][source],
            "generation_audit_sha256": protocol["generation_audit_sha256"],
            "input_manifest_sha256": sha256(OUT / "inputs_manifest.json"),
            "frozen_code_manifest_sha256": sha256(CODE / "manifest.json"),
            "pbs_job_id": os.environ.get("PBS_JOBID"),
            "frames": 1500, "md_steps_between_frames": 200,
            "maxrss_kib_worker_to_date": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "output_sha256": {name: sha256(destination / name) for name in output_files},
        })
        print(f"COMPLETE {source} seed_base={base} ID={source_index}", flush=True)
        return True
    except Exception as error:
        save_json(failure, {
            "status": "failed", "source": source, "source_index": source_index,
            "seed_base": base, "thermal_seed": new_seed, "stage": stage,
            "error": repr(error), "pbs_job_id": os.environ.get("PBS_JOBID"),
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "retained_files": sorted(path.name for path in destination.iterdir()),
        })
        print(f"FAILED {source} seed_base={base} ID={source_index}: {error!r}", flush=True)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, required=True)
    args = parser.parse_args()
    protocol = json.loads((CODE / "protocol.json").read_text())
    inputs = json.loads((OUT / "inputs_manifest.json").read_text())
    manifest = json.loads((CODE / "manifest.json").read_text())
    for filename, digest in manifest.items():
        checked_sha(CODE / filename, digest)
    if Path(graph_utils.__file__).resolve().parent != (CODE / "graph_utils").resolve():
        raise ValueError("Conversion did not import the frozen graph_utils package")
    checked_sha(Path(protocol["lammps"]["binary"]), protocol["lammps"]["binary_sha256"])
    if inputs["protocol_sha256"] != sha256(CODE / "protocol.json"):
        raise ValueError("Inputs manifest was prepared for a different protocol")
    source, base, ids = worker_assignments(protocol, args.worker)
    outcomes = [run_one(protocol, inputs, source, base, index) for index in ids]
    if not all(outcomes):
        raise SystemExit(f"Worker {args.worker}: {sum(outcomes)}/20 complete; failures retained")


if __name__ == "__main__":
    main()
