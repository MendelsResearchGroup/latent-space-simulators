"""Run frozen fresh-structure physical conditions without response-based filtering."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

import torch


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_fresh_structure30_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def checked_file(path: Path, digest: str) -> None:
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing or changed frozen file: {path}")


def frozen_state() -> tuple[dict, dict]:
    protocol = json.loads((CODE / "protocol.json").read_text())
    manifest_path = OUT / "cohort_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest["code_sha256"].items():
        checked_file(CODE / name, digest)
    if manifest["archive_sha256"] != protocol["archive_sha256"] or manifest["status"] != "prepared_before_physics":
        raise ValueError("Cohort or archive identity changed")
    freeze_path = OUT / "global_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze["cohort_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Global freeze does not bind the cohort")
    if not freeze["frozen_files"] or not freeze["evaluation_manifest_sha256"]:
        raise ValueError("Global freeze must bind nonempty evaluator and model inputs")
    checked_file(Path(freeze["evaluation_manifest_path"]), freeze["evaluation_manifest_sha256"])
    for path, digest in freeze["frozen_files"].items():
        checked_file(Path(path), digest)
    snapshot = ROOT / protocol["metaforge_snapshot"]["path"]
    checked_file(snapshot / "manifest.json", protocol["metaforge_snapshot"]["manifest_sha256"])
    for name, digest in json.loads((snapshot / "manifest.json").read_text()).items():
        if name.startswith("auxetic/") or name.startswith("graph_utils/"):
            checked_file(snapshot / name, digest)
    checked_file(Path(protocol["physics"]["lammps_binary"]), protocol["physics"]["lammps_sha256"])
    sys.path.insert(0, str(snapshot))
    return protocol, manifest


def condition_assignments(protocol: dict, manifest: dict) -> list[tuple[str, int, dict]]:
    return [(source, base, row)
            for source in protocol["source_order"]
            for base in protocol["thermal_seed_bases"]
            for row in manifest["records"][source]]


def validate_trajectory(trajectory: list, initial, *, source: str, new_id: int,
                        temperature: float, seed: int, sample_every: int) -> None:
    if len(trajectory) != 201:
        raise ValueError("Trajectory must contain exactly 201 frames")
    for index, frame in enumerate(trajectory):
        if int(frame.time) != index * sample_every:
            raise ValueError(f"Frame {index}: changed MD cadence")
        if float(frame.temperature_K) != temperature or bool(frame.lj_active):
            raise ValueError(f"Frame {index}: changed thermal or LJ condition")
        if int(frame.source_index) != new_id or int(frame.thermal_seed) != seed or frame.source_name != source:
            raise ValueError(f"Frame {index}: changed source identity")
        if frame.x.shape != initial.x.shape or not torch.equal(frame.edge_index, initial.edge_index):
            raise ValueError(f"Frame {index}: changed graph topology")
        if not torch.equal(frame.edge_attr[:, -1], initial.edge_attr[:, -1]):
            raise ValueError(f"Frame {index}: changed stiffness")
        if not torch.isfinite(frame.x).all() or not torch.isfinite(frame.edge_attr).all():
            raise ValueError(f"Frame {index}: nonfinite graph")


def run_one(protocol: dict, manifest: dict, source: str, base: int, row: dict) -> bool:
    from auxetic.compression import CompressionRunConfig, compression_dump_to_trajectory, run_compression_trajectory

    new_id = int(row["source_index"])
    label = f"network_{new_id:05d}"
    output = OUT / "physics" / source / f"seed_{base}" / label
    output.mkdir(parents=True, exist_ok=True)
    success = output / "receipt.json"
    failure = output / "failure.json"
    if success.exists():
        receipt = json.loads(success.read_text())
        if receipt["source"] != source or receipt["source_index"] != new_id or receipt["seed_base"] != base:
            raise ValueError(f"Existing receipt identity changed: {success}")
        for name, digest in receipt["output_sha256"].items():
            checked_file(output / name, digest)
        return True
    if failure.exists():
        return False
    if list(output.iterdir()):
        raise ValueError(f"Unreceipted output needs reconciliation: {output}")
    seed = base + 1 + new_id
    initial_path = Path(row["initial_graph"])
    checked_file(initial_path, row["initial_graph_sha256"])
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    if int(initial.num_nodes) != row["nodes"] or int(initial.edge_index.shape[1]) != row["directed_edges"]:
        raise ValueError("Initial graph shape changed")
    p = protocol["physics"]
    config = CompressionRunConfig(
        lammps_cmd=p["lammps_binary"], temperature=float(row["temperature_K"]),
        timestep=p["timestep_ps"], strain=p["last_frame_compression_fraction"],
        strain_rate=p["strain_rate_per_ps"], equilibration_steps=p["equilibration_steps"],
        trajectory_frames=p["trajectory_frames"], sample_every=p["sample_every_md_steps"],
        mass=p["mass"], angle_stiffness=p["angle_stiffness"], lj_active=p["lj_active"],
        thermostat_damping=p["thermostat_damping"], transverse_pressure=p["transverse_pressure"],
        barostat_damping=p["barostat_damping"], seed=seed,
    )
    if config.compression_steps != p["compression_steps"] or config.dump_every != p["sample_every_md_steps"]:
        raise ValueError("Compression duration or cadence changed")
    stage = "lammps"
    try:
        run_compression_trajectory(initial, output.parent, label, config=config)
        stage = "convert_dump"
        trajectory = compression_dump_to_trajectory(
            output / "trajectory.lammpstrj", initial, temperature=config.temperature,
            frame_count=201, frame_selection="first")
        for frame in trajectory:
            frame.source_name = source
            frame.source_index = new_id
            frame.source_dataset = "paper_fresh_structure30_v1"
            frame.source_chunk = Path(row["archive_member"]).name
            frame.md_timestep_ps = config.timestep
            frame.thermal_seed = seed
        validate_trajectory(trajectory, initial, source=source, new_id=new_id,
                            temperature=config.temperature, seed=seed, sample_every=config.dump_every)
        pending = output / "trajectory.pt.pending"
        torch.save(trajectory, pending)
        pending.replace(output / "trajectory.pt")
        stage = "receipt"
        output_files = ("network.lmp", "in.compression", "trajectory.lammpstrj", "trajectory.pt",
                        "log.lammps", "compression.dat", "summary.json")
        for name in output_files:
            if not (output / name).is_file():
                raise FileNotFoundError(output / name)
        atomic_json(success, {
            "status": "complete", "source": source, "source_index": new_id,
            "source_category": row["source_category"], "archive_member": row["archive_member"],
            "topology_sha256": row["topology_sha256"], "temperature_K": config.temperature,
            "seed_base": base, "thermal_seed": seed,
            "cohort_manifest_sha256": sha256(OUT / "cohort_manifest.json"),
            "global_freeze_sha256": sha256(OUT / "global_freeze.json"),
            "initial_graph_sha256": row["initial_graph_sha256"],
            "frames": 201, "md_steps_between_frames": config.dump_every,
            "pbs_job_id": os.environ.get("PBS_JOBID"),
            "maxrss_kib_task_to_date": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "output_sha256": {name: sha256(output / name) for name in output_files},
        })
        print(f"COMPLETE {source} {label} T={config.temperature:g} base={base}", flush=True)
        return True
    except Exception as error:
        atomic_json(failure, {
            "status": "failed", "source": source, "source_index": new_id,
            "temperature_K": row["temperature_K"], "seed_base": base,
            "thermal_seed": seed, "stage": stage, "error": repr(error),
            "pbs_job_id": os.environ.get("PBS_JOBID"),
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "retained_files": sorted(path.name for path in output.iterdir()),
        })
        print(f"FAILED {source} {label} base={base} stage={stage}: {error!r}", flush=True)
        if (stage == "lammps" and isinstance(error, subprocess.CalledProcessError)) or \
                (stage == "convert_dump" and isinstance(error, ValueError)):
            return False
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True)
    task = parser.parse_args().task
    protocol, manifest = frozen_state()
    assignments = condition_assignments(protocol, manifest)
    if len(assignments) != protocol["generation"]["conditions"] or task not in range(protocol["generation"]["array_tasks"]):
        raise ValueError("Task or condition count changed")
    start = task * protocol["generation"]["conditions_per_task"]
    batch = assignments[start:start + protocol["generation"]["conditions_per_task"]]
    completed = sum(run_one(protocol, manifest, *condition) for condition in batch)
    print(f"TASK {task}: {completed}/{len(batch)} complete, {len(batch)-completed} failed", flush=True)


if __name__ == "__main__":
    main()
