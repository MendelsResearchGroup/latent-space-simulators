"""Pristine inputs for the sealed 71-network independent engineering cohort."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from hpc.experiments.lens_fresh_v1 import cohort as F
from hpc.experiments.lens_fresh_v1.physical_input import load_original
from hpc.experiments.lens_local_cv_v1 import physical as P


ROOT = F.OUT
SOURCES = ("node_low", "stiffness_low")
EXPECTED = {"node_low": 31, "stiffness_low": 40}
HIGH = {"node_low": 8, "stiffness_low": 10}


def cohort() -> list[dict]:
    """Read the sealed prospective cohort without resampling or using edited scores."""
    selected = json.loads((ROOT / "cohort.json").read_text())
    protocol_path = ROOT / "protocol.json"
    F.C.J.checked(protocol_path, selected["protocol"])
    F.C.J.checked(protocol_path, json.loads((ROOT / "lock.json").read_text())["protocol"])
    protocol = json.loads(protocol_path.read_text())
    if len(protocol["rows"]) != 71:
        raise ValueError("Prospective cohort count changed")
    if set(selected["chosen"]) != set(SOURCES) or any(
        len(selected["chosen"][source]) != HIGH[source] for source in SOURCES
    ):
        raise ValueError("Sealed high-response selection changed")
    jobs = []
    for source in SOURCES:
        rows = sorted((r for r in protocol["rows"] if r["source"] == source),
                      key=lambda r: r["index"])
        if len(rows) != EXPECTED[source] or [r["index"] for r in rows] != list(
            range(200, 200 + EXPECTED[source])
        ):
            raise ValueError(f"Sealed {source} original IDs changed")
        high = set(selected["chosen"][source])
        if len(high) != HIGH[source] or not high <= {r["index"] for r in rows}:
            raise ValueError(f"Invalid sealed high-response IDs: {source}")
        for row in rows:
            folder = Path(row["folder"])
            baseline = folder / "baseline.json"
            F.C.J.checked(baseline, selected["baseline"][str(folder)])
            b = json.loads(baseline.read_text())
            if (b["source"], b["index"]) != (source, row["index"]):
                raise ValueError("Baseline identity changed")
            for name, digest in (("network.lmp", row["network_sha256"]),
                                 ("template", row["template"]),
                                 ("in.compression", row["script_sha256"]),
                                 ("trajectory.lammpstrj", b["trajectory_sha256"])):
                F.C.J.checked(folder / name, digest)
            text = (folder / "template").read_text()
            seed = 904298 + row["index"]
            if (text.count("run 299800") != 1 or text.count("run 20000") != 1 or
                f"velocity all create 1e-07 {seed} " not in text or
                f"fix thermostat all langevin 1e-07 1e-07 10 {seed}" not in text or
                (folder / "in.compression").read_text() != text.replace("run 299800", "run 10000")):
                raise ValueError(f"Original low-temperature script changed: {source}/{row['index']}")
            if not b["valid"] or b["frames_valid"] != 51:
                raise ValueError(f"Original baseline invalid: {source}/{row['index']}")
            jobs.append(dict(source=source, index=row["index"], folder=str(folder),
                box_original=b["p_box_fit_10_50"],
                boundary_original=b["p_boundary_fit_10_50"],
                high=row["index"] in high, topology=row["topology"],
                network_sha256=row["network_sha256"],
                template_sha256=row["template"],
                baseline_sha256=selected["baseline"][str(folder)],
                trajectory_sha256=b["trajectory_sha256"],
                chunk_hash=row["chunk_hash"], protocol_sha256=selected["protocol"]))
    return jobs


def prepare(job: dict) -> dict:
    """Build physical/model graph fields from the untouched original and baseline."""
    source, index = job["source"], job["index"]
    canonical = next((row for row in cohort()
                      if (row["source"], row["index"]) == (source, index)), None)
    if canonical != job:
        raise ValueError("Input job differs from sealed cohort")
    folder = Path(job["folder"])
    # The historical loader requires a long-run script beside the 51-frame
    # baseline. Temporary symlinks satisfy that interface without modifying
    # any original, trajectory, or pre-existing script.
    with tempfile.TemporaryDirectory(prefix="lss_invariant_original_") as temporary:
        staging = Path(temporary)
        for source_name, target_name in (("network.lmp", "network.lmp"),
                                         ("template", "in.compression"),
                                         ("trajectory.lammpstrj", "trajectory.lammpstrj")):
            (staging / target_name).symlink_to(folder / source_name)
        info = load_original(source, index, staging)
    info["network"] = folder / "network.lmp"
    info["script"] = folder / "template"
    info["source_network_sha256"] = job["network_sha256"]
    info["source_script_sha256"] = job["template_sha256"]
    baseline = json.loads((folder / "baseline.json").read_text())
    for key in ("box", "boundary"):
        if not np.isclose(job[f"{key}_original"], baseline[f"p_{key}_fit_10_50"],
                          atol=0, rtol=0):
            raise ValueError("Original physical score changed")
    for side, indices in baseline["sides"].items():
        np.testing.assert_array_equal(info["sides"][side], indices)
    if (info["thermal_seed"] != 904298 + index or info["temperature_K"] != 1e-7 or
        info["source_network_sha256"] != job["network_sha256"] or
        info["source_script_sha256"] != job["template_sha256"]):
        raise ValueError("Physical original mismatch")
    pairs = [tuple(map(int, pair)) for pair in info["pairs"]]
    if pairs != sorted(pairs) or len(pairs) != len(set(pairs)):
        raise ValueError("Model/physical stiffness ordering changed")
    physical_k = np.asarray([info["coeff"][info["bonds"][pair]][1] for pair in pairs])
    np.testing.assert_array_equal(info["k"], physical_k)
    info["pairs"] = pairs
    info["sim"] = info["sim"][:1]
    return info


def export(info: dict, folder: str | Path, dx, dlogk) -> dict:
    """Expose the frozen physical writer and verification fields to orchestration."""
    receipt = P.export(info, folder, dx, dlogk)
    return dict(P.verification_info(info), **receipt)
