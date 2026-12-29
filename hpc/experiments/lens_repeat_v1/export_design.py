"""Export checked Fig. 5 latent paths from the archived parent study.

The manuscript figure redraws only from its own CSV and provenance files.
This script is the separate, rerunnable archive validation and export step.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[3]
PAPER = PROJECT / "paper_spatial_jepa_revision"
DATA = PAPER / "source_data/figure_data/lens_design"
ANGLES = PROJECT / "notebooks/results/lens_ae1_angles_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return actual


def main():
    provenance_path = DATA / "latent_paths_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    assert provenance["first_fit_seed"] == 123
    plan_path = PROJECT / provenance["ensemble_plan"]["path"]
    checked(plan_path, provenance["ensemble_plan"]["sha256"])
    plan = json.loads(plan_path.read_text())
    member = next(item for item in plan["members"] if item["seed"] == 123)
    if member["target"] != provenance["reference"]:
        raise ValueError("Archived first-fit reference differs from paper provenance")
    checked(Path(member["folder"]) / "ae.pt", provenance["reference"]["ae"])
    checked(PROJECT / provenance["ensemble_results"]["path"],
            provenance["ensemble_results"]["sha256"])
    checked(DATA / provenance["networks_and_gaps"]["table"],
            provenance["networks_and_gaps"]["sha256"])
    for relative, expected in provenance["networks_and_gaps"]["source_sha256"].items():
        checked(PROJECT / relative, expected)

    ensemble_path = DATA / "ensemble.csv"
    with ensemble_path.open(newline="") as handle:
        ensemble = list(csv.DictReader(handle))
    with (PROJECT / "notebooks/results/lens_ae1_ensemble_v1/networks.csv").open(newline="") as handle:
        archived_ensemble = list(csv.DictReader(handle))
    if ensemble != archived_ensemble or len(ensemble) != 71:
        raise ValueError("Paper ensemble table differs from archived network responses")
    identities = {(row["source"], int(row["index"])) for row in ensemble}
    if len(identities) != 71 or not all(row["valid"] == "True" for row in ensemble):
        raise ValueError("Expected 71 unique valid ensemble responses")

    summary_path = ANGLES / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["total"] != summary["valid"] or summary["total"] != 71:
        raise ValueError("Expected 71 checked angle paths")
    flat, sources, traces = [], {}, {}
    seen = set()
    for record in summary["cases"]:
        key = (record["source"], int(record["index"]))
        if key not in identities or key in seen:
            raise ValueError(f"Duplicate or unexpected path: {key}")
        seen.add(key)
        case_path = ANGLES / record["csv"]
        checked(case_path, record["csv_sha256"])
        with case_path.open(newline="") as handle:
            case_rows = list(csv.DictReader(handle))
        if len(case_rows) != record["accepted_steps"] + 1:
            raise ValueError(f"Accepted path length differs: {case_path}")
        z = []
        for step, row in enumerate(case_rows):
            if (row["case"], row["source"], int(row["index"]), int(row["step"])) != (
                    record["case"], key[0], key[1], step):
                raise ValueError(f"Path identity/step mismatch: {case_path}")
            point = json.loads(row["z"])[0]
            if len(point) != 2 or not np.isfinite(point).all():
                raise ValueError(f"Nonfinite first-fit CV: {case_path}")
            z.append(point)
            flat.append(dict(source=key[0], index=key[1], step=step,
                             z1=point[0], z2=point[1]))
        sources[str(case_path.relative_to(PROJECT))] = dict(
            sha256=record["csv_sha256"], steps=len(z), start=z[0], end=z[-1])
        trace_path = PROJECT / "notebooks/results/lens_ae1_ensemble_v1" / record["case"] / "trace.json"
        trace = json.loads(trace_path.read_text())
        if sum(bool(item["accepted"]) for item in trace) != record["accepted_steps"]:
            raise ValueError(f"Trace acceptance mismatch: {trace_path}")
        traces[record["case"]] = dict(path=str(trace_path.relative_to(PROJECT)),
                                     sha256=sha(trace_path), accepted=record["accepted_steps"],
                                     total=len(trace))
    if seen != identities:
        raise ValueError("Missing an ensemble path")

    export_path = DATA / "latent_paths.csv"
    with export_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source", "index", "step", "z1", "z2"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    provenance.update(
        description=("Accepted ensemble optimization states for all 71 originals in the first "
                     "encoder's seed-123 z1,z2 coordinates. Family mean paths use initially "
                     "positive originals, align accepted steps, and carry terminal states forward."),
        sources=sources, accepted_traces=traces,
        angle_summary=dict(path=str(summary_path.relative_to(PROJECT)), sha256=sha(summary_path)),
        ensemble_csv=dict(path=str(ensemble_path.relative_to(PROJECT)), sha256=sha(ensemble_path)),
        export=dict(path=str(export_path.relative_to(PROJECT)), sha256=sha(export_path), rows=len(flat)),
        panel_a=dict(start_color="original measured box p; continuous zero-centered palette",
                     color_scale=dict(vmin=-.55, center=0, vmax=.39,
                                      colors=["#454B9B", "#A2A1CC", "#E9E1D8", "#E8AA86", "#B7403B"]),
                     endpoint_marker="neutral small cross",
                     mean_path="initially positive originals; accepted-step aligned, final carried forward",
                     arrow_display_offset_points=[6, 6],
                     arrow_note="Arrows are shifted upper right by six display points so starts remain visible."),
    )
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Exported {len(flat)} accepted states from {len(seen)} archived cases")


if __name__ == "__main__":
    main()
