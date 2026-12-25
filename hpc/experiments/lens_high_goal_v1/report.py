"""Small, staged report for one sealed final position design per network."""

import csv
import json
from pathlib import Path
from statistics import mean


SOURCES = ("node_low", "stiffness_low")
FIELDS = (
    "source", "index", "id", "boundary_original", "boundary_edited",
    "reduction", "box_original", "box_edited", "box_reduction",
    "status", "error", "label", "path", "iteration", "freeze_sha256",
)


def write_report(out: Path, rows: list[dict]) -> dict:
    """Write per-network CSV and source summaries for a staged final-design run.

    ``eligible`` is the fixed cohort size (10 per source). Response means use
    valid physical pairs only; missing measurements are represented by null in
    JSON and empty cells in CSV. A reduction is original minus edited p-ratio.
    """
    records = []
    seen = set()
    for row in rows:
        source, index = row["source"], row["index"]
        if source not in SOURCES:
            raise ValueError(f"unknown source: {source!r}")
        key = source, index
        if key in seen:
            raise ValueError(f"duplicate final design: {key!r}")
        seen.add(key)
        valid, status = row["valid"], row["status"]
        if status not in ("completed", "geometry_failed", "physical_failed") or valid != (status == "completed"):
            raise ValueError(f"inconsistent verification status: {key!r}")
        if valid and any(row[f"{part}_edited"] is None for part in ("boundary", "box")):
            raise ValueError(f"missing valid response: {key!r}")
        if not valid and any(row[f"{part}_edited"] is not None for part in ("boundary", "box")):
            raise ValueError(f"invalid design has edited response: {key!r}")
        records.append({
            "source": source,
            "index": index,
            "id": index,
            "boundary_original": row["boundary_original"],
            "boundary_edited": row["boundary_edited"] if valid else None,
            "reduction": row["boundary_original"] - row["boundary_edited"] if valid else None,
            "box_original": row["box_original"],
            "box_edited": row["box_edited"] if valid else None,
            "box_reduction": row["box_original"] - row["box_edited"] if valid else None,
            "status": status,
            "error": row["error"],
            "label": row["label"],
            "path": row["path"],
            "iteration": row["iteration"],
            "freeze_sha256": row["freeze_sha256"],
        })

    counts = {source: sum(record["source"] == source for record in records) for source in SOURCES}
    if any(count > 10 for count in counts.values()):
        raise ValueError("more than 10 final designs in one source")
    records.sort(key=lambda record: (SOURCES.index(record["source"]),
                                      -record["boundary_original"], record["index"]))

    summary = {}
    for source in SOURCES:
        group = [record for record in records if record["source"] == source]
        good = [record for record in group if record["status"] == "completed"]
        summary[source] = {
            "eligible": 10,
            "processed": len(group),
            "valid": len(good),
            "geometry_failed": sum(record["status"] == "geometry_failed" for record in group),
            "physical_failed": sum(record["status"] == "physical_failed" for record in group),
            "mean_original": mean(record["boundary_original"] for record in good) if good else None,
            "mean_edited": mean(record["boundary_edited"] for record in good) if good else None,
            "mean_reduction": mean(record["reduction"] for record in good) if good else None,
            "lowered": sum(record["reduction"] > 0 for record in good),
            "reduced_ge_0_15": sum(record["reduction"] >= 0.15 for record in good),
            "final_negative": sum(record["boundary_edited"] < 0 for record in good),
            "mean_box_reduction": mean(record["box_reduction"] for record in good) if good else None,
        }

    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_network.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
