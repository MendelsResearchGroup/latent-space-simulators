"""Aggregate sealed position-edit verification rows by experimental condition."""

from collections import defaultdict
from statistics import mean, median, stdev


_GROUP_KEYS = ("source", "method", "percent", "rate", "steps")
_FAILURES = ("geometry_failed", "physical_failed")


def summarize(rows: list[dict]) -> list[dict]:
    """Summarize cumulative verification rows, including unsuccessful designs.

    A pair compares the same source/network/edit budget with the global method.
    Only pairs with valid physical results on both sides contribute. Undefined
    means, medians, and sample SDs are ``None``.
    """
    groups = defaultdict(list)
    by_network = {}
    for row in rows:
        group = tuple(row[key] for key in _GROUP_KEYS)
        network = (group, row["index"])
        if network in by_network:
            raise ValueError(f"duplicate network in condition: {network!r}")
        if row["status"] not in (*_FAILURES, "completed"):
            raise ValueError(f"unknown status: {row['status']!r}")
        if row["valid"] and (
            row["boundary_original"] is None
            or row["boundary_edited"] is None
            or row["box_delta"] is None
        ):
            raise ValueError(f"missing measurement for valid network: {network!r}")
        groups[group].append(row)
        by_network[network] = row

    def reduction(row):
        return row["boundary_original"] - row["boundary_edited"]

    summary = []
    for group in sorted(groups):
        members = groups[group]
        valid = [row for row in members if row["valid"]]
        reductions = [reduction(row) for row in valid]
        box_reductions = [-row["box_delta"] for row in valid]
        pairs = []
        if group[1] != "global":
            global_group = (group[0], "global", *group[2:])
            for row in valid:
                baseline = by_network.get((global_group, row["index"]))
                if baseline is not None and baseline["valid"]:
                    pairs.append(reduction(row) - reduction(baseline))

        summary.append({
            **dict(zip(_GROUP_KEYS, group)),
            "planned": len(members),
            "valid": len(valid),
            "geometry_failed": sum(row["status"] == "geometry_failed" for row in members),
            "physical_failed": sum(row["status"] == "physical_failed" for row in members),
            "lowered": sum(value > 0 for value in reductions),
            "crossed_positive_to_negative": sum(
                row["boundary_original"] > 0 and row["boundary_edited"] < 0
                for row in valid
            ),
            "reduced_ge_0_15": sum(value >= 0.15 for value in reductions),
            "mean_reduction": mean(reductions) if reductions else None,
            "median_reduction": median(reductions) if reductions else None,
            "sd_reduction": stdev(reductions) if len(reductions) > 1 else None,
            "mean_box_reduction": mean(box_reductions) if box_reductions else None,
            "paired_valid": len(pairs),
            "mean_paired_extra_reduction": mean(pairs) if pairs else None,
            "paired_outperformed_global": sum(value > 0 for value in pairs),
        })
    return summary
