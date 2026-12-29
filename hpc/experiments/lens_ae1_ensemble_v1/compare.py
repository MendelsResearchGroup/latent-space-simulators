"""Pair one three-AE design per network with the frozen individual AE1 edits."""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from statistics import fmean


SEEDS = (123, 456, 1024)
SOURCES = ("node_low", "stiffness_low")
BOOTSTRAP_SEED = 20261228
BOOTSTRAP_DRAWS = 10_000
FIELDS = (
    "source", "index", "high", "case", "valid", "failure", "response_sha256",
    "box_original", "box_edited", "ensemble_reduction", "boundary_reduction",
    "AE1_123", "AE1_456", "AE1_1024",
    "single_123_reduction", "single_456_reduction", "single_1024_reduction",
    "single_mean_p",
    "single_mean_reduction", "single_all_three_lower",
    "single_all_three_positive_to_negative", "ensemble_lower",
    "ensemble_positive_to_negative", "ensemble_better_than_mean",
    "ensemble_better_than_all_three", "paired_extra_reduction",
    "cosine", "top_overlap", "top_chance", "min_cosine", "all_descent",
    "fraction_123", "fraction_456", "fraction_1024", "fractions_all_below_one",
)
MEAN_FIELDS = (
    "ensemble_reduction", "single_123_reduction", "single_456_reduction",
    "single_1024_reduction", "single_mean_reduction", "paired_extra_reduction",
)


def _finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {name}: {value!r}")
    return number


def _boolean(value, name):
    if isinstance(value, bool):
        return value
    if value in ("True", "False"):
        return value == "True"
    raise ValueError(f"Expected boolean {name}: {value!r}")


def _baseline(path: Path):
    matched = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["source"], int(row["index"])
            if key in matched or key[0] not in SOURCES:
                raise ValueError(f"Duplicate or unknown baseline network: {key!r}")
            matched[key] = {
                "high": _boolean(row["high"], "baseline high"),
                "original": _finite(row["original"], "baseline original"),
                "single": {
                    seed: _finite(row[f"AE1_{seed}"], f"AE1_{seed}")
                    for seed in SEEDS
                },
            }
    return matched


def _percentile(sorted_values, fraction):
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


def _paired_ci(pairs):
    """Resample complete networks, preserving each ensemble/single pairing."""
    if not pairs:
        return {name: None for name in MEAN_FIELDS}
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(pairs)
    draws = {name: [] for name in MEAN_FIELDS}
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = [pairs[rng.randrange(n)] for _ in range(n)]
        for name in MEAN_FIELDS:
            draws[name].append(fmean(row[name] for row in sampled))
    return {
        name: [_percentile(sorted(values), .025),
               _percentile(sorted(values), .975)]
        for name, values in draws.items()
    }


def _summarize(rows):
    valid = [row for row in rows if row["valid"]]
    means = {
        name: fmean(row[name] for row in valid) if valid else None
        for name in MEAN_FIELDS
    }
    agreement = [row for row in rows if row["cosine"] is not None]
    fractions = [row for row in rows if row["fractions_all_below_one"] is not None]
    return {
        "attempts": len(rows), "valid": len(valid),
        "positive_originals": sum(row["box_original"] > 0 for row in rows),
        "positive_valid": sum(row["box_original"] > 0 for row in valid),
        "ensemble_negative": sum(row["box_edited"] < 0 for row in valid),
        "failures": [row["case"] for row in rows if not row["valid"]],
        "means_on_valid_pairs": means,
        "paired_percentile_ci_95": _paired_ci(valid),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "ensemble_lower": sum(row["ensemble_lower"] for row in valid),
        "ensemble_positive_to_negative": sum(
            row["ensemble_positive_to_negative"] for row in valid
        ),
        "single": {
            str(seed): {
                "mean_reduction": means[f"single_{seed}_reduction"],
                "lower": sum(row[f"AE1_{seed}"] < row["box_original"] for row in valid),
                "positive_to_negative": sum(
                    row["box_original"] > 0 and row[f"AE1_{seed}"] < 0
                    for row in valid
                ),
            }
            for seed in SEEDS
        },
        "single_mean_lower": sum(
            row["single_mean_p"] < row["box_original"] for row in valid
        ),
        "single_mean_positive_to_negative": sum(
            row["box_original"] > 0 and row["single_mean_p"] < 0
            for row in valid
        ),
        "single_all_three_lower": sum(
            row["single_all_three_lower"] for row in rows
        ),
        "single_all_three_positive_to_negative": sum(
            row["single_all_three_positive_to_negative"] for row in rows
        ),
        "ensemble_better_than_mean": sum(
            row["ensemble_better_than_mean"] for row in valid
        ),
        "ensemble_better_than_all_three": sum(
            row["ensemble_better_than_all_three"] for row in valid
        ),
        "agreement_count": len(agreement),
        "agreement_mean": {
            name: fmean(row[name] for row in agreement) if agreement else None
            for name in ("cosine", "top_overlap", "top_chance", "min_cosine")
        },
        "all_descent": sum(row["all_descent"] for row in agreement),
        "fractions_count": len(fractions),
        "fractions_all_below_one": sum(
            row["fractions_all_below_one"] for row in fractions
        ),
        "mean_final_distance_fraction": {
            str(seed): fmean(row[f"fraction_{seed}"] for row in fractions)
            if fractions else None
            for seed in SEEDS
        },
    }


def collect(rows: list[dict], out: Path, baseline: Path) -> dict:
    """Write a paired network CSV and JSON summary; accept partial/failing runs.

    Means and paired CIs use only networks with a valid ensemble result. The
    all-three single-design intersections use every attempted network, including
    ensemble failures, because the frozen baseline is available for each one.
    """
    baseline_rows = _baseline(Path(baseline))
    seen = set()
    paired = []
    for row in rows:
        key = row["source"], int(row["index"])
        if key in seen or key not in baseline_rows:
            raise ValueError(f"Duplicate or unmatched ensemble network: {key!r}")
        seen.add(key)
        ref = baseline_rows[key]
        original = _finite(row["box_original"], "box_original")
        if not math.isclose(original, ref["original"], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Original box p differs from baseline: {key!r}")
        high = _boolean(row["high"], "high")
        if high != ref["high"]:
            raise ValueError(f"High-subset flag differs from baseline: {key!r}")
        valid = _boolean(row["valid"], "valid")
        if not isinstance(row["case"], str) or not row["case"]:
            raise ValueError(f"Missing case label: {key!r}")
        single = ref["single"]
        single_mean = fmean(single.values())
        entry = {
            "source": key[0], "index": key[1], "high": high,
            "case": row["case"], "valid": valid,
            "failure": row.get("failure", row.get("error")),
            "response_sha256": row.get("response_sha256"),
            "box_original": original, "box_edited": None,
            "ensemble_reduction": None, "boundary_reduction": None,
            "single_mean_p": single_mean,
            "single_mean_reduction": original - single_mean,
            "single_all_three_lower": all(p < original for p in single.values()),
            "single_all_three_positive_to_negative": (
                original > 0 and all(p < 0 for p in single.values())
            ),
            "ensemble_lower": False, "ensemble_positive_to_negative": False,
            "ensemble_better_than_mean": False,
            "ensemble_better_than_all_three": False,
            "paired_extra_reduction": None,
            "cosine": None, "top_overlap": None, "top_chance": None,
            "min_cosine": None, "all_descent": None,
            "fraction_123": None, "fraction_456": None,
            "fraction_1024": None, "fractions_all_below_one": None,
        }
        for seed, p in single.items():
            entry[f"AE1_{seed}"] = p
            entry[f"single_{seed}_reduction"] = original - p
        if valid:
            edited = _finite(row["box_edited"], "box_edited")
            entry.update(
                box_edited=edited,
                ensemble_reduction=original - edited,
                boundary_reduction=_finite(row["boundary_reduction"], "boundary_reduction"),
                ensemble_lower=edited < original,
                ensemble_positive_to_negative=original > 0 and edited < 0,
                ensemble_better_than_mean=edited < single_mean,
                ensemble_better_than_all_three=all(edited < p for p in single.values()),
                paired_extra_reduction=single_mean - edited,
            )
            if not entry["response_sha256"]:
                raise ValueError(f"Missing response hash: {key!r}")
        elif row.get("box_edited") is not None:
            raise ValueError(f"Invalid design has an edited box p: {key!r}")
        if "agreement" in row and row["agreement"] is not None:
            agreement = row["agreement"]
            for name in ("cosine", "top_overlap", "top_chance", "min_cosine"):
                entry[name] = _finite(agreement[name], name)
            entry["all_descent"] = _boolean(agreement["all_descent"], "all_descent")
        fractions = row.get("fractions")
        if fractions is None and row.get("agreement") is not None:
            fractions = row["agreement"].get("fractions")
        if fractions is not None:
            if len(fractions) != len(SEEDS):
                raise ValueError(f"Expected three distance fractions: {key!r}")
            for seed, value in zip(SEEDS, fractions):
                entry[f"fraction_{seed}"] = _finite(value, f"fraction_{seed}")
            entry["fractions_all_below_one"] = all(
                entry[f"fraction_{seed}"] < 1 for seed in SEEDS
            )
        paired.append(entry)

    paired.sort(key=lambda row: (SOURCES.index(row["source"]), row["index"]))
    summary = {
        "node_low": _summarize([r for r in paired if r["source"] == "node_low"]),
        "stiffness_low": _summarize([r for r in paired if r["source"] == "stiffness_low"]),
        "all": _summarize(paired),
        "high": {
            source: _summarize([
                r for r in paired if r["high"] and (source == "all" or r["source"] == source)
            ])
            for source in (*SOURCES, "all")
        },
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "networks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({name: row.get(name) for name in FIELDS} for row in paired)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
