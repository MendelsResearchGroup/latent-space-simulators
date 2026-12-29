"""Read-only paired summary of frozen trained and untrained ensemble designs.

Call collect() after p0..p5 complete, or collect_p0() to inspect the completed
historical pair. Neither function writes files or selects designs.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "notebooks/results/lens_repeat_v1"
ENGINEERING = BASE / "engineering"
ARCHIVE = ROOT / "notebooks/results/lens_ae1_ensemble_v1"
FAMILIES = ("node_low", "stiffness_low")
ARMS = ("trained", "untrained")
PAIRS = tuple(f"p{i}" for i in range(6))
FIELDS = ("box_reduction", "boundary_reduction", "accepted_steps",
          "displacement_rms_normalized", "distance_fraction", "cosine",
          "top_overlap", "acute_fraction")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path: Path, expected: str):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Hash mismatch for {path}: {actual} != {expected}")
    return actual


def read(path: Path):
    return json.loads(path.read_text())


def close(actual, expected, label):
    if not np.isfinite(actual) or abs(actual - expected) > 1e-10:
        raise ValueError(f"{label} changed: {actual} != {expected}")


def mean_spring_length(path: Path) -> float:
    lines = path.read_text().splitlines()
    sizes = {part[1]: int(part[0]) for line in lines[:10]
             if len(part := line.split()) == 2 and part[1] in ("atoms", "bonds")}
    n, m = sizes["atoms"], sizes["bonds"]

    def table(section, count):
        start = next(i for i, line in enumerate(lines) if line.startswith(section + " #")) + 2
        data = np.array([list(map(float, line.split())) for line in lines[start:start + count]])
        if len(data) != count:
            raise ValueError(f"Incomplete {section}: {path}")
        return data[np.argsort(data[:, 0])]

    x = table("Atoms", n)[:, 4:6]
    ij = table("Bonds", m)[:, 2:4].astype(int) - 1
    box = np.array([float(line.split()[1]) - float(line.split()[0]) for line in lines
                    if "xlo xhi" in line or "ylo yhi" in line])
    if box.shape != (2,) or np.any(box <= 0):
        raise ValueError(f"Invalid periodic cell: {path}")
    delta = x[ij[:, 1]] - x[ij[:, 0]]
    delta -= box * np.rint(delta / box)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths <= 0):
        raise ValueError(f"Nonpositive spring length: {path}")
    return float(lengths.mean())


def root_inputs():
    protocol_path = BASE / "protocol.json"
    protocol_sha = checked(protocol_path, read(BASE / "lock.json")["sha256"])
    protocol = read(protocol_path)
    if protocol["engineering"]["pairs"] != list(PAIRS):
        raise ValueError("Unexpected pair protocol")
    if protocol["uncertainty"]["seed"] != 20261230 or protocol["uncertainty"]["draws"] != 10000:
        raise ValueError("Unexpected frozen bootstrap recipe")
    archive_plan = ARCHIVE / "plan.json"
    checked(archive_plan, protocol["engineering"]["source_plan_sha256"])
    archive = read(archive_plan)
    originals = archive["originals"]
    if len(originals) != 71 or len({(r["source"], r["index"]) for r in originals}) != 71:
        raise ValueError("Expected 71 distinct archived originals")
    for family in FAMILIES:
        ids = sorted(r["index"] for r in originals if r["source"] == family)
        if ids != protocol["engineering"]["originals"][family]:
            raise ValueError(f"Original IDs differ from protocol: {family}")
    return protocol, protocol_sha, originals


def arm_results(pair, arm, protocol_sha, originals):
    folder = ENGINEERING / pair / arm
    plan_path = folder / "plan.json"
    plan_sha = checked(plan_path, read(folder / "lock.json")["sha256"])
    plan = read(plan_path)
    if (plan["pair"] != pair or plan["arm"] != arm
            or plan["protocol_sha256"] != protocol_sha or plan["originals"] != originals):
        raise ValueError(f"Arm plan identity changed: {folder}")
    if plan["source_plan_sha256"] != digest(ARCHIVE / "plan.json"):
        raise ValueError(f"Arm references another source plan: {folder}")
    completed = read(folder / "completed.json")
    checked(plan_path, completed["plan"])
    checked(folder / "results.json", completed["results"])
    results = read(folder / "results.json")
    if completed["total"] != 71 or len(results) != 71 or completed["valid"] != sum(bool(r["valid"]) for r in results):
        raise ValueError(f"Incomplete or inconsistent results: {folder}")
    identities = [(r["source"], r["index"]) for r in results]
    if len(set(identities)) != 71 or set(identities) != {(r["source"], r["index"]) for r in originals}:
        raise ValueError(f"Duplicate or missing results: {folder}")
    if pair == "p0" and arm == "trained":
        checked(ARCHIVE / "results.json", completed["archive"])
        checked(ARCHIVE / "results.json", plan["archived_results_sha256"])
    return folder, plan_sha, {identity: row for identity, row in zip(identities, results)}


def one_row(pair, arm, original, result, folder, plan_sha, spring_length):
    family, index = original["source"], int(original["index"])
    case = f"{family}_{index:05d}"
    case_folder = (ARCHIVE if pair == "p0" and arm == "trained" else folder) / case
    result_path = case_folder / "result.json"
    if pair == "p0" and arm == "trained":
        checked(result_path, result["archive_sha256"])
        if str(result_path) != result["archive"]:
            raise ValueError(f"Archived result path changed: {case}")
        archived = dict(result)
        archived.pop("archive")
        archived.pop("archive_sha256")
        if archived != read(result_path):
            raise ValueError(f"Archived result contents changed: {case}")
    else:
        checked(result_path, read(case_folder / "result.lock.json")["sha256"])
        if read(case_folder / "result.lock.json")["plan"] != plan_sha or read(result_path) != result:
            raise ValueError(f"Case result seal changed: {case_folder}")
    if (result["case"] != case or result["source"] != family or result["index"] != index
            or result["network_sha256"] != original["network_sha256"]):
        raise ValueError(f"Case identity changed: {case_folder}")
    close(result["box_original"], original["box_original"], "box original")
    close(result["boundary_original"], original["boundary_original"], "boundary original")
    source = Path(original["folder"])
    checked(source / "network.lmp", original["network_sha256"])
    checked(source / "baseline.json", original["baseline_sha256"])
    row = {
        "pair": pair, "arm": arm, "source": family, "index": index, "case": case,
        "high": bool(original["high"]), "valid": bool(result["valid"]),
        "failure": result.get("error", "") if not result["valid"] else "",
        "stage": result["stage"], "original_network_sha256": original["network_sha256"],
        "result_sha256": digest(result_path), "plan_sha256": plan_sha,
        "box_original": float(result["box_original"]),
        "boundary_original": float(result["boundary_original"]),
        "box_edited": "", "boundary_edited": "", "box_reduction": "",
        "boundary_reduction": "", "lower": False, "sign_reversal": False,
        "converted_positive": False, "accepted_steps": "",
        "displacement_rms_normalized": "", "distance_fraction": "",
        "cosine": "", "top_overlap": "", "acute_fraction": "", "all_descent": "",
        "freeze_sha256": "", "response_sha256": "",
    }
    if "agreement" in result:
        agreement = result["agreement"]
        row.update(cosine=float(agreement["cosine"]),
                   top_overlap=float(agreement["top_overlap"]),
                   acute_fraction=float(agreement["acute_fraction"]),
                   all_descent=bool(agreement["all_descent"]))
    if (case_folder / "seal.json").exists():
        freeze_path = case_folder / "freeze.json"
        freeze_sha = checked(freeze_path, read(case_folder / "seal.json")["sha256"])
        freeze = read(freeze_path)
        expected_plan = digest(ARCHIVE / "plan.json") if pair == "p0" and arm == "trained" else plan_sha
        verification = freeze["verification"]
        if (freeze["plan"] != expected_plan or freeze["case"] != case
                or verification["source_network_sha256"] != original["network_sha256"]):
            raise ValueError(f"Frozen design identity changed: {case_folder}")
        for name, expected in (("network.lmp", verification["network_sha256"]),
                               ("in.compression", verification["script_sha256"])):
            path = case_folder / "edited" / name
            if result["valid"] or path.exists():
                checked(path, expected)
        if result.get("seal") and result["seal"] != freeze_sha:
            raise ValueError(f"Result references another freeze: {case_folder}")
        if result["valid"] and result.get("seal") != freeze_sha:
            raise ValueError(f"Valid result lacks matching seal: {case_folder}")
        move = np.asarray(freeze["continuous_move"], dtype=float)
        if (move.ndim != 2 or move.shape[1] != 2 or len(move) != len(verification["atoms"])
                or not np.isfinite(move).all()):
            raise ValueError(f"Invalid continuous displacement: {case_folder}")
        row["displacement_rms_normalized"] = float(np.sqrt(np.mean(np.sum(move * move, axis=1))) / spring_length)
        row["freeze_sha256"] = freeze_sha
        optimization_path = case_folder / "optimization.json"
        if result["valid"] or optimization_path.exists():
            checked(optimization_path, freeze["optimization"])
            optimization = read(optimization_path)
            row["accepted_steps"] = int(optimization["accepted_steps"])
            if "score" in result:
                close(optimization["final_score"], result["score"], "frozen score")
                if result["score"] < 0:
                    raise ValueError(f"Negative normalized squared score: {case_folder}")
                row["distance_fraction"] = float(np.sqrt(result["score"]))
    response_path = case_folder / "edited/response.json"
    if not result["valid"] and response_path.exists() and result.get("response_sha256"):
        row["response_sha256"] = checked(response_path, result["response_sha256"])
    if result["valid"]:
        if not row["freeze_sha256"]:
            raise ValueError(f"Valid result lacks sealed design: {case_folder}")
        row["response_sha256"] = checked(response_path, result["response_sha256"])
        response = read(response_path)
        if not response["valid"] or response["geometry_frames_checked"] != 51 or response["box_fit_valid_frames"] != 41:
            raise ValueError(f"Invalid physical verification: {case_folder}")
        for measure in ("box", "boundary"):
            edited = float(response[f"p_{measure}_fit_10_50"])
            close(edited, result[f"{measure}_edited"], f"{measure} edited")
            close(row[f"{measure}_original"] - edited, result[f"{measure}_reduction"], f"{measure} reduction")
            row[f"{measure}_edited"] = edited
            row[f"{measure}_reduction"] = row[f"{measure}_original"] - edited
        row["lower"] = row["box_edited"] < row["box_original"]
        row["sign_reversal"] = (row["box_edited"] < 0) != (row["box_original"] < 0)
        row["converted_positive"] = row["box_original"] > 0 and row["box_edited"] < 0
    return row


def interval(values, seed, draws):
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.mean(array[rng.integers(0, len(array), size=(draws, len(array)))], axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def describe(rows, seed, draws):
    valid = [r for r in rows if r["valid"]]
    positive = [r for r in rows if r["box_original"] > 0]
    out = {
        "valid": len(valid), "total": len(rows),
        "failures": [{"index": r["index"], "error": r["failure"]} for r in rows if not r["valid"]],
        "lower": sum(r["lower"] for r in rows),
        "sign_reversals": sum(r["sign_reversal"] for r in rows),
        "positive_originals": len(positive),
        "converted_positive": sum(r["converted_positive"] for r in positive),
        "all_descent": sum(r["all_descent"] is True for r in rows),
    }
    for field in FIELDS:
        values = [r[field] for r in valid if r[field] != ""]
        out[field] = {"valid": len(values), "total": len(rows),
                      "mean": float(np.mean(values)) if values else None,
                      "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    return out


def pair_summary(rows, seed, draws):
    by_arm = {arm: describe([r for r in rows if r["arm"] == arm], seed, draws) for arm in ARMS}
    keyed = {(r["source"], r["index"], r["arm"]): r for r in rows}
    paired = []
    for family, index in sorted({(r["source"], r["index"]) for r in rows}):
        trained = keyed[family, index, "trained"]
        untrained = keyed[family, index, "untrained"]
        if trained["valid"] and untrained["valid"]:
            paired.append({"index": index,
                           "box_gain": untrained["box_edited"] - trained["box_edited"],
                           "boundary_gain": untrained["boundary_edited"] - trained["boundary_edited"]})
    total = len({r["index"] for r in rows})
    out = {"arms": by_arm, "complete_valid_pairs": len(paired), "total_originals": total}
    for field in ("box_gain", "boundary_gain"):
        values = [r[field] for r in paired]
        out[field] = {"mean": float(np.mean(values)) if values else None,
                      "sd_across_originals": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                      "bootstrap_95": interval(values, seed, draws)}
    return out


def fresh_summary(rows, seed, draws):
    by_original = defaultdict(list)
    for row in rows:
        by_original[row["source"], row["index"]].append(row)
    paired_original_means = {"box_gain": [], "boundary_gain": []}
    valid_pair_draws = 0
    consistent = {arm: {"lower": 0, "converted_positive": 0, "valid_all_five": 0,
                        "positive_originals": sum(r["arm"] == arm and r["pair"] == "p1" and r["box_original"] > 0
                                                  for r in rows)} for arm in ARMS}
    for (_, index), group in sorted(by_original.items()):
        keyed = {(r["pair"], r["arm"]): r for r in group}
        if len(keyed) != 10:
            raise ValueError(f"Missing fresh pair/arm for original {index}")
        complete = {"box_gain": [], "boundary_gain": []}
        for pair in PAIRS[1:]:
            trained, untrained = keyed[pair, "trained"], keyed[pair, "untrained"]
            if trained["valid"] and untrained["valid"]:
                valid_pair_draws += 1
                for measure in ("box", "boundary"):
                    complete[measure + "_gain"].append(untrained[measure + "_edited"] - trained[measure + "_edited"])
        if complete["box_gain"]:
            for measure in paired_original_means:
                paired_original_means[measure].append(float(np.mean(complete[measure])))
        for arm in ARMS:
            arm_rows = [keyed[pair, arm] for pair in PAIRS[1:]]
            if all(r["valid"] for r in arm_rows):
                consistent[arm]["valid_all_five"] += 1
                consistent[arm]["lower"] += all(r["lower"] for r in arm_rows)
                if arm_rows[0]["box_original"] > 0:
                    consistent[arm]["converted_positive"] += all(r["converted_positive"] for r in arm_rows)
    result = {
        "complete_paired_originals": len(paired_original_means["box_gain"]),
        "total_originals": len(by_original),
        "valid_pair_draws": valid_pair_draws,
        "total_pair_draws": len(by_original) * 5,
        "arms": {arm: {"valid": sum(r["arm"] == arm and r["valid"] for r in rows),
                       "total": sum(r["arm"] == arm for r in rows),
                       "lower": sum(r["arm"] == arm and r["lower"] for r in rows),
                       "sign_reversals": sum(r["arm"] == arm and r["sign_reversal"] for r in rows),
                       "converted_positive": sum(r["arm"] == arm and r["converted_positive"] for r in rows)}
                 for arm in ARMS},
        "consistent_across_p1_p5": consistent,
    }
    for measure, values in paired_original_means.items():
        result[measure] = {"mean": float(np.mean(values)) if values else None,
                           "sd_across_originals": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                           "bootstrap_95": interval(values, seed, draws)}
    return result


def _collect(pairs):
    protocol, protocol_sha, originals = root_inputs()
    originals_by_id = {(r["source"], r["index"]): r for r in originals}
    lengths = {}
    for identity, original in originals_by_id.items():
        lengths[identity] = mean_spring_length(Path(original["folder"]) / "network.lmp")
    rows = []
    for pair in pairs:
        for arm in ARMS:
            folder, plan_sha, results = arm_results(pair, arm, protocol_sha, originals)
            for identity, original in originals_by_id.items():
                rows.append(one_row(pair, arm, original, results[identity], folder, plan_sha, lengths[identity]))
    seed, draws = protocol["uncertainty"]["seed"], protocol["uncertainty"]["draws"]
    summary = {"protocol_sha256": protocol_sha, "bootstrap_seed": seed,
               "bootstrap_draws": draws, "pairs": {}, "fresh_p1_p5": {}}
    for family in FAMILIES:
        summary["pairs"][family] = {}
        for pair in pairs:
            subset = [r for r in rows if r["source"] == family and r["pair"] == pair]
            summary["pairs"][family][pair] = pair_summary(subset, seed, draws)
        if all(pair in pairs for pair in PAIRS[1:]):
            subset = [r for r in rows if r["source"] == family and r["pair"] in PAIRS[1:]]
            summary["fresh_p1_p5"][family] = fresh_summary(subset, seed, draws)
    return rows, summary


def collect():
    """Return all 852 case rows and frozen-protocol summaries after completion."""
    return _collect(PAIRS)


def collect_p0():
    """Return 142 p0 rows and summaries using the completed archived pair."""
    return _collect(("p0",))
