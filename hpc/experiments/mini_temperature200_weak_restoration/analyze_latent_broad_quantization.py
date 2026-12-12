"""Post-hoc storage-precision audit of frozen broad/whitened physical results.

This does not alter the declared baseline replay validity or any physical input.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "notebooks/results/mini_temperature200_weak_restoration"
BROAD = PARENT / "latent_broad_followup"
WHITENED = PARENT / "latent_whitened_followup"
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
OUT = BROAD / "quantization_sensitivity.json"
METRIC = "p_boundary_fit_30_499"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def baseline_parity(index: int, cached_path: Path, replay_path: Path) -> dict:
    source = torch.load(cached_path, map_location="cpu", weights_only=False)[:500]
    if len(source) != 500:
        raise ValueError(f"Cached baseline frame count changed: {index}")
    cached_xy = np.stack([graph.x[:, :2].detach().cpu().numpy() for graph in source])
    cached_box = np.asarray([[graph.box.x1, graph.box.x2, graph.box.y1, graph.box.y2]
                             for graph in source], dtype=float)
    with np.load(replay_path) as replay:
        positions, boxes, steps = replay["positions"], replay["boxes"], replay["steps"]
    if cached_xy.dtype != np.float32 or cached_xy.shape != positions.shape or \
       cached_box.shape != boxes.shape or steps.tolist() != list(range(0, 100000, 200)):
        raise ValueError(f"Cached/physical baseline shape or cadence changed: {index}")
    if not np.isfinite(positions).all():
        raise ValueError(f"Nonfinite baseline replay positions: {index}")
    safe = np.where(positions != 0, np.abs(positions), 1.0)
    scale = 10.0 ** (5 - np.floor(np.log10(safe)))
    six_sig = (np.round(positions*scale)/scale).astype(np.float32)
    matches = six_sig == cached_xy
    if not np.all(matches):
        raise ValueError(f"Six-significant-digit cached parity failed: {index}")
    return dict(trajectory_id=index, cached_dtype=str(cached_xy.dtype), frames=500,
        positions_total=int(matches.size), positions_exact_six_sig=int(matches.sum()),
        max_coordinate_abs=float(np.max(np.abs(cached_xy))),
        raw_position_max_abs=float(np.max(np.abs(positions-cached_xy))),
        raw_box_bound_max_abs=float(np.max(np.abs(boxes-cached_box))),
        physical_replay_sha256=sha(replay_path), cached_trajectory_sha256=sha(cached_path))


def summarize(arm: str, rows: list[dict], draws: np.ndarray) -> dict:
    rows = sorted(rows, key=lambda row: row["trajectory_id"])
    effects = np.asarray([row["target_minus_random_mean"] for row in rows], dtype=float)
    targets = np.asarray([row["target_delta_p"] for row in rows], dtype=float)
    randoms = np.asarray([row["random_mean_delta_p"] for row in rows], dtype=float)
    boot = effects[draws].mean(axis=1)
    wins = int((effects > 0).sum())
    positive = int((targets > 0).sum())
    n = len(rows)
    return dict(arm=arm, aggregate_scope="posthoc_storage_precision_all_16",
        networks_valid=n, networks_total=16,
        mean_target_delta_p=float(targets.mean()), sd_target_delta_p=float(targets.std(ddof=1)),
        mean_random_delta_p=float(randoms.mean()), sd_random_mean_delta_p=float(randoms.std(ddof=1)),
        mean_target_minus_random_mean=float(effects.mean()),
        sd_target_minus_random_mean=float(effects.std(ddof=1)),
        bootstrap_seed=20261005, bootstrap_replicates=10000,
        bootstrap_ci95=[float(value) for value in np.percentile(boot, [2.5, 97.5])],
        wins_over_random_mean=wins, positive_physical_deltas=positive,
        exact_one_sided_sign_p=float(sum(math.comb(n, k) for k in range(wins, n+1))/2**n),
        network_results=rows)


def main() -> None:
    torch.set_num_threads(1)
    if OUT.exists():
        raise FileExistsError(f"Post-hoc sensitivity already exists: {OUT}")
    broad_protocol, broad_frozen, broad_summary = (read(BROAD/name) for name in
        ("protocol.json", "frozen_designs.json", "summary.json"))
    white_protocol, white_frozen, white_summary = (read(WHITENED/name) for name in
        ("protocol.json", "frozen_designs.json", "summary.json"))
    if white_protocol["broad_frozen_designs_sha256"] != sha(BROAD/"frozen_designs.json") or \
       white_summary["broad_summary_sha256"] != sha(BROAD/"summary.json") or \
       broad_frozen["protocol_sha256"] != sha(BROAD/"protocol.json") or \
       white_frozen["protocol_sha256"] != sha(WHITENED/"protocol.json"):
        raise ValueError("Frozen broad/whitened identity changed")
    if broad_summary["designs_valid"] != broad_summary["designs_total"] or \
       white_summary["new_designs_valid"] != white_summary["new_designs_total"]:
        raise ValueError("Physical designs not all valid")
    ids = [*broad_protocol["cohort_ids"], *broad_protocol["ancillary_ids"]]
    if len(ids) != 17 or white_protocol["cohort_ids"] != broad_protocol["cohort_ids"]:
        raise ValueError("Broad/whitened cohort changed")
    originals = {row["trajectory_id"]: row for row in broad_frozen["originals"]}
    broad_conditions = broad_frozen["conditions"]
    white_conditions = white_frozen["conditions"]
    broad_results = {row["design_id"]: read(BROAD/"runs"/row["design_id"]/"result.json")
                     for row in broad_frozen["designs"]}
    white_results = {row["design_id"]: read(WHITENED/"runs"/row["design_id"]/"result.json")
                     for row in white_frozen["designs"]}
    if any(not row["valid"] for row in [*broad_results.values(), *white_results.values()]):
        raise ValueError("A frozen physical design is invalid")
    records = read(DATA_MANIFEST)["datasets"]["stiffness_low"]["records"]
    parities, baselines = [], {}
    for index in ids:
        original = originals[index]
        cached = Path(original["original_trajectory_path"])
        if sha(cached) != original["original_trajectory_sha256"] or \
           records[index]["trajectory_sha256"] != sha(cached):
            raise ValueError(f"Original cached trajectory changed: {index}")
        condition = next(row for row in broad_conditions if row["trajectory_id"] == index
                         and row["arm"] == "baseline")
        did = condition["design_id"]
        replay = BROAD/"runs"/did/"trajectory_0_499.npz"
        parity = baseline_parity(index, cached, replay)
        declared = next(row for row in broad_summary["baseline_replay"] if row["trajectory_id"] == index)
        if not np.isclose(parity["raw_position_max_abs"], declared["position_max_abs"], rtol=0, atol=1e-12):
            raise ValueError(f"Official baseline error changed: {index}")
        parity["declared_1e_minus_5_baseline_valid"] = bool(declared["valid"])
        parities.append(parity)
        baselines[index] = float(broad_results[did][METRIC])
    rng = np.random.default_rng(20261005)
    draws = rng.integers(0, 16, size=(10000, 16))
    arms = [*broad_protocol["arms"], *white_protocol["arms"]]
    by_arm = {arm: [] for arm in arms}
    for index in broad_protocol["cohort_ids"]:
        base = baselines[index]
        controls = [row for row in broad_conditions if row["trajectory_id"] == index
                    and row["arm"] == "random"]
        if len(controls) != 20:
            raise ValueError(f"Random count changed: {index}")
        random_deltas = np.asarray([broad_results[row["design_id"]][METRIC]-base
                                    for row in controls], dtype=float)
        for arm in arms:
            condition = next(row for row in (white_conditions if arm in white_protocol["arms"]
                                             else broad_conditions)
                             if row["trajectory_id"] == index and row["arm"] == arm)
            origin = condition.get("origin", "broad")
            result = white_results[condition["design_id"]] if origin == "followup" else \
                     broad_results[condition["design_id"]]
            target = float(result[METRIC]-base)
            random_mean = float(random_deltas.mean())
            by_arm[arm].append(dict(trajectory_id=index, source="stiffness_low",
                target_origin=origin, target_design_id=condition["design_id"],
                baseline_p=base, target_p=float(result[METRIC]), target_delta_p=target,
                random_valid=20, random_total=20, random_mean_delta_p=random_mean,
                random_sd_delta_p=float(random_deltas.std(ddof=1)),
                random_median_delta_p=float(np.median(random_deltas)),
                random_deltas=[float(value) for value in random_deltas],
                target_minus_random_mean=target-random_mean,
                count_random_strictly_below=int((random_deltas < target).sum()),
                random_rank_tail_p=float((1+(random_deltas >= target).sum())/21)))
    summaries = [summarize(arm, by_arm[arm], draws) for arm in arms]
    ancillary = next(row for row in broad_conditions if row["trajectory_id"] == 92
                     and row["arm"] == "ancillary_all_weak")
    ancillary_result = broad_results[ancillary["design_id"]]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in (
        BROAD/"protocol.json", BROAD/"frozen_designs.json", BROAD/"source_manifest.json",
        BROAD/"run_batch.json", BROAD/"run_complete.json", BROAD/"physical_results.csv",
        BROAD/"baseline_replay.json", BROAD/"summary.json",
        WHITENED/"protocol.json", WHITENED/"frozen_designs.json", WHITENED/"source_manifest.json",
        WHITENED/"physical_results.csv", WHITENED/"summary.json", DATA_MANIFEST)}
    payload = dict(status="posthoc_storage_precision_sensitivity",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        analysis_script_sha256=sha(Path(__file__)), input_sha256=hashes,
        source="stiffness_low", metric=METRIC,
        interpretation="Cached source positions contain six significant decimal digits in float32. "
          "Exact storage-rounding parity rescues technical replay identity for four originals. "
          "The declared 1e-5 baseline rule and official results remain unchanged; this is a post-hoc sensitivity, not a new primary criterion.",
        declared_baseline_valid=sum(row["declared_1e_minus_5_baseline_valid"] for row in parities),
        declared_baseline_total=17, six_sig_baseline_exact_valid=17,
        six_sig_baseline_total=17, baseline_parity=parities,
        official_broad_conditions_valid=broad_summary["conditions_valid"],
        official_broad_conditions_total=broad_summary["conditions_total"],
        posthoc_broad_conditions_valid=402, posthoc_broad_conditions_total=402,
        official_whitened_conditions_valid=white_summary["conditions_valid"],
        official_whitened_conditions_total=white_summary["conditions_total"],
        posthoc_whitened_conditions_valid=white_summary["conditions_total"],
        posthoc_whitened_conditions_total=white_summary["conditions_total"],
        arm_summaries=summaries,
        ancillary=dict(trajectory_id=92, baseline_p=baselines[92],
            target_p=float(ancillary_result[METRIC]),
            target_delta_p=float(ancillary_result[METRIC]-baselines[92]),
            design_id=ancillary["design_id"]),
        hypothesis_policy="AE20 raw finite remains the sole declared broad primary. "
          "Whitened and other arms are secondary. This post-hoc analysis does not override declared validity.")
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(dict(path=str(OUT), sha256=sha(OUT),
        baselines_exact=payload["six_sig_baseline_exact_valid"],
        primary=next(row for row in summaries if row["arm"] == broad_protocol["primary_arm"])[
            "mean_target_minus_random_mean"]), indent=2))


if __name__ == "__main__":
    main()
