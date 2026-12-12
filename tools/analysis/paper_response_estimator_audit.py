#!/usr/bin/env python3
"""Post-fit, development-only audit of physical response estimator choices."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("LSS_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
RESULTS = ROOT / "notebooks/results"
OUT = RESULTS / "paper_response_estimator_audit_v1"
INITIAL = RESULTS / "one_traj_motion_origin_200_v1"
THERMAL = RESULTS / "mixed200_max2k_thermal3_v1/analysis"
DIRECTION = RESULTS / "ae40_matched_inter_direction_expand30_v1"
DOSE = RESULTS / "ae40_matched_inter_dose_v1"
SOURCES = ("node_low", "stiffness_low")
ARMS = ("frame0_only", "short", "full", "random_init")
SEEDS = (123, 456, 786)
FROZEN_RUN_SHA = "01a9f0eb97c93f98d0cc50a0005a4becf46645d3e2f7fedc04febde4eee23f6a"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, sort_keys=True, indent=2, allow_nan=False) + "\n")


def safe(value):
    value = float(value)
    return value if math.isfinite(value) else None


def score(truth, pred) -> dict:
    a, b = np.asarray(truth, float), np.asarray(pred, float)
    valid = np.isfinite(a) & np.isfinite(b)
    n = int(valid.sum())
    if n < 2:
        return {"valid": n, "total": len(a), "r2": None, "mae": None}
    aa, bb = a[valid], b[valid]
    sst = float(np.square(aa - aa.mean()).sum())
    return {"valid": n, "total": len(a),
            "r2": safe(1 - np.square(aa - bb).sum() / sst) if sst > 0 else None,
            "mae": safe(np.abs(aa - bb).mean())}


def ols_ratio(curve: np.ndarray, start: int, stop: int, min_axial_span: float = .001) -> tuple[float, int]:
    values = np.asarray(curve, float)[start:stop + 1]
    time = np.arange(start, stop + 1, dtype=float)
    valid = np.isfinite(values).all(axis=1)
    count = int(valid.sum())
    if count < 8:
        return math.nan, count
    design = np.column_stack([np.ones(count), time[valid]])
    slope_x, slope_y = np.linalg.lstsq(design, values[valid], rcond=None)[0][1]
    span = slope_x * (time[valid].max() - time[valid].min())
    return (float(-slope_y / slope_x), count) if abs(span) >= min_axial_span and abs(slope_x) > 1e-12 else (math.nan, count)


def directional_endpoint(curve: np.ndarray, endpoint: int) -> float:
    ex, ey = np.asarray(curve, float)[endpoint]
    return float(-ey / ex) if np.isfinite([ex, ey]).all() and abs(ex) >= .001 else math.nan


def legacy_folded_endpoint(curve: pd.DataFrame, endpoint: int) -> float:
    row = curve.loc[curve.frame.eq(endpoint)].iloc[0]
    first = curve.loc[curve.frame.eq(0)].iloc[0]
    dw = float(row.boundary_width - first.boundary_width)
    dh = float(row.boundary_height - first.boundary_height)
    r1, r2 = -dh / (dw + 1e-9), -dw / (dh + 1e-9)
    return float(r1 if abs(r1) < abs(r2) else r2)


def thermal_audit() -> dict:
    curves_path = THERMAL / "mean_strain_curves.npz"
    existing_path = THERMAL / "per_network_ensemble.csv"
    existing = pd.read_csv(existing_path)
    rows = []
    with np.load(curves_path) as curves:
        for source in ("node_mixed", "stiffness_mixed"):
            for mode in ("ae_reconstruction", "attention_s123", "attention_s456"):
                for network in range(60, 100):
                    truth = curves[f"{source}_{network}_{mode}_truth"]
                    pred = curves[f"{source}_{network}_{mode}_prediction"]
                    true_fit, true_count = ols_ratio(truth, 0, 200)
                    pred_fit, pred_count = ols_ratio(pred, 0, 200)
                    original = existing.loc[existing.source.eq(source) & existing["mode"].eq(mode)
                                            & existing.trajectory_id.eq(network) & existing.horizon.eq(200)]
                    if len(original) != 1:
                        raise RuntimeError("Missing thermal reference row")
                    original = original.iloc[0]
                    for value, saved in ((true_fit, original.true_p_ratio), (pred_fit, original.pred_p_ratio)):
                        if np.isfinite(value) != np.isfinite(saved) or np.isfinite(value) and abs(value - saved) > 1e-8:
                            raise RuntimeError(f"Thermal primary OLS parity failed {source} {mode} {network}")
                    rows.append({"source": source, "mode": mode, "network_id": network,
                                 "ols_truth": safe(true_fit), "ols_prediction": safe(pred_fit),
                                 "directional_endpoint_truth": safe(directional_endpoint(truth, 200)),
                                 "directional_endpoint_prediction": safe(directional_endpoint(pred, 200)),
                                 "ols_truth_finite_frames": true_count, "ols_prediction_finite_frames": pred_count})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "thermal_per_network.csv", index=False)
    summary = []
    for (source, mode), group in frame.groupby(["source", "mode"], sort=True):
        for estimator, a, b in (("ols_0_200", "ols_truth", "ols_prediction"),
                                ("directional_endpoint_200", "directional_endpoint_truth", "directional_endpoint_prediction")):
            summary.append({"source": source, "mode": mode, "estimator": estimator,
                            **score(group[a], group[b]),
                            "true_valid": int(group[a].notna().sum()), "pred_valid": int(group[b].notna().sum())})
    return {"rows": summary, "inputs_sha256": {str(curves_path.relative_to(ROOT)): digest(curves_path),
            str(existing_path.relative_to(ROOT)): digest(existing_path)},
            "folded_endpoint_status": "Not exactly recoverable: averaged fractional strain curves omit frame0 physical boundary spans needed for legacy raw-width/height reciprocal."}


def physical_curve(path: Path) -> tuple[pd.DataFrame, float, float, float, float]:
    curve = pd.read_csv(path)
    if list(curve.frame) != list(range(51)):
        raise RuntimeError(f"Unexpected saved frames in {path}")
    strain = curve[["boundary_epsilon_x", "boundary_epsilon_y"]].to_numpy(float)
    fitted, _ = ols_ratio(strain, 10, 50, min_axial_span=0.0)
    guarded, _ = ols_ratio(strain, 10, 50)
    directional = directional_endpoint(strain, 50)
    folded = legacy_folded_endpoint(curve, 50)
    return curve, fitted, guarded, directional, folded


def engineering_audit(base: Path, table: str, kind_column: str) -> dict:
    reference = pd.read_csv(base / table)
    prior = {}
    if base == DOSE:
        for prior_base in (RESULTS / "ae40_matched_inter_direction_v1", DIRECTION):
            prior_table = pd.read_csv(prior_base / "physical_effects.csv")
            for old in prior_table.itertuples(index=False):
                prior[int(old.trajectory_id), str(old.kind), int(old.trial), int(old.polarity)] = prior_base / "runs" / old.design_id / "curve_0_50.csv"
    rows = []
    if base == DIRECTION:
        for network in range(90, 120):
            path = base / "runs" / f"node_low_{network:05d}_000/curve_0_50.csv"
            if not path.exists():
                raise RuntimeError(f"Missing direction baseline curve: {path}")
            _, fitted, guarded, directional, folded = physical_curve(path)
            original = reference.loc[reference.trajectory_id.eq(network), "baseline_p_boundary_fit_10_50"]
            if len(original) != 22 or abs(fitted - float(original.iloc[0])) > 1e-8:
                raise RuntimeError(f"Direction baseline OLS parity failed: {path}")
            rows.append({"condition_id": f"node_low_{network:05d}_000", "network_id": network,
                         "kind": "baseline", "valid": True, "ols_10_50_historical": safe(fitted),
                         "ols_10_50_guarded": safe(guarded),
                         "directional_endpoint_50": safe(directional),
                         "legacy_folded_endpoint_50": safe(folded), "polarity": 0, "dose": None})
    for item in reference.itertuples(index=False):
        identity = item.design_id if base == DIRECTION else item.condition_id
        if not bool(item.valid):
            rows.append({"condition_id": identity, "network_id": int(item.trajectory_id),
                         "kind": getattr(item, kind_column), "valid": False,
                         "ols_10_50_historical": None, "ols_10_50_guarded": None,
                         "directional_endpoint_50": None, "legacy_folded_endpoint_50": None,
                         "polarity": int(item.polarity),
                         "dose": float(item.dose) if base == DOSE else None})
            continue
        path = base / "runs" / identity / "curve_0_50.csv"
        if base == DOSE and not path.exists():
            network = int(item.trajectory_id)
            if item.kind == "baseline":
                old_base = RESULTS / ("ae40_matched_inter_direction_v1" if network < 90 else "ae40_matched_inter_direction_expand30_v1")
                path = old_base / "runs" / f"node_low_{network:05d}_000/curve_0_50.csv"
            elif float(item.dose) == 1.0:
                path = prior[network, str(item.kind), int(item.trial), int(item.polarity)]
        if not path.exists():
            raise RuntimeError(f"Missing original physical curve: {path}")
        _, fitted, guarded, directional, folded = physical_curve(path)
        original = float(item.p_boundary_fit_10_50)
        if not math.isfinite(fitted) or abs(fitted - original) > 1e-8:
            raise RuntimeError(f"Engineering OLS parity failed: {path} ({fitted}, {original})")
        rows.append({"condition_id": identity, "network_id": int(item.trajectory_id),
                     "kind": getattr(item, kind_column), "valid": True,
                     "ols_10_50_historical": safe(fitted), "ols_10_50_guarded": safe(guarded),
                     "directional_endpoint_50": safe(directional),
                     "legacy_folded_endpoint_50": safe(folded),
                     "polarity": int(item.polarity),
                     "dose": float(item.dose) if base == DOSE else None})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / ("dose_per_condition.csv" if base == DOSE else "direction_per_condition.csv"), index=False)
    summary = []
    for estimator in ("ols_10_50_historical", "ols_10_50_guarded",
                      "directional_endpoint_50", "legacy_folded_endpoint_50"):
        scored = frame.copy()
        baseline = scored.loc[scored.kind.eq("baseline")].set_index("network_id")[estimator]
        scored["delta"] = scored[estimator] - scored.network_id.map(baseline)
        comparisons = [(dose, -1) for dose in (1.0, 2.0, 10.0)] if base == DOSE else [(None, 1), (None, -1)]
        for dose, polarity in comparisons:
            group = scored.loc[scored.kind.eq("top") & scored.polarity.eq(polarity)]
            if dose is not None:
                group = group.loc[group.dose.eq(dose)]
            valid = group.delta.notna()
            summary.append({"study": "dose" if base == DOSE else "direction",
                            "dose": dose, "polarity": polarity, "estimator": estimator,
                            "valid": int(valid.sum()), "total": len(group),
                            "intended_sign_success": int((polarity * group.loc[valid, "delta"] > 0).sum()),
                            "median_delta": safe(group.loc[valid, "delta"].median()) if valid.any() else None})
    return {"rows": summary, "input_sha256": digest(base / table),
            "input_table": str((base / table).relative_to(ROOT))}


def frozen_runner():
    path = INITIAL / "source_snapshot/code_v1/run.py"
    if digest(path) != FROZEN_RUN_SHA:
        raise RuntimeError("Frozen matched runner changed")
    spec = importlib.util.spec_from_file_location("paper_estimator_frozen_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def initial_audit() -> dict:
    import gc
    from graph_utils import directional_side_indices_from_box

    run = frozen_runner()
    manifest = run.manifest_checked()
    evaluator, sources = run.load_evaluator()
    saved_path = INITIAL / "evaluation/initial_rows.csv"
    saved = pd.read_csv(saved_path)
    original_summary = json.loads((INITIAL / "evaluation/summary.json").read_text())
    labels = []
    for source in SOURCES:  # Load only one 500-frame source cache at a time.
        simulations = run.load_split(manifest, list(range(40, 120)), "val", (source,))
        for sim in simulations:
            if len(sim) != 500:
                raise RuntimeError(f"Expected 500 saved frames for {source} ID{sim[0].source_sim_id}")
            network = int(sim[0].source_sim_id)
            reference, _ = evaluator.pref(sim[0])
            sides = directional_side_indices_from_box(reference, quantile=.1)
            xy0 = reference.x[:, :2].detach().cpu().double().numpy()
            w0 = float(xy0[sides["right"], 0].mean() - xy0[sides["left"], 0].mean())
            h0 = float(xy0[sides["top"], 1].mean() - xy0[sides["bottom"], 1].mean())
            if not np.isfinite([w0, h0]).all() or w0 <= 0 or h0 <= 0:
                raise RuntimeError(f"Invalid physical frame0 spans for {source} ID{network}")
            half = sim[0].reference_box_half_extent.detach().cpu().double().numpy()[:2]
            center = sim[0].reference_box_center.detach().cpu().double().numpy()[:2]
            curve = np.empty((500, 2), dtype=float)
            for frame, graph in enumerate(sim):
                xy = graph.x[:, :2].detach().cpu().double().numpy()
                width = float((xy[sides["right"], 0] * half[0] + center[0]).mean()
                              - (xy[sides["left"], 0] * half[0] + center[0]).mean())
                height = float((xy[sides["top"], 1] * half[1] + center[1]).mean()
                               - (xy[sides["bottom"], 1] * half[1] + center[1]).mean())
                curve[frame] = ((width - w0) / w0, (height - h0) / h0)
            # Preserve exact original reference means at frame0, whose float32 inverse can differ slightly.
            curve[0] = 0.0
            old = float(evaluator.pratio(reference, evaluator.physical(sim[499], sim[0]), sides))
            stated = saved.loc[saved.source.eq(source) & saved.network_id.eq(network), "final_endpoint_p_ratio"]
            if len(stated) != 12 or np.max(np.abs(stated.to_numpy(float) - old)) > 1e-8:
                raise RuntimeError(f"Historical endpoint parity failed: {source} ID{network}")
            fitted, count = ols_ratio(curve, 0, 499)
            directional = directional_endpoint(curve, 499)
            labels.append({"source": source, "network_id": network,
                           "legacy_folded_endpoint_499": old,
                           "directional_endpoint_499": safe(directional),
                           "directional_ols_0_499": safe(fitted),
                           "finite_ols_frames": count})
        del simulations
        gc.collect()
    labels_frame = pd.DataFrame(labels)
    labels_frame.to_csv(OUT / "initial_labels.csv", index=False)
    merged = saved.merge(labels_frame, on=["source", "network_id"], validate="many_to_one")
    results = []
    for source in SOURCES:
        for arm in ARMS:
            for seed in SEEDS:
                group = merged.loc[merged.source.eq(source) & merged.arm.eq(arm) & merged.seed.eq(seed)]
                fit = group.loc[group.network_id.between(40, 59)].sort_values("network_id")
                evaluation = group.loc[group.network_id.between(80, 119)].sort_values("network_id")
                if len(fit) != 20 or len(evaluation) != 40:
                    raise RuntimeError("Initial readout cohort mismatch")
                for target in ("legacy_folded_endpoint_499", "directional_endpoint_499", "directional_ols_0_499"):
                    valid_fit = fit[target].notna() & np.isfinite(fit[["z0", "z1"]]).all(axis=1)
                    xfit = np.column_stack((fit.loc[valid_fit, ["z0", "z1"]].to_numpy(float), np.ones(int(valid_fit.sum()))))
                    if int(valid_fit.sum()) < 3:
                        prediction = np.full(40, np.nan)
                    else:
                        coefficients = np.linalg.lstsq(xfit, fit.loc[valid_fit, target].to_numpy(float), rcond=None)[0]
                        xeval = np.column_stack((evaluation[["z0", "z1"]].to_numpy(float), np.ones(40)))
                        prediction = xeval @ coefficients
                    stat = score(evaluation[target], prediction)
                    if target == "legacy_folded_endpoint_499":
                        original = next(row for row in original_summary["response_calibrated_readout_by_seed"]
                                        if row["source"] == source and row["arm"] == arm and row["seed"] == seed)
                        if stat["valid"] != original["valid"] or stat["total"] != original["total"] or \
                                stat["r2"] is None or abs(stat["r2"] - original["r2"]) > 1e-8 or \
                                stat["mae"] is None or abs(stat["mae"] - original["mae"]) > 1e-8:
                            raise RuntimeError(f"Legacy readout score parity failed {source} {arm} seed{seed}")
                    results.append({"source": source, "arm": arm, "seed": seed, "estimator": target,
                                    "calibration_valid": int(valid_fit.sum()), "calibration_total": 20,
                                    "evaluation_true_valid": int(evaluation[target].notna().sum()), **stat})
    results_frame = pd.DataFrame(results)
    results_frame.to_csv(OUT / "initial_readout_scores.csv", index=False)
    return {"rows": results, "input_sha256": {str(saved_path.relative_to(ROOT)): digest(saved_path),
            str((INITIAL / "source_snapshot/code_v1/run.py").relative_to(ROOT)): FROZEN_RUN_SHA,
            str(run.MANIFEST_PATH.relative_to(ROOT)): digest(run.MANIFEST_PATH)},
            "frozen_evaluator_sources": sources,
            "primary_estimator": "separate-intercept OLS of fixed-frame0 physical q=.1 boundary fractional strains on frames0..499; >=8 finite frames, |slope_x*span|>=.001, p=-slope_y/slope_x",
            "legacy_estimator": "min-absolute reciprocal of raw boundary width/height differences with denominator +1e-9"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("small", "initial"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "small":
        result = {"thermal": thermal_audit(),
                  "direction": engineering_audit(DIRECTION, "physical_effects.csv", "kind"),
                  "dose": engineering_audit(DOSE, "dose_effects.csv", "kind")}
        write_json(OUT / "small_summary.json", result)
    else:
        result = initial_audit()
        write_json(OUT / "initial_summary.json", result)
        write_json(OUT / "initial_completion.json", {
            "status": "completed", "job_id": os.environ.get("PBS_JOBID"),
            "analysis_script_sha256": digest(Path(__file__)),
            "protocol_sha256": digest(OUT / "protocol.json"),
            "input_initial_rows_sha256": digest(INITIAL / "evaluation/initial_rows.csv"),
            "initial_labels_sha256": digest(OUT / "initial_labels.csv"),
            "initial_readout_scores_sha256": digest(OUT / "initial_readout_scores.csv"),
            "initial_summary_sha256": digest(OUT / "initial_summary.json"),
            "response_used_for_training_or_checkpoint": False,
            "reserved_final_test_used": False})
    print(json.dumps({"stage": args.stage, "output": str(OUT), "status": "completed"}), flush=True)


if __name__ == "__main__":
    main()
