"""Figure 2: frozen AE40 early latent shapes versus fixed physical mixtures."""
from __future__ import annotations

import json
import math
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_jepa_lowt_v1 import core as C

OUT = C.OUT / "two_evaluation"
FRAMES = tuple(range(21))
ANGLES = np.linspace(-np.pi/2, np.pi/2, 721)


def normalized(values):
    finite = bool(np.isfinite(values).all())
    threshold = max(1e-10, .05*float(np.max(np.abs(values)))) if finite else math.nan
    valid = bool(finite and abs(float(values[-1])) > threshold)
    return (values/values[-1] if valid else np.full_like(values, np.nan)), valid, threshold


def bend(values):
    return values - np.linspace(0., 1., len(values))*values[-1]


def relative(pred, truth):
    denominator = float(np.linalg.norm(truth))
    return float(np.linalg.norm(pred-truth)/denominator) if denominator > 1e-14 else np.nan


def shape_metrics(pred, truth):
    p, pv, pt = normalized(pred)
    t, tv, tt = normalized(truth)
    valid = pv and tv
    return {"shape_valid": valid, "prediction_endpoint_threshold": pt,
            "target_endpoint_threshold": tt,
            "shape_rmse": float(np.sqrt(np.mean((p-t)**2))) if valid else np.nan,
            "bend_discrepancy": relative(bend(p), bend(t)) if valid else np.nan,
            "pearson_signed": float(np.corrcoef(pred, truth)[0, 1])
                if np.std(pred)>1e-14 and np.std(truth)>1e-14 else np.nan,
            "full_relative_l2": relative(pred, truth),
            "bend_relative_l2": relative(bend(pred), bend(truth))}


def _physical():
    path = C.ROOT / C.P["figure2_physical_curves"]
    C.checked(path, C.P["figure2_physical_curves_sha256"])
    values = pd.read_csv(path).query("model == 'orthogonal' and 60 <= trajectory_id <= 119 and 0 <= frame <= 20")
    values = values.assign(ex=(values.plus_true-values.minus_true)/2,
                           ey=(values.plus_true+values.minus_true)/2)
    keys = ["family", "trajectory_id", "frame"]
    spread = values.groupby(keys)[["ex", "ey"]].agg(lambda x: x.max()-x.min()).to_numpy()
    if np.max(spread) > 1e-12:
        raise ValueError("Archived physical duplicate rows disagree")
    values = values.drop_duplicates(keys)[keys+["ex", "ey"]].rename(columns={"family": "source"})
    expected = {(s, i, t) for s in C.SOURCES for i in range(60, 120) for t in FRAMES}
    actual = set(zip(values.source, values.trajectory_id, values.frame))
    if len(values) != len(expected) or actual != expected:
        raise ValueError("Historical Figure 2 physical curves are incomplete")
    return values


@torch.no_grad()
def latent_rows(models, simulations, cohort):
    rows = []
    for sim in simulations:
        source, ident = str(sim[0].source_name), int(sim[0].source_sim_id)
        for arm, (ae, norm, receipt) in models.items():
            values = np.stack([C.unmasked_latent(ae, norm, sim, t).detach().cpu().numpy().reshape(2)
                               for t in FRAMES])
            values -= values[0]
            for t, z in zip(FRAMES, values):
                rows.append({"source": source, "trajectory_id": ident, "frame": t,
                             "cohort": cohort, "arm": arm, "selected_epoch": receipt.get("selected_epoch"),
                             "dz0": float(z[0]), "dz1": float(z[1])})
    return pd.DataFrame(rows)


def _joined(latents, physical):
    result = latents.merge(physical, on=["source", "trajectory_id", "frame"],
                           how="left", validate="many_to_one")
    if result[["ex", "ey"]].isna().any().any():
        raise ValueError("Missing frozen physical strain curve")
    return result


def _fit(calibration, checkpoint_hashes):
    rows = []
    for (arm, source, axis), group in calibration.groupby(["arm", "source", "axis"]):
        curves = [g.sort_values("frame") for _, g in group.groupby("trajectory_id")]
        if len(curves) != 20 or any(g.frame.tolist() != list(FRAMES) for g in curves):
            raise ValueError("Calibration coverage changed")
        scores, counts = [], []
        for theta in ANGLES:
            direction = np.array([np.cos(theta), np.sin(theta)])
            errors = []
            for g in curves:
                mixture = g[["ex", "ey"]].to_numpy(float) @ direction
                latent = g[axis].to_numpy(float)
                m, mv, _ = normalized(mixture)
                z, zv, _ = normalized(latent)
                if mv and zv:
                    errors.append(float(np.mean((m-z)**2)))
            scores.append(float(np.mean(errors)) if errors else math.inf)
            counts.append(len(errors))
        best_count = max(counts)
        if best_count == 0:
            raise ValueError(f"No valid calibration mixture: {arm}/{source}/{axis}")
        chosen = min((i for i, count in enumerate(counts) if count == best_count),
                     key=lambda i: scores[i])
        stable = [normalized(g[axis].to_numpy(float))[0] for g in curves
                  if normalized(g[axis].to_numpy(float))[1]]
        if not stable:
            raise ValueError("No stable calibration latent time shapes")
        rows.append({"arm": arm, "source": source, "axis": axis,
                     "theta": float(ANGLES[chosen]),
                     "direction_ex_ey": [float(np.cos(ANGLES[chosen])), float(np.sin(ANGLES[chosen]))],
                     "fit_shape_mse": scores[chosen], "fit_valid": best_count, "fit_total": 20,
                     "latent_time_shape_template": np.mean(stable, axis=0).tolist(),
                     "template_fit_valid": len(stable), "template_fit_total": 20,
                     "checkpoint_sha256": checkpoint_hashes[arm]})
    return rows


def _score(evaluation, coefficients):
    results, curves = [], []
    for item in coefficients:
        arm, source, axis = item["arm"], item["source"], item["axis"]
        subset = evaluation.query("arm == @arm and source == @source")
        groups = [g.sort_values("frame") for _, g in subset.groupby("trajectory_id")]
        if len(groups) != 40 or any(g.frame.tolist() != list(FRAMES) for g in groups):
            raise ValueError("Evaluation coverage changed")
        direction = np.asarray(item["direction_ex_ey"])
        template = np.asarray(item["latent_time_shape_template"])
        for g in groups:
            ident = int(g.trajectory_id.iloc[0])
            latent = g[axis].to_numpy(float)
            mixture = g[["ex", "ey"]].to_numpy(float) @ direction
            for method, prediction in (("calibration_best", mixture),
                                       ("latent_time_shape_template", template)):
                metric = shape_metrics(prediction, latent)
                results.append({"arm": arm, "source": source, "axis": axis,
                                "trajectory_id": ident, "method": method,
                                "selected_epoch": g.selected_epoch.iloc[0], **metric})
            for frame, z, m, ex, ey, temp in zip(g.frame, latent, mixture, g.ex, g.ey, template):
                curves.append({"arm": arm, "source": source, "axis": axis,
                               "trajectory_id": ident, "frame": int(frame),
                               "display": ident in C.P["figure2_display_ids"][source],
                               "latent": float(z), "physical_mixture": float(m),
                               "latent_time_shape_template": float(temp),
                               "latent_bend": float(bend(latent)[int(frame)]),
                               "physical_mixture_bend": float(bend(mixture)[int(frame)]),
                               "ex": float(ex), "ey": float(ey)})
    return pd.DataFrame(results), pd.DataFrame(curves)


def _finite_median(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if len(finite) else None


def _summaries(per_network):
    summary, paired = [], []
    expected = {(arm, source, axis) for arm in ("warm_ae", "spatial_jepa")
                for source in C.SOURCES for axis in ("dz0", "dz1")}
    actual = set(zip(per_network.arm, per_network.source, per_network.axis))
    if actual != expected:
        raise ValueError(f"Figure 2 source/axis/arm coverage changed: {actual ^ expected}")
    for (arm, source, axis), group in per_network.groupby(["arm", "source", "axis"]):
        methods = {name: part.set_index("trajectory_id").sort_index()
                   for name, part in group.groupby("method")}
        if set(methods) != {"calibration_best", "latent_time_shape_template"}:
            raise ValueError(f"Missing Figure 2 method: {arm}/{source}/{axis}")
        physical, template = methods["calibration_best"], methods["latent_time_shape_template"]
        ids = list(range(80, 120))
        if (len(physical) != 40 or len(template) != 40 or
                physical.index.tolist() != ids or template.index.tolist() != ids):
            raise ValueError(f"Figure 2 evaluation identities changed: {arm}/{source}/{axis}")
        for method, part in methods.items():
            good = part.loc[part.shape_valid]
            summary.append({"arm": arm, "source": source, "axis": axis, "method": method,
                            "valid": len(good), "total": 40,
                            "invalid_ids": part.index[~part.shape_valid].astype(int).tolist(),
                            "median_shape_rmse": _finite_median(good.shape_rmse),
                            "median_bend_discrepancy": _finite_median(good.bend_discrepancy),
                            "median_bend_relative_l2": _finite_median(good.bend_relative_l2)})
        for metric in ("shape_rmse", "bend_discrepancy"):
            a = physical[metric].to_numpy(float)
            b = template[metric].to_numpy(float)
            valid = (physical.shape_valid.to_numpy(bool) & template.shape_valid.to_numpy(bool)
                     & np.isfinite(a) & np.isfinite(b))
            count = int(valid.sum())
            delta = a[valid] - b[valid]
            paired.append({"arm": arm, "source": source, "axis": axis, "metric": metric,
                           "valid": count, "total": 40,
                           "invalid_ids": np.asarray(ids)[~valid].astype(int).tolist(),
                           "physical_better": int((delta < 0).sum()),
                           "template_better": int((delta > 0).sum()),
                           "ties": int((delta == 0).sum()),
                           "median_physical_minus_template": _finite_median(delta)})
    return summary, paired


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    # Gate all intended Figure 2 fits before reading calibration or evaluation.
    selected, norm, receipt = C.load_selected("forty", 123)
    warm, warm_norm, warm_receipt = C.load_warm("forty", 123)
    models = {"warm_ae": (warm, warm_norm, {"selected_epoch": None}),
              "spatial_jepa": (selected, norm, receipt)}
    checkpoint_hashes = {"warm_ae": warm_receipt["warm_ae_sha256"],
                         "spatial_jepa": receipt["selected_ae_sha256"]}
    physical = _physical()
    cal_sims = C.load_split("forty", "calibration")
    calibration = _joined(latent_rows(models, cal_sims, "calibration"), physical)
    if len(calibration) != 2*2*20*21:
        raise ValueError("Calibration latent coverage changed")
    calibration["axis"] = "dz0"
    other = calibration.copy()
    other["axis"] = "dz1"
    calibration = pd.concat((calibration, other), ignore_index=True)
    C.OUT.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="two_evaluation.stage.", dir=C.OUT))
    try:
        calibration.to_csv(staging / "calibration_curves.csv", index=False)
        coefficients = _fit(calibration, checkpoint_hashes)
        C.dump(staging / "coefficients_frozen.json", {"status": "frozen_before_evaluation",
            "coefficients": coefficients,
            "calibration_curves_sha256": C.sha(staging / "calibration_curves.csv"),
            "physical_curves_sha256": C.P["figure2_physical_curves_sha256"],
            "protocol_sha256": C.sha(C.CODE / "protocol.json"),
            "historical_comparator_sha256": C.sha(C.ROOT / "tools/analysis/fit_ae40_strain_shapes.py")})
        del cal_sims, calibration
        eva_sims = C.load_split("forty", "evaluation")
        evaluation = _joined(latent_rows(models, eva_sims, "evaluation"), physical)
        per_network, curves = _score(evaluation, coefficients)
        per_network.to_csv(staging / "per_network.csv", index=False)
        curves.to_csv(staging / "plot_curves.csv", index=False)
        summary, paired = _summaries(per_network)
        C.dump(staging / "completed.json", {"status": "completed", "selected_epoch": receipt["selected_epoch"],
            "coefficients_sha256": C.sha(staging / "coefficients_frozen.json"),
            "per_network_sha256": C.sha(staging / "per_network.csv"),
            "plot_curves_sha256": C.sha(staging / "plot_curves.csv"),
            "warm_ae_sha256": checkpoint_hashes["warm_ae"],
            "selected_ae_sha256": checkpoint_hashes["spatial_jepa"],
            "host": platform.node(), "environment": sys.executable,
            "summary": summary, "paired_vs_template": paired,
            "response_used_for_training_or_selection": False,
            "final_test_used": False})
        if OUT.exists():
            raise FileExistsError(OUT)
        staging.rename(OUT)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    main()
