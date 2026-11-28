"""Frozen AE40 early box-mode diagnostic; no model or simulator execution."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lss.plotting import PAPER_COLORS, apply_editorial_style


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/results/narrative03_200md"
INPUT = BASE / "physical_to_latent_20_vs_40"
OUTPUT = BASE / "ae40_box_modes"
EXPECTED_CHECKPOINT = "e0275e1dbc8fd7695a003c92765dcee36d18d14ee0d22ae09e66ae1c9460f6c0"
EXPECTED_RECIPE = "0f56d78bad63c33f44e630895370d1760eae3d181af06ca5678c08b191886490"
FAMILIES = ("node_low", "stiffness_low")
TARGETS = ("aspect", "area", "difference", "sum")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalized(y: np.ndarray) -> tuple[np.ndarray, bool, float]:
    threshold = max(1e-10, 0.05 * float(np.max(np.abs(y))))
    valid = bool(np.all(np.isfinite(y)) and abs(float(y[-1])) > threshold)
    return (y / y[-1] if valid else np.full_like(y, np.nan)), valid, threshold


def bend(y: np.ndarray) -> np.ndarray:
    return y - np.linspace(0.0, 1.0, len(y)) * y[-1]


def relative(pred: np.ndarray, truth: np.ndarray) -> float:
    denominator = float(np.linalg.norm(truth))
    return float(np.linalg.norm(pred - truth) / denominator) if denominator > 1e-14 else np.nan


def shape_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    p, pv, pt = normalized(pred)
    t, tv, tt = normalized(truth)
    valid = pv and tv
    if valid:
        error = float(np.sqrt(np.mean((p - t) ** 2)))
        discrepancy = relative(bend(p), bend(t))
    else:
        error = discrepancy = np.nan
    pearson = float(np.corrcoef(pred, truth)[0, 1]) if np.std(pred) > 1e-14 and np.std(truth) > 1e-14 else np.nan
    return {
        "shape_valid": valid,
        "pred_endpoint_threshold": pt,
        "physical_endpoint_threshold": tt,
        "shape_rmse": error,
        "bend_discrepancy": discrepancy,
        "pearson_signed": pearson,
        "pearson_absolute": abs(pearson),
        "full_relative_l2": relative(pred, truth),
        "bend_relative_l2": relative(bend(pred), bend(truth)),
    }


def main() -> None:
    provenance_path = INPUT / "provenance.json"
    old = json.loads(provenance_path.read_text())
    require(old["checkpoint_sha256"]["40"] == EXPECTED_CHECKPOINT, "AE40 checkpoint identity mismatch")
    require(old["recipe_sha256"]["40"] == EXPECTED_RECIPE, "AE40 recipe identity mismatch")
    model_path = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
    require(digest(model_path / "ae.pt") == EXPECTED_CHECKPOINT, "Frozen AE40 checkpoint changed")
    require(digest(model_path / "recipe.json") == EXPECTED_RECIPE, "Frozen AE40 recipe changed")
    require(old["split"] == {
        "calibration_ids": [60, 79], "evaluation_ids": [80, 119],
        "frames": [0, 20],
        "selected_five_ids": {"node_low": [80, 97, 103, 111, 116], "stiffness_low": [86, 90, 98, 100, 119]},
    }, "Recorded split mismatch")
    verified = {}
    for name, expected in old["inputs_sha256"].items():
        actual = digest(ROOT / name)
        require(actual == expected, f"Recorded input hash changed: {name}")
        verified[name] = actual

    latent_path = INPUT / "latent40.csv"
    curves_path = BASE / "orthogonal_rotation/curves.csv"
    crosscheck_path = INPUT / "heldout_curves.csv"
    selection_path = BASE / "selection.csv"
    latents = pd.read_csv(latent_path)
    curves = pd.read_csv(curves_path).query("model == 'orthogonal'").copy()
    curves["epsilon_x"] = (curves.plus_true - curves.minus_true) / 2
    curves["epsilon_y"] = (curves.plus_true + curves.minus_true) / 2
    require(np.allclose(curves.epsilon_y - curves.epsilon_x, curves.minus_true, atol=1e-14), "Physical difference identity failed")
    require(np.allclose(curves.epsilon_y + curves.epsilon_x, curves.plus_true, atol=1e-14), "Physical sum identity failed")
    keys = ["family", "trajectory_id", "frame"]
    duplicate_spread = curves.groupby(keys)[["epsilon_x", "epsilon_y"]].agg(lambda s: s.max() - s.min()).to_numpy()
    require(np.nanmax(duplicate_spread) < 1e-12, "Duplicate physical rows disagree")
    curves = curves.drop_duplicates(keys)[keys + ["epsilon_x", "epsilon_y"]].rename(columns={"family": "source"})
    cross = pd.read_csv(crosscheck_path).query("count == 40 and model == 'physical2'")
    cross = cross[["family", "trajectory_id", "frame", "epsilon_x", "epsilon_y"]].rename(columns={"family": "source", "epsilon_x": "cross_x", "epsilon_y": "cross_y"})
    cross_merged = curves.merge(cross, on=["source", "trajectory_id", "frame"], how="inner", validate="one_to_one")
    require(len(cross_merged) == 2 * 40 * 21, "Held-out physical crosscheck incomplete")
    require(np.allclose(cross_merged.epsilon_x, cross_merged.cross_x, atol=1e-12) and np.allclose(cross_merged.epsilon_y, cross_merged.cross_y, atol=1e-12), "Held-out physical crosscheck disagrees")
    data = latents.merge(curves, on=["source", "trajectory_id", "frame"], how="inner", validate="one_to_one")
    require(len(data) == 2 * 60 * 21 and len(latents) == len(data), "AE40 latent/physical coverage mismatch")
    require(set(data.source) == set(FAMILIES), "Unexpected family")
    require(data.groupby(["source", "trajectory_id"]).frame.apply(lambda s: list(s) == list(range(21))).all(), "Frame coverage/order mismatch")
    require(((data.epsilon_x > -1) & (data.epsilon_y > -1)).all(), "Nonpositive box-length ratio")
    data["aspect"] = np.log1p(data.epsilon_y) - np.log1p(data.epsilon_x)
    data["area"] = np.log1p(data.epsilon_y) + np.log1p(data.epsilon_x)
    data["difference"] = data.epsilon_y - data.epsilon_x
    data["sum"] = data.epsilon_y + data.epsilon_x
    require(np.max(np.abs(data.query("frame == 0")[["dz0", "dz1", *TARGETS]].to_numpy())) < 1e-12, "Frame-zero origin mismatch")
    selection = pd.read_csv(selection_path)
    for family in FAMILIES:
        require(selection.query("source == @family").trajectory_id.tolist() == old["split"]["selected_five_ids"][family], "Fixed examples mismatch")

    rows = []
    summaries = []
    plot_data = {}
    for family in FAMILIES:
        source = data.query("source == @family").sort_values(["trajectory_id", "frame"])
        calibration = source.query("60 <= trajectory_id <= 79 and frame >= 1")
        evaluation = source.query("80 <= trajectory_id <= 119")
        require(calibration.trajectory_id.nunique() == 20 and evaluation.trajectory_id.nunique() == 40, "Split counts mismatch")
        for target in TARGETS:
            template_curves = []
            for _, graph in calibration.groupby("trajectory_id"):
                curve = graph[target].to_numpy()
                # Frame zero is zero for all targets; normalized shape uses all 21 points.
                full = np.r_[0.0, curve]
                normalized_curve, valid, _ = normalized(full)
                if valid:
                    template_curves.append(normalized_curve)
            require(len(template_curves) == 20, f"Calibration template invalid for {family}/{target}")
            template = np.mean(template_curves, axis=0)
            for axis in ("dz0", "dz1"):
                x = calibration[axis].to_numpy()
                y = calibration[target].to_numpy()
                scale = float(x @ y / (x @ x))
                for network, group in evaluation.groupby("trajectory_id"):
                    pred = scale * group[axis].to_numpy()
                    truth = group[target].to_numpy()
                    rows.append({"family": family, "network_id": int(network), "target": target, "predictor": axis, "model": "raw", **shape_metrics(group[axis].to_numpy(), truth)})
                    rows.append({"family": family, "network_id": int(network), "target": target, "predictor": axis, "model": "calibration_scalar", **shape_metrics(pred, truth)})
                pred_all = scale * evaluation[axis].to_numpy()
                true_all = evaluation[target].to_numpy()
                pooled_r2 = float(1 - np.sum((pred_all - true_all) ** 2) / np.sum((true_all - true_all.mean()) ** 2))
                summaries.append({"family": family, "target": target, "model": "calibration_scalar", "predictor": axis, "coefficient": scale, "pooled_r2": pooled_r2})
            for network, group in evaluation.groupby("trajectory_id"):
                truth = group[target].to_numpy()
                rows.append({"family": family, "network_id": int(network), "target": target, "predictor": "epsilon_x", "model": "compression_control", **shape_metrics(group.epsilon_x.to_numpy(), truth)})
                rows.append({"family": family, "network_id": int(network), "target": target, "predictor": "calibration_mean_time", "model": "template_control", **shape_metrics(template, truth)})
            X = calibration[["dz0", "dz1"]].to_numpy()
            y = calibration[target].to_numpy()
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            for network, group in evaluation.groupby("trajectory_id"):
                pred = group[["dz0", "dz1"]].to_numpy() @ beta
                rows.append({"family": family, "network_id": int(network), "target": target, "predictor": "dz0+dz1", "model": "calibration_two_axis", **shape_metrics(pred, group[target].to_numpy())})
            eval_x = evaluation[["dz0", "dz1"]].to_numpy()
            eval_y = evaluation[target].to_numpy()
            pooled_r2 = float(1 - np.sum((eval_x @ beta - eval_y) ** 2) / np.sum((eval_y - eval_y.mean()) ** 2))
            summaries.append({"family": family, "target": target, "model": "calibration_two_axis", "predictor": "dz0+dz1", "coefficient": beta.tolist(), "pooled_r2": pooled_r2})
            if target in ("aspect", "area"):
                axis = "dz0" if target == "aspect" else "dz1"
                plot_data[family, target] = [(int(n), g[axis].to_numpy(), g[target].to_numpy()) for n, g in evaluation.groupby("trajectory_id") if n in old["split"]["selected_five_ids"][family]]

    per_network = pd.DataFrame(rows)
    require(len(per_network) == 2 * 4 * 40 * 7, "Metric row count mismatch")
    for record in summaries:
        selected = per_network.loc[
            per_network.family.eq(record["family"])
            & per_network.target.eq(record["target"])
            & per_network.model.eq(record["model"])
            & per_network.predictor.eq(record["predictor"])
        ]
        record.update({
            "valid_shape": int(selected.shape_valid.sum()), "total": len(selected),
            "median_shape_rmse": float(selected.shape_rmse.median()),
            "median_bend_discrepancy": float(selected.bend_discrepancy.median()),
            "median_full_relative_l2": float(selected.full_relative_l2.median()),
            "median_bend_relative_l2": float(selected.bend_relative_l2.median()),
            "median_pearson_signed": float(selected.pearson_signed.median()),
            "median_pearson_absolute": float(selected.pearson_absolute.median()),
        })
    for family in FAMILIES:
        for target in TARGETS:
            for model, predictor in (("raw", "dz0"), ("raw", "dz1"), ("compression_control", "epsilon_x"), ("template_control", "calibration_mean_time")):
                selected = per_network.query("family == @family and target == @target and model == @model and predictor == @predictor")
                summaries.append({"family": family, "target": target, "model": model, "predictor": predictor,
                    "valid_shape": int(selected.shape_valid.sum()), "total": len(selected),
                    "median_shape_rmse": float(selected.shape_rmse.median()),
                    "median_bend_discrepancy": float(selected.bend_discrepancy.median()),
                    "median_pearson_signed": float(selected.pearson_signed.median()),
                    "median_pearson_absolute": float(selected.pearson_absolute.median())})

    apply_editorial_style("light")
    colors = ["blue", "red", "green", "purple", "gold"]
    qa_paths = []
    for residual in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
        for i, family in enumerate(FAMILIES):
            for j, target in enumerate(("aspect", "area")):
                ax = axes[i, j]
                for color, (network, latent, physical) in zip(colors, plot_data[family, target]):
                    ln, lv, _ = normalized(latent)
                    pn, pv, _ = normalized(physical)
                    require(lv and pv, f"Invalid fixed example {family}/{network}/{target}")
                    if residual:
                        ln, pn = bend(ln), bend(pn)
                    c = PAPER_COLORS[color]
                    ax.plot(range(21), ln, color=c, lw=1.5, label=f"{network} latent")
                    ax.plot(range(21), pn, color=c, lw=1.3, ls="--", label=f"{network} box")
                family_label = "Node" if family == "node_low" else "Stiffness"
                comparison = "Δz0 vs log-aspect change" if j == 0 else "Δz1 vs log-area change"
                ax.set_title(f"{family_label}: {comparison}")
                ax.set_xlabel("Frame (200 MD steps each)")
                ax.set_ylabel("Chord residual" if residual else "Endpoint-normalized change")
                ax.grid(alpha=0.15)
            axes[i, 0].legend(ncol=2, fontsize=7, loc="best")
        path = Path("/tmp/ae40_box_modes_bend.png" if residual else "/tmp/ae40_box_modes_full.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        qa_paths.append(str(path))

    OUTPUT.mkdir(exist_ok=True)
    per_network.to_csv(OUTPUT / "per_network.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps({"question": "Do raw AE40 axes track early exact box aspect and area modes?", "rows": summaries}, indent=2, allow_nan=False) + "\n")
    source_paths = [latent_path, curves_path, crosscheck_path, selection_path, provenance_path]
    frozen = {
        "scope": "Frozen AE40/source seed123; post-fit development diagnostic, no model training, simulator run, final test, or p-ratio metric",
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "recipe_sha256": EXPECTED_RECIPE,
        "script_sha256": digest(Path(__file__)),
        "execution": "Local cached-artifact analysis; no new PBS job or inference",
        "original_job_id": old["job_id"], "calibration_ids": [60, 79], "evaluation_ids": [80, 119], "frames": [0, 20],
        "selected_examples": old["split"]["selected_five_ids"], "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "recorded_upstream_hashes_verified": verified,
        "formulas": {"epsilon_x": "(plus_true-minus_true)/2", "epsilon_y": "(plus_true+minus_true)/2", "aspect": "log1p(epsilon_y)-log1p(epsilon_x)", "area": "log1p(epsilon_y)+log1p(epsilon_x)", "difference": "epsilon_y-epsilon_x", "sum": "epsilon_y+epsilon_x", "endpoint_normalization": "each curve divided by own frame20 value when abs(endpoint)>max(1e-10,.05*max(abs(curve)))", "shape_rmse": "sqrt(mean((normalized prediction-normalized physical)^2))", "bend_discrepancy": "L2 difference of separately chord-detrended normalized curves / L2 physical normalized bend", "scalar_fit": "pooled no-intercept physical=c*dz, calibration frames1..20", "two_axis_fit": "pooled no-intercept physical=a*dz0+b*dz1, calibration frames1..20", "template_control": "mean of endpoint-normalized physical calibration curves", "compression_control": "epsilon_x endpoint-normalized like physical target"},
        "output_sha256": {name: digest(OUTPUT / name) for name in ("summary.json", "per_network.csv")},
        "qa_png_tmp": qa_paths,
    }
    (OUTPUT / "frozen_provenance.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"Results: {OUTPUT}")
    print(f"QA: {', '.join(qa_paths)}")
    for family in FAMILIES:
        for target, axis in (("aspect", "dz0"), ("area", "dz1")):
            record = next(s for s in summaries if s["family"] == family and s["target"] == target and s["model"] == "raw" and s["predictor"] == axis)
            fit = next(s for s in summaries if s["family"] == family and s["target"] == target and s["model"] == "calibration_scalar" and s["predictor"] == axis)
            print(f"{family} {axis}/{target}: shape {record['median_shape_rmse']:.6g}, bend {record['median_bend_discrepancy']:.6g}, valid {record['valid_shape']}/{record['total']}; scalar held-out R² {fit['pooled_r2']:.6g}")


if __name__ == "__main__":
    main()
