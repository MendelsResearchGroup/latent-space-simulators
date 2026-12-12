"""Fixed early-strain mixture audit of frozen AE40 latent paths."""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from check_ae40_box_modes import (
    BASE, EXPECTED_CHECKPOINT, EXPECTED_RECIPE, FAMILIES, INPUT, ROOT,
    bend, digest, normalized, relative, require, shape_metrics,
)
from lss.plotting import PAPER_COLORS, apply_editorial_style


OUTPUT = BASE / "ae40_strain_shapes"
ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 721)
FIXED = {
    "difference": np.array([-1.0, 1.0]),
    "sum": np.array([1.0, 1.0]),
    "x_only": np.array([1.0, 0.0]),
    "y_only": np.array([0.0, 1.0]),
}


def unit_norm_error(pred: np.ndarray, truth: np.ndarray) -> float:
    pnorm = float(np.linalg.norm(pred))
    tnorm = float(np.linalg.norm(truth))
    if pnorm <= 1e-14 or tnorm <= 1e-14:
        return np.nan
    return float(np.linalg.norm(pred / pnorm - truth / tnorm))


def main() -> None:
    original = json.loads((INPUT / "provenance.json").read_text())
    require(original["checkpoint_sha256"]["40"] == EXPECTED_CHECKPOINT, "Checkpoint identity mismatch")
    require(original["recipe_sha256"]["40"] == EXPECTED_RECIPE, "Recipe identity mismatch")
    checkpoint = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"
    require(digest(checkpoint / "ae.pt") == EXPECTED_CHECKPOINT, "Frozen checkpoint hash changed")
    require(digest(checkpoint / "recipe.json") == EXPECTED_RECIPE, "Frozen recipe hash changed")
    for name, expected in original["inputs_sha256"].items():
        require(digest(ROOT / name) == expected, f"Recorded upstream input changed: {name}")
    require(original["split"]["calibration_ids"] == [60, 79] and original["split"]["evaluation_ids"] == [80, 119] and original["split"]["frames"] == [0, 20], "Split mismatch")

    latent_path = INPUT / "latent40.csv"
    box_path = BASE / "orthogonal_rotation/curves.csv"
    cross_path = INPUT / "heldout_curves.csv"
    selection_path = BASE / "selection.csv"
    latents = pd.read_csv(latent_path)
    box = pd.read_csv(box_path).query("model == 'orthogonal'").copy()
    box["ex"] = (box.plus_true - box.minus_true) / 2
    box["ey"] = (box.plus_true + box.minus_true) / 2
    keys = ["family", "trajectory_id", "frame"]
    require(np.max(box.groupby(keys)[["ex", "ey"]].agg(lambda s: s.max() - s.min()).to_numpy()) < 1e-12, "Duplicate physical rows disagree")
    box = box.drop_duplicates(keys)[keys + ["ex", "ey"]].rename(columns={"family": "source"})
    cross = pd.read_csv(cross_path).query("count == 40 and model == 'physical2'")
    compare = box.merge(cross[["family", "trajectory_id", "frame", "epsilon_x", "epsilon_y"]].rename(columns={"family": "source"}), on=["source", "trajectory_id", "frame"], validate="one_to_one")
    require(len(compare) == 2 * 40 * 21 and np.allclose(compare.ex, compare.epsilon_x, atol=1e-12) and np.allclose(compare.ey, compare.epsilon_y, atol=1e-12), "Held-out physical crosscheck failed")
    data = latents.merge(box, on=["source", "trajectory_id", "frame"], validate="one_to_one")
    require(len(data) == 2 * 60 * 21 and len(latents) == len(data), "Input coverage mismatch")
    require(set(data.source) == set(FAMILIES), "Source mismatch")
    require(data.groupby(["source", "trajectory_id"]).frame.apply(lambda f: f.tolist() == list(range(21))).all(), "Frame coverage mismatch")
    require(np.max(np.abs(data.query("frame == 0")[["dz0", "dz1", "ex", "ey"]].to_numpy())) < 1e-12, "Frame-zero origin mismatch")
    selected = pd.read_csv(selection_path)
    for family in FAMILIES:
        require(selected.query("source == @family").trajectory_id.tolist() == original["split"]["selected_five_ids"][family], "Fixed example mismatch")

    records: list[dict] = []
    summary: list[dict] = []
    plot_curves: dict[tuple[str, str], list] = {}
    directions_for_plot: dict[tuple[str, str], np.ndarray] = {}
    unstable_calibration: dict[str, list[int]] = {}
    for family in FAMILIES:
        source = data.query("source == @family").sort_values(["trajectory_id", "frame"])
        fit_groups = [g for _, g in source.query("60 <= trajectory_id <= 79").groupby("trajectory_id")]
        eval_groups = [g for _, g in source.query("80 <= trajectory_id <= 119").groupby("trajectory_id")]
        require(len(fit_groups) == 20 and len(eval_groups) == 40, "Network split mismatch")
        for axis in ("dz0", "dz1"):
            # Projective 1D direction: the separate endpoint normalization absorbs a global sign.
            candidate_scores = []
            candidate_valid_counts = []
            for theta in ANGLES:
                direction = np.array([np.cos(theta), np.sin(theta)])
                errors = []
                for g in fit_groups:
                    latent = g[axis].to_numpy()
                    physical = g[["ex", "ey"]].to_numpy() @ direction
                    pnorm, pv, _ = normalized(physical)
                    lnorm, lv, _ = normalized(latent)
                    if pv and lv:
                        errors.append(float(np.mean((pnorm - lnorm) ** 2)))
                candidate_scores.append(float(np.mean(errors)) if errors else np.inf)
                candidate_valid_counts.append(len(errors))
            best_count = max(candidate_valid_counts)
            require(best_count > 0, f"No stable calibration direction for {family}/{axis}")
            angle_index = min((i for i, count in enumerate(candidate_valid_counts) if count == best_count), key=lambda i: candidate_scores[i])
            theta = float(ANGLES[angle_index])
            winner = np.array([np.cos(theta), np.sin(theta)])
            directions_for_plot[family, axis] = winner
            unstable_calibration[f"{family}/{axis}"] = [int(g.trajectory_id.iloc[0]) for g in fit_groups
                if not shape_metrics(g[["ex", "ey"]].to_numpy() @ winner, g[axis].to_numpy())["shape_valid"]]
            require(len(unstable_calibration[f"{family}/{axis}"]) == 20 - best_count, "Calibration validity accounting mismatch")
            directions = {"calibration_best": winner, **FIXED}
            for cohort, groups in (("calibration", fit_groups), ("evaluation", eval_groups)):
                for name, direction in directions.items():
                    for g in groups:
                        network = int(g.trajectory_id.iloc[0])
                        target = g[axis].to_numpy()
                        physical = g[["ex", "ey"]].to_numpy() @ direction
                        records.append({"family": family, "axis": axis, "cohort": cohort, "network_id": network,
                            "method": name, **shape_metrics(physical, target)})
            # Ordinary full-amplitude no-intercept fit is a distinct, more flexible diagnostic.
            fit = source.query("60 <= trajectory_id <= 79 and frame >= 1")
            beta = np.linalg.lstsq(fit[["ex", "ey"]].to_numpy(), fit[axis].to_numpy(), rcond=None)[0]
            for cohort, groups in (("calibration", fit_groups), ("evaluation", eval_groups)):
                for g in groups:
                    prediction = g[["ex", "ey"]].to_numpy() @ beta
                    records.append({"family": family, "axis": axis, "cohort": cohort, "network_id": int(g.trajectory_id.iloc[0]),
                        "method": "full_amplitude_ols", **shape_metrics(prediction, g[axis].to_numpy())})
            # Bend-only ey scalar and fixed mean-time template are fitted on the same 20 networks.
            fit_bend_y = np.concatenate([bend(g.ey.to_numpy()) for g in fit_groups])
            fit_bend_z = np.concatenate([bend(g[axis].to_numpy()) for g in fit_groups])
            bend_gain = float(fit_bend_y @ fit_bend_z / (fit_bend_y @ fit_bend_y))
            ex_endpoints = np.array([g.ex.iloc[-1] for g in fit_groups])
            require(np.all(np.abs(ex_endpoints) > 1e-10), "Calibration compression endpoint too small")
            bend_template = np.mean([bend(g[axis].to_numpy()) / g.ex.iloc[-1] for g in fit_groups], axis=0)
            stable_latent_shapes = [normalized(g[axis].to_numpy())[0] for g in fit_groups if normalized(g[axis].to_numpy())[1]]
            require(len(stable_latent_shapes) > 0, "No stable latent calibration time shapes")
            latent_shape_template = np.mean(stable_latent_shapes, axis=0)
            for cohort, groups in (("calibration", fit_groups), ("evaluation", eval_groups)):
                for g in groups:
                    true_bend = bend(g[axis].to_numpy())
                    records.append({"family": family, "axis": axis, "cohort": cohort, "network_id": int(g.trajectory_id.iloc[0]),
                        "method": "latent_time_shape_template", **shape_metrics(latent_shape_template, g[axis].to_numpy())})
                    for name, prediction in (("ey_bend_gain", bend_gain * bend(g.ey.to_numpy())),
                                             ("compression_scaled_time_template", float(g.ex.iloc[-1]) * bend_template)):
                        records.append({"family": family, "axis": axis, "cohort": cohort, "network_id": int(g.trajectory_id.iloc[0]),
                            "method": name, "bend_relative_l2": relative(prediction, true_bend),
                            "bend_unit_norm_error": unit_norm_error(prediction, true_bend)})
            for method in (*directions, "full_amplitude_ols", "ey_bend_gain", "compression_scaled_time_template", "latent_time_shape_template"):
                summary.append({"family": family, "axis": axis, "method": method,
                    "direction_ex_ey": directions[method].tolist() if method in directions else (beta.tolist() if method == "full_amplitude_ols" else None),
                    "bend_gain": bend_gain if method == "ey_bend_gain" else None,
                    "angle_radians": theta if method == "calibration_best" else None,
                    "fit_mse": candidate_scores[angle_index] if method == "calibration_best" else None,
                    "fit_valid": best_count if method == "calibration_best" else None, "fit_total": 20 if method == "calibration_best" else None})
            plot_curves[family, axis] = [(int(g.trajectory_id.iloc[0]), g[axis].to_numpy(), g[["ex", "ey"]].to_numpy() @ winner)
                for g in eval_groups if int(g.trajectory_id.iloc[0]) in original["split"]["selected_five_ids"][family]]

    table = pd.DataFrame(records)
    for item in summary:
        for cohort, count in (("calibration", 20), ("evaluation", 40)):
            part = table.loc[table.family.eq(item["family"]) & table["axis"].eq(item["axis"]) & table.method.eq(item["method"]) & table.cohort.eq(cohort)]
            require(len(part) == count, "Metric count mismatch")
            item[cohort] = {"valid": int(part.shape_valid.sum()) if "shape_valid" in part and part.shape_valid.notna().any() else int(part.bend_relative_l2.notna().sum()), "total": count}
            for metric in ("shape_rmse", "bend_discrepancy", "full_relative_l2", "bend_relative_l2", "bend_unit_norm_error"):
                if metric in part and part[metric].notna().any():
                    item[cohort][f"median_{metric}"] = float(part[metric].median())
            if item["method"] == "full_amplitude_ols":
                group = data.loc[data.source.eq(item["family"])].query("60 <= trajectory_id <= 79" if cohort == "calibration" else "80 <= trajectory_id <= 119")
                y = group[item["axis"]].to_numpy()
                pred = group[["ex", "ey"]].to_numpy() @ np.array(item["direction_ex_ey"])
                item[cohort]["pooled_r2"] = float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))

    apply_editorial_style("light")
    qa = []
    for chord_removed in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
        for row, family in enumerate(FAMILIES):
            for col, axis in enumerate(("dz0", "dz1")):
                ax = axes[row, col]
                for color, (network, latent, physical) in zip(("blue", "red", "green", "purple", "gold"), plot_curves[family, axis]):
                    latent_n, lv, _ = normalized(latent)
                    physical_n, pv, _ = normalized(physical)
                    require(lv and pv, f"Fixed example unstable: {family}/{axis}/{network}")
                    if chord_removed:
                        latent_n, physical_n = bend(latent_n), bend(physical_n)
                    ax.plot(range(21), latent_n, color=PAPER_COLORS[color], lw=1.5, label=f"{network} latent")
                    ax.plot(range(21), physical_n, color=PAPER_COLORS[color], lw=1.3, ls="--", label=f"{network} strain mixture")
                    mixture_a = directions_for_plot[family, axis][0] / directions_for_plot[family, axis][1]
                    label = "Node" if family == "node_low" else "Stiffness"
                    ax.set(title=f"{label}: Δz{col} vs εy {mixture_a:+.3f} εx", xlabel="Frame (200 MD steps each)", ylabel="Chord residual" if chord_removed else "Endpoint-normalized change")
                ax.grid(alpha=0.15)
        axes[0, 0].legend(ncol=2, fontsize=7)
        axes[1, 0].legend(ncol=2, fontsize=7)
        path = Path("/tmp/ae40_strain_shapes_bend.png" if chord_removed else "/tmp/ae40_strain_shapes_full.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        qa.append(str(path))

    OUTPUT.mkdir(exist_ok=True)
    table.to_csv(OUTPUT / "per_network.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps({"question": "Does a calibration-only fixed x/y strain mixture explain early raw AE40 axis shapes?", "rows": summary}, indent=2, allow_nan=False) + "\n")
    source_paths = [latent_path, box_path, cross_path, selection_path, INPUT / "provenance.json", checkpoint / "ae.pt", checkpoint / "recipe.json", Path(__file__).resolve().parent / "check_ae40_box_modes.py"]
    provenance = {"scope": "Frozen AE40 2D seed123, 40/source training; development IDs only, frames0..20 at 200 MD cadence; no training, LAMMPS, final test, or p-ratio fitting", "checkpoint_sha256": EXPECTED_CHECKPOINT, "recipe_sha256": EXPECTED_RECIPE,
        "calibration_ids": [60, 79], "evaluation_ids": [80, 119], "selected_five": original["split"]["selected_five_ids"],
        "fit": "721 fixed angle directions over [-pi/2,pi/2]; maximize valid calibration count, then minimize mean squared endpoint-normalized shape error; retain every invalid path, no evaluation fitting", "candidate_form": "q=cos(theta)*epsilon_x+sin(theta)*epsilon_y, equivalent to epsilon_y+a*epsilon_x when sin(theta)!=0; global sign cancels under endpoint normalization", "endpoint_threshold": "abs(endpoint)>max(1e-10,0.05*maxabs(curve))", "bend": "subtract endpoint chord after separate endpoint normalization; discrepancy L2 difference / L2 latent normalized bend", "bend_gain": "pooled no-intercept B(dz)=c B(ey) on calibration only", "time_template": "mean calibration B(dz)/epsilon_x(frame20), multiplied only by evaluation epsilon_x(frame20)",
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths}, "script_sha256": digest(Path(__file__).resolve()),
        "local_execution": {"utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "threads_max": 4},
        "unstable_calibration_network_ids": unstable_calibration,
        "latent_time_shape_template": "mean of stable calibration endpoint-normalized latent curves; no held-out fitting, scored against each held-out endpoint-normalized latent curve",
        "output_sha256": {name: digest(OUTPUT / name) for name in ("summary.json", "per_network.csv")}, "qa_png_tmp": qa}
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Results: {OUTPUT}; QA: {', '.join(qa)}")
    for item in summary:
        if item["method"] in ("calibration_best", "ey_bend_gain", "compression_scaled_time_template", "full_amplitude_ols"):
            e = item["evaluation"]
            print(item["family"], item["axis"], item["method"], "direction", item["direction_ex_ey"], "shape", e.get("median_shape_rmse"), "bend", e.get("median_bend_discrepancy"), "bend_L2", e.get("median_bend_relative_l2"), "valid", f"{e['valid']}/{e['total']}")


if __name__ == "__main__":
    main()
