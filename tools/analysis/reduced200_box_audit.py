"""Compare frozen AE boundary response with raw simulation-box response.

Descriptive development-split diagnostic only. The registered model score uses
fixed frame-zero node side groups; box response is a different physical probe.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from reduced200_pratio_windows import fit, score, sha256


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "MetaForge/src"))
from graph_utils import directional_side_indices_from_box  # noqa: E402


BASE = ROOT / "notebooks/results/mixed200_reduced_temperature_ae"
RUN = BASE / "h499_d2_raw_s123/development"
OUTPUT = ROOT / "notebooks/results/mixed200_reduced_ae_tuning/measurement_box_audit"
START, END = 0, 200


def dimensions(positions: np.ndarray, sides: dict) -> tuple[np.ndarray, np.ndarray]:
    width = positions[:, sides["right"], 0].mean(axis=1) - positions[:, sides["left"], 0].mean(axis=1)
    height = positions[:, sides["top"], 1].mean(axis=1) - positions[:, sides["bottom"], 1].mean(axis=1)
    return width, height


def strain(width: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert np.isfinite(width[0]) and np.isfinite(height[0]) and abs(width[0]) > 1e-12 and abs(height[0]) > 1e-12
    return (width - width[0]) / width[0], (height - height[0]) / height[0]


def metric_pair(table: pd.DataFrame, truth: str, prediction: str, mask: np.ndarray) -> dict:
    values = score(table.loc[mask, truth].to_numpy(float), table.loc[mask, prediction].to_numpy(float))
    return {"r2": values["r2"], "mae": values["mae"], "valid": values["valid"], "total": values["total"]}


def main() -> None:
    manifest_path = BASE / "data_manifest.json"
    frame_path = RUN / "per_network_frame.csv"
    prefix_path = RUN / "per_network_prefix.csv"
    summary_path = RUN / "source_horizon_summary.csv"
    manifest = json.loads(manifest_path.read_text())
    frames = pd.read_csv(frame_path)
    prefix = pd.read_csv(prefix_path)
    primary = prefix.loc[prefix.horizon.eq(END)].set_index(["source", "trajectory_id"])
    assert len(primary) == 80
    assert manifest["split"]["development"] == list(range(80, 120))
    assert not frames.duplicated(["source", "trajectory_id", "frame"]).any()

    rows, raw_hashes = [], {}
    for source in ("node_mixed", "stiffness_mixed"):
        records = manifest["datasets"][source]["records"]
        for trajectory_id in range(80, 120):
            rec = records[trajectory_id]
            path = Path(rec["trajectory_path"])
            actual_sha = sha256(path)
            assert actual_sha == rec["trajectory_sha256"], path
            raw_hashes[f"{source}:{trajectory_id}"] = actual_sha
            raw = torch.load(path, map_location="cpu", weights_only=False)
            assert isinstance(raw, list) and len(raw) == 1500
            selected = raw[START:END + 1]
            assert all(int(graph.time) == frame * 200 for frame, graph in enumerate(selected))
            assert all(int(getattr(graph, "source_sim_id", trajectory_id)) == trajectory_id for graph in selected)
            reference = selected[0]
            sides = directional_side_indices_from_box(reference, quantile=0.10)
            positions = np.stack([graph.x[:, :2].detach().cpu().numpy() for graph in selected])
            boundary_width, boundary_height = dimensions(positions, sides)
            boundary_x, boundary_y = strain(boundary_width, boundary_height)
            box_width = np.array([float(graph.box.x2 - graph.box.x1) for graph in selected])
            box_height = np.array([float(graph.box.y2 - graph.box.y1) for graph in selected])
            box_x, box_y = strain(box_width, box_height)
            saved = frames.loc[frames.source.eq(source) & frames.trajectory_id.eq(trajectory_id)].sort_values("frame")
            assert saved.frame.tolist() == list(range(END + 1))
            err_x = float(np.max(np.abs(boundary_x - saved.true_strain_x.to_numpy(float))))
            err_y = float(np.max(np.abs(boundary_y - saved.true_strain_y.to_numpy(float))))
            assert max(err_x, err_y) < 2e-6, (source, trajectory_id, err_x, err_y)
            fitted_boundary = fit(np.arange(END + 1, dtype=float), boundary_x, boundary_y)
            fitted_box = fit(np.arange(END + 1, dtype=float), box_x, box_y)
            registered = primary.loc[(source, trajectory_id)]
            assert fitted_boundary["valid"] == bool(registered.true_valid)
            assert abs(fitted_boundary["p_ratio"] - float(registered.true_p_ratio)) < 2e-3
            assert abs(fitted_boundary["slope_x"] - float(registered.true_slope_x)) < 1e-8
            assert abs(fitted_boundary["slope_y"] - float(registered.true_slope_y)) < 1e-8
            rows.append({
                "source": source, "trajectory_id": trajectory_id,
                "temperature_K": float(rec["temperature_K"]),
                "boundary_p_ratio": float(registered.true_p_ratio),
                "ae_boundary_p_ratio": float(registered.pred_p_ratio),
                "box_p_ratio": fitted_box["p_ratio"],
                "boundary_valid": bool(registered.true_valid),
                "ae_boundary_valid": bool(registered.pred_valid),
                "box_valid": fitted_box["valid"],
                "boundary_slope_x": float(registered.true_slope_x),
                "boundary_slope_y": float(registered.true_slope_y),
                "ae_boundary_slope_x": float(registered.pred_slope_x),
                "ae_boundary_slope_y": float(registered.pred_slope_y),
                "box_slope_x": fitted_box["slope_x"],
                "box_slope_y": fitted_box["slope_y"],
                "boundary_axial_span": float(registered.true_fitted_axial_total_strain),
                "ae_boundary_axial_span": float(registered.pred_fitted_axial_total_strain),
                "box_axial_span": fitted_box["fitted_axial_span"],
                "boundary_strain_x_at_200": float(boundary_x[-1]),
                "boundary_strain_y_at_200": float(boundary_y[-1]),
                "box_strain_x_at_200": float(box_x[-1]),
                "box_strain_y_at_200": float(box_y[-1]),
                "raw_vs_saved_max_abs_strain_error_x": err_x,
                "raw_vs_saved_max_abs_strain_error_y": err_y,
                "box_width_frame0": float(box_width[0]),
                "box_height_frame0": float(box_height[0]),
            })
            print(source, trajectory_id, "box", fitted_box["p_ratio"],
                  "boundary", float(registered.true_p_ratio), flush=True)
            del raw, selected, positions

    table = pd.DataFrame(rows)
    summary_rows = []
    for source in ("node_mixed", "stiffness_mixed"):
        by_source = table.loc[table.source.eq(source)]
        for group in ("all", *sorted(by_source.temperature_K.unique())):
            selected = by_source if group == "all" else by_source.loc[by_source.temperature_K.eq(group)]
            all_mask = np.ones(len(selected), dtype=bool)
            common_mask = np.isfinite(selected[["boundary_p_ratio", "ae_boundary_p_ratio", "box_p_ratio"]]).all(axis=1).to_numpy()
            row = {"source": source, "temperature_group_K": group,
                   "networks": len(selected), "common_valid": int(common_mask.sum()),
                   "boundary_valid": int(selected.boundary_valid.sum()),
                   "ae_boundary_valid": int(selected.ae_boundary_valid.sum()),
                   "box_valid": int(selected.box_valid.sum())}
            for name, target, prediction in (
                ("boundary_vs_box", "box_p_ratio", "boundary_p_ratio"),
                ("ae_vs_boundary", "boundary_p_ratio", "ae_boundary_p_ratio"),
                ("ae_vs_box", "box_p_ratio", "ae_boundary_p_ratio"),
            ):
                for mask_name, mask in (("pair", all_mask), ("common", common_mask)):
                    result = metric_pair(selected, target, prediction, mask)
                    row.update({f"{name}_{mask_name}_{key}": value for key, value in result.items()})
            for kind in ("box", "boundary", "ae_boundary"):
                row[f"{kind}_p_mean"] = float(selected[f"{kind}_p_ratio"].mean())
                row[f"{kind}_p_sd"] = float(selected[f"{kind}_p_ratio"].std(ddof=1))
                for component in ("slope_x", "slope_y", "axial_span"):
                    row[f"{kind}_{component}_median"] = float(selected[f"{kind}_{component}"].median())
                    row[f"{kind}_{component}_abs_median"] = float(selected[f"{kind}_{component}"].abs().median())
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    original = pd.read_csv(summary_path)
    for source in ("node_mixed", "stiffness_mixed"):
        actual = summary.loc[summary.source.eq(source) & summary.temperature_group_K.eq("all")].iloc[0]
        stored = original.loc[original.source.eq(source) & original.horizon.eq(200)].iloc[0]
        assert actual.ae_vs_boundary_pair_valid == int(stored.valid) == 40
        assert abs(actual.ae_vs_boundary_pair_r2 - float(stored.p_ratio_r2)) < 1e-10
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT / "per_network_box.csv", index=False)
    summary.to_csv(OUTPUT / "box_summary.csv", index=False)
    receipt = {
        "protocol": {
            "split": "development IDs 80..119/source; final IDs >=120 untouched",
            "window_inclusive": [START, END], "frame_md_stride": 200,
            "raw_box": "physical graph.box widths x2-x1 and heights y2-y1, each normalized by own frame0",
            "boundary": "fixed frame0 q0.10 node side groups; saved physical true/pred strains and primary prefix score",
            "fit": "separate intercept OLS of x/y strain versus frame; p=-slope_y/slope_x; >=8 finite frames and abs fitted axial span >=.001 independently",
            "comparisons": {
                "boundary_vs_box": "GT fixed-node boundary p against actual GT simulation-box p; proxy discrepancy",
                "ae_vs_boundary": "registered matched-estimator AE reconstruction score",
                "ae_vs_box": "cross-measurement diagnostic; estimators differ",
            },
            "selection": "no model training, selection, or target correction from box response",
        },
        "job_id": "4800140.zeus-master", "seed": 123,
        "sha256": {str(path.relative_to(ROOT)): sha256(path)
                   for path in (manifest_path, frame_path, prefix_path, summary_path, Path(__file__))},
        "raw_trajectory_sha256_verified": raw_hashes,
        "max_raw_vs_saved_strain_error_x": float(table.raw_vs_saved_max_abs_strain_error_x.max()),
        "max_raw_vs_saved_strain_error_y": float(table.raw_vs_saved_max_abs_strain_error_y.max()),
    }
    (OUTPUT / "protocol_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(summary.loc[summary.temperature_group_K.eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
