"""Read-only raw validation physical-response audit; no model inference."""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_failure_audit/physical_response"
BASE = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
sys.path[:0] = [str(BASE), str(ROOT / "src"), "/rg/mendels_prj/alexander.z/MetaForge/src"]
from legacy_graph_utils import directional_side_indices_from_box  # noqa: E402
from thermal_metric import frame_time_ols_p_ratio  # noqa: E402

SOURCES = {
    "node_mixed": Path("/home/alexander.z/data/mini_temperature_200_1500frames_reduced_temperature/mixed/mini_node_optimized_200_500/manifest.json"),
    "stiffness_mixed": Path("/home/alexander.z/data/mini_temperature_200_1500frames_reduced_temperature/mixed/mini_stiff_optimized_200_1500/manifest.json"),
}
HORIZONS = (100, 150, 200, 499, 1499)
FIELDS = ("source", "network_id", "temperature_K", "source_chunk", "thermal_seed", "trajectory_path", "trajectory_sha256", "horizon", "measure", "valid", "valid_frames", "total_frames", "p_ratio", "axial_span", "transverse_span", "fit_rmse_x", "fit_rmse_y", "fit_r2_x", "fit_r2_y", "initial_width", "initial_height", "side_left", "side_right", "side_bottom", "side_top")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def line_fit(time: np.ndarray, values: np.ndarray) -> tuple[float, float, float, float]:
    design = np.column_stack((np.ones(len(time)), time))
    intercept, slope = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ np.array((intercept, slope))
    total = np.square(values - values.mean()).sum()
    r2 = 1 - np.square(residual).sum() / total if total > 1e-12 else float("nan")
    return float(intercept), float(slope), float(np.sqrt(np.mean(np.square(residual)))), float(r2)


def measure(width: np.ndarray, height: np.ndarray, horizon: int) -> dict:
    """Two-intercept OLS with each measurement's own frame-zero span."""
    width, height = width[:horizon + 1], height[:horizon + 1]
    time = np.arange(horizon + 1, dtype=float)
    finite = np.isfinite(time) & np.isfinite(width) & np.isfinite(height)
    result = dict(valid=False, valid_frames=int(finite.sum()), total_frames=len(time), p_ratio=None,
                  axial_span=None, transverse_span=None, fit_rmse_x=None, fit_rmse_y=None,
                  fit_r2_x=None, fit_r2_y=None, initial_width=finite_or_none(width[0]),
                  initial_height=finite_or_none(height[0]))
    if finite.sum() < 8 or not finite[0] or abs(width[0]) <= 1e-12 or abs(height[0]) <= 1e-12:
        return result
    x = (width - width[0]) / width[0]
    y = (height - height[0]) / height[0]
    finite &= np.isfinite(x) & np.isfinite(y)
    result["valid_frames"] = int(finite.sum())
    if finite.sum() < 8:
        return result
    _, bx, rmsex, r2x = line_fit(time[finite], x[finite])
    _, by, rmsey, r2y = line_fit(time[finite], y[finite])
    span_time = time[finite].max() - time[finite].min()
    axial, transverse = bx * span_time, by * span_time
    valid = abs(axial) >= .001 and abs(bx) > 1e-12 and math.isfinite(-by / bx)
    result.update(valid=valid, p_ratio=-by / bx if valid else None,
                  axial_span=axial, transverse_span=transverse, fit_rmse_x=rmsex,
                  fit_rmse_y=rmsey, fit_r2_x=finite_or_none(r2x), fit_r2_y=finite_or_none(r2y))
    return result


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source"], str(row["temperature_K"]), row["horizon"], row["measure"])].append(row)
        groups[(row["source"], "all", row["horizon"], row["measure"])].append(row)
    summary = []
    for (source, temp, horizon, measure_name), group in sorted(groups.items()):
        valid = [r for r in group if r["valid"]]
        p = np.array([r["p_ratio"] for r in valid], dtype=float)
        axial = np.array([r["axial_span"] for r in group if r["axial_span"] is not None], dtype=float)
        rmse = np.array([r["fit_rmse_y"] for r in group if r["fit_rmse_y"] is not None], dtype=float)
        summary.append(dict(source=source, temperature_K=temp, horizon=horizon, measure=measure_name,
                            valid=len(valid), total=len(group), p_median=finite_or_none(np.median(p)) if len(p) else None,
                            p_mean=finite_or_none(np.mean(p)) if len(p) else None,
                            axial_span_median=finite_or_none(np.median(axial)) if len(axial) else None,
                            fit_rmse_y_median=finite_or_none(np.median(rmse)) if len(rmse) else None))
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    script_hash = sha(Path(__file__))
    study_manifest_path = STUDY / "raw_data_manifest.json"
    study_manifest = json.loads(study_manifest_path.read_text())
    replay_path = STUDY / "validation_ae_per_network.csv"
    with replay_path.open(newline="") as handle:
        replay = {(r["source"], int(r["trajectory_id"]), int(r["horizon"])): r for r in csv.DictReader(handle)}
    rows = []
    errors = []
    max_replay_p = 0.0
    max_replay_span = 0.0
    input_hashes = {"script": script_hash, "study_manifest": sha(study_manifest_path), "validation_truth_rows": sha(replay_path),
                    "scorer": sha(Path(inspect.getfile(frame_time_ols_p_ratio))),
                    "side_group_code": sha(Path(inspect.getfile(directional_side_indices_from_box)))}
    for source, manifest_path in SOURCES.items():
        input_hashes[f"{source}_manifest"] = sha(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        raw_records = {int(r["source_index"]): r for r in manifest["records"]}
        frozen_records = {int(r["source_index"]): r for r in study_manifest["datasets"][source]["records"]}
        for network_id in range(60, 100):
            record = raw_records[network_id]
            frozen = frozen_records[network_id]
            path = Path(record["trajectory"])
            for key in ("temperature_K", "thermal_seed", "source_chunk"):
                assert record[key] == frozen[key], (source, network_id, key)
            assert str(path) == frozen["trajectory_path"]
            assert record["sha256"] == frozen["trajectory_sha256"]
            actual_hash = sha(path)
            assert actual_hash == record["sha256"], (source, network_id, "trajectory hash mismatch")
            frames = torch.load(path, map_location="cpu", weights_only=False)
            assert len(frames) == 1500, (source, network_id, "frame count")
            assert all(int(frame.time) == 200 * i for i, frame in enumerate(frames)), (source, network_id, "cadence")
            sides = directional_side_indices_from_box(frames[0], quantile=.1)
            pos = np.stack([frame.x[:, :2].detach().cpu().numpy() for frame in frames]).astype(float)
            boundary_width = pos[:, sides["right"], 0].mean(1) - pos[:, sides["left"], 0].mean(1)
            boundary_height = pos[:, sides["top"], 1].mean(1) - pos[:, sides["bottom"], 1].mean(1)
            box_width = np.array([float(frame.box.x) for frame in frames])
            box_height = np.array([float(frame.box.y) for frame in frames])
            for h in HORIZONS:
                for name, width, height in (("boundary", boundary_width, boundary_height), ("box", box_width, box_height)):
                    fit = measure(width, height, h)
                    row = dict(source=source, network_id=network_id, temperature_K=record["temperature_K"],
                               source_chunk=record["source_chunk"], thermal_seed=record["thermal_seed"],
                               trajectory_path=str(path), trajectory_sha256=actual_hash, horizon=h, measure=name,
                               **fit, **{f"side_{key}": len(value) for key, value in sides.items()})
                    rows.append(row)
                    if name == "boundary":
                        shared = frame_time_ols_p_ratio(pos[:h + 1], sides, frame_index=np.arange(h + 1),
                                                        min_frames=8, min_axial_total_strain=.001)
                        assert fit["valid"] == shared["valid"], (source, network_id, h, "shared validity")
                        assert abs(fit["axial_span"] - shared["fitted_axial_total_strain"]) < 1e-7
                        if fit["valid"]:
                            assert abs(fit["p_ratio"] - shared["p_ratio"]) < 1e-8
                        if h in (100, 150, 200):
                            old = replay[(source, network_id, h)]
                            assert fit["valid"] == (old["true_valid"] == "True"), (source, network_id, h, "frozen validity")
                            span_error = max(abs(fit["axial_span"] - float(old["true_axial_span"])),
                                             abs(fit["transverse_span"] - float(old["true_transverse_span"])))
                            max_replay_span = max(max_replay_span, span_error)
                            assert span_error < 1e-7, (source, network_id, h, "frozen span", span_error)
                            if fit["valid"]:
                                p_error = abs(fit["p_ratio"] - float(old["true_p_ratio"]))
                                max_replay_p = max(max_replay_p, p_error)
                                assert p_error < 1e-5, (source, network_id, h, "frozen p", p_error)
            del frames, pos
            print(f"{source} {network_id} complete", flush=True)
    assert len(rows) == 800
    row_path = OUT / "per_network.csv"
    with row_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary_path = OUT / "source_temperature_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pairs = defaultdict(dict)
    for row in rows:
        pairs[(row["source"], row["network_id"], row["horizon"])][row["measure"]] = row
    rank = []
    for (source, network_id, h), pair in pairs.items():
        b, box = pair["boundary"], pair["box"]
        if b["valid"] and box["valid"]:
            rank.append(dict(source=source, network_id=network_id, horizon=h, temperature_K=b["temperature_K"],
                             boundary_p=b["p_ratio"], box_p=box["p_ratio"], absolute_disagreement=abs(b["p_ratio"] - box["p_ratio"]),
                             boundary_axial_span=b["axial_span"], box_axial_span=box["axial_span"]))
    rank.sort(key=lambda r: (r["horizon"], -r["absolute_disagreement"]))
    rank_path = OUT / "measurement_disagreement.json"
    rank_path.write_text(json.dumps(rank, indent=2, sort_keys=True, allow_nan=False) + "\n")
    receipt = dict(status="complete", cohort="validation IDs 60..99 per source; no test reads", horizons=HORIZONS,
                   estimator="frame-time two-intercept OLS, fixed frame-zero q=.1 node sides; native box separately; own initial spans; min8 finite and |axial span|>=.001",
                   input_sha256=input_hashes, output_sha256={p.name: sha(p) for p in (row_path, summary_path, rank_path)},
                   frozen_truth_replay=dict(max_absolute_p_error=max_replay_p, max_absolute_span_error=max_replay_span),
                   failure_count=len(errors))
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "max_replay_p": max_replay_p, "max_replay_span": max_replay_span}))


if __name__ == "__main__":
    main()
