"""Post-fit BOX ΔLy readouts from the frozen 200-MD low-T AE latent paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/narrative03_200md/box_y_readout"
LATENT = DATA / "joint_low/test/low_temperature_latents.csv"
MANIFEST = DATA / "data_manifest.json"
EVAL_BOX = ROOT / "notebooks/results/narrative03_200md/auxetic_box_lengths.csv"
IDS = {
    "node_low": [80, 97, 103, 111, 116],
    "stiffness_low": [86, 90, 98, 100, 119],
}
FEATURES = {
    "dz0_dx": ["dz0", "dx"],
    "dz1_dx": ["dz1", "dx"],
    "dz0_dz1_dx": ["dz0", "dz1", "dx"],
    "dx_only": ["dx"],
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calibration_boxes(manifest: dict) -> tuple[pd.DataFrame, list[dict]]:
    rows, inputs = [], []
    for source in IDS:
        for network in range(40, 80):
            record = manifest["datasets"][source]["records"][network]
            path = Path(record["trajectory_path"])
            digest = sha(path)
            assert digest == record["trajectory_sha256"], (source, network, "SHA")
            trajectory = torch.load(path, map_location="cpu", weights_only=False)
            assert len(trajectory) >= 21 and int(trajectory[0].source_index) == network
            for frame, graph in enumerate(trajectory[:21]):
                assert int(graph.source_index) == network
                assert int(graph.time) == frame * 200
                lx = float(graph.box.x2 - graph.box.x1)
                ly = float(graph.box.y2 - graph.box.y1)
                assert np.isfinite([lx, ly]).all() and min(lx, ly) > 0
                rows.append((source, network, frame, lx, ly))
            inputs.append(dict(source=source, trajectory_id=network,
                               path=str(path), sha256=digest))
    return pd.DataFrame(rows, columns=["source", "trajectory_id", "frame", "Lx", "Ly"]), inputs


def network_arrays(table: pd.DataFrame, source: str, network: int) -> dict:
    group = table.loc[table.source.eq(source) & table.trajectory_id.eq(network)].sort_values("frame")
    assert group.frame.tolist() == list(range(21)), (source, network)
    assert group[["Lx", "Ly", "z0", "z1"]].notna().all().all()
    arr = {field: group[field].to_numpy(dtype=float) for field in ["Lx", "Ly", "z0", "z1"]}
    return dict(frame=np.arange(21), dx=arr["Lx"] - arr["Lx"][0],
                dy=arr["Ly"] - arr["Ly"][0],
                dz0=arr["z0"] - arr["z0"][0], dz1=arr["z1"] - arr["z1"][0])


def metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    assert len(truth) == len(pred) == 21 and np.isfinite(pred).all()
    chord = np.linspace(0, 1, 21)
    truth_bend = truth - chord * truth[-1]
    pred_bend = pred - chord * pred[-1]
    peak_gt, peak_pred = int(np.argmax(truth)), int(np.argmax(pred))

    def zero_after_peak(curve: np.ndarray, peak: int) -> float | None:
        for frame in range(peak + 1, len(curve)):
            if curve[frame] <= 0 < curve[frame - 1]:
                return float(frame - 1 - curve[frame - 1] / (curve[frame] - curve[frame - 1]))
        return None

    def fall(curve: np.ndarray, peak: int) -> float:
        return float(curve[peak] - np.min(curve[peak + 1:])) if peak < 20 else 0.0

    assert np.linalg.norm(truth) > 0 and np.linalg.norm(truth_bend) > 0
    return dict(relative_fullcurve_error=float(np.linalg.norm(pred - truth) / np.linalg.norm(truth)),
                relative_bend_error=float(np.linalg.norm(pred_bend - truth_bend) / np.linalg.norm(truth_bend)),
                gt_peak_rise=float(truth[peak_gt]), predicted_peak_rise=float(pred[peak_pred]),
                gt_peak_frame=peak_gt, predicted_peak_frame=peak_pred,
                gt_postpeak_fall=fall(truth, peak_gt), predicted_postpeak_fall=fall(pred, peak_pred),
                gt_rise_then_fall=bool(truth[peak_gt] > 0 and fall(truth, peak_gt) > 0),
                predicted_rise_then_fall=bool(pred[peak_pred] > 0 and fall(pred, peak_pred) > 0),
                gt_first_postpeak_zero=zero_after_peak(truth, peak_gt),
                predicted_first_postpeak_zero=zero_after_peak(pred, peak_pred))


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    boxes_fit, raw_inputs = calibration_boxes(manifest)
    boxes_eval = pd.read_csv(EVAL_BOX).loc[lambda d: d.frame.le(20)]
    assert boxes_eval.groupby(["source", "trajectory_id"]).size().eq(21).all()
    latents = pd.read_csv(LATENT).loc[lambda d: d.frame.le(20)]
    boxes = pd.concat([boxes_fit, boxes_eval], ignore_index=True)
    table = latents.merge(boxes, on=["source", "trajectory_id", "frame"], validate="one_to_one")
    fit_ids = set(range(40, 80))
    expected = {(source, network) for source, ids in IDS.items() for network in list(fit_ids) + ids}
    assert set(zip(table.source, table.trajectory_id)) == expected
    networks = {(s, n): network_arrays(table, s, n) for s, n in expected}
    calibrations, curve_rows, metric_rows, fit_metric_rows = [], [], [], []
    for source, eval_ids in IDS.items():
        fit = [networks[source, n] for n in sorted(fit_ids)]
        template = np.mean([v["dy"] / v["dx"][-1] for v in fit], axis=0)
        assert np.isfinite(template).all() and template[0] == 0
        models = {}
        for candidate, fields in FEATURES.items():
            x = np.concatenate([np.column_stack([v[f] for f in fields]) for v in fit])
            y = np.concatenate([v["dy"] for v in fit])
            coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            assert rank == len(fields)
            models[candidate] = (fields, coef)
            calibrations.append(dict(source=source, candidate=candidate,
                                     fit_networks=40, fit_frames_per_network=21,
                                     rank=int(rank), coefficients=json.dumps(dict(zip(fields, coef.tolist())))))
        calibrations.append(dict(source=source, candidate="time_template_dx20", fit_networks=40,
                                 fit_frames_per_network=21, rank=0,
                                 coefficients=json.dumps({"template_dy_over_dx20": template.tolist()})))
        for network in sorted(fit_ids):
            v = networks[source, network]
            for candidate in list(FEATURES) + ["time_template_dx20"]:
                if candidate == "time_template_dx20":
                    pred = template * v["dx"][-1]
                else:
                    fields, coef = models[candidate]
                    pred = np.column_stack([v[f] for f in fields]) @ coef
                fit_metric_rows.append(dict(source=source, trajectory_id=network,
                                            candidate=candidate, **metrics(v["dy"], pred)))
        for network in eval_ids:
            v = networks[source, network]
            for candidate in list(FEATURES) + ["time_template_dx20"]:
                if candidate == "time_template_dx20":
                    pred = template * v["dx"][-1]
                else:
                    fields, coef = models[candidate]
                    pred = np.column_stack([v[f] for f in fields]) @ coef
                metric_rows.append(dict(source=source, trajectory_id=network, candidate=candidate,
                                        **metrics(v["dy"], pred)))
                curve_rows.extend(dict(source=source, trajectory_id=network, candidate=candidate,
                                       frame=int(frame), dx=float(v["dx"][frame]),
                                       dy=float(v["dy"][frame]),
                                       predicted_dy=float(pred[frame]),
                                       dz0=float(v["dz0"][frame]), dz1=float(v["dz1"][frame]))
                                  for frame in range(21))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(calibrations).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / "curves.csv", index=False)
    result = pd.DataFrame(metric_rows)
    result.to_csv(OUT / "per_network.csv", index=False)
    fit_result = pd.DataFrame(fit_metric_rows)
    fit_result.to_csv(OUT / "calibration_per_network.csv", index=False)
    summary = result.groupby(["source", "candidate"], sort=False).agg(
        count=("trajectory_id", "size"),
        median_fullcurve_error=("relative_fullcurve_error", "median"),
        median_bend_error=("relative_bend_error", "median"),
        rise_fall=("predicted_rise_then_fall", "sum"),
        gt_zero_crossings=("gt_first_postpeak_zero", "count"),
        predicted_zero_crossings=("predicted_first_postpeak_zero", "count"))
    summary.to_csv(OUT / "summary.csv")
    fit_summary = fit_result.groupby(["source", "candidate"], sort=False).agg(
        count=("trajectory_id", "size"),
        median_fullcurve_error=("relative_fullcurve_error", "median"),
        median_bend_error=("relative_bend_error", "median"),
        rise_fall=("predicted_rise_then_fall", "sum"))
    fit_summary.to_csv(OUT / "calibration_summary.csv")
    provenance = dict(model="frozen ordinary-loss joint_low AE, seed 123",
                      target="actual stored BOX Ly(t)-Ly(0), physical length units",
                      compression="actual stored BOX Lx(t)-Lx(0), physical length units",
                      interpretation="post-fit physical-response readout; not autonomous position prediction",
                      fit_ids=[40, 79], eval_ids=IDS, frames=[0, 20], cadence_md=200,
                      fit="independent no-intercept least squares per family, pooled 40 x 21 frames; all deltas zero at frame 0",
                      template="mean over calibration networks of dy(t)/dx(20), multiplied by each evaluation dx(20)",
                      errors="L2(pred-true)/L2(true), and L2(pred_bend-true_bend)/L2(true_bend); bends subtract each curve's frame0-to-frame20 chord",
                      zero_crossing="linear interpolation of first positive-to-nonpositive interval strictly after peak; null if absent",
                      final_test=False, raw_calibration_inputs=raw_inputs,
                      hashes={str(p.relative_to(ROOT)): sha(p) for p in [LATENT, MANIFEST, EVAL_BOX, Path(__file__)]})
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
