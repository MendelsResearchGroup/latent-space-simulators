"""Post-fit physical-motion descriptors for frozen ordinary-loss AE40 seed 123."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/results/narrative03_200md"
OUTPUT = BASE / "ae40_motion_descriptors"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
CACHE_DIR = MANIFEST.parent / "data"
LATENT = BASE / "physical_to_latent_20_vs_40/latent40.csv"
CURVES = BASE / "orthogonal_rotation/curves.csv"
CHECKPOINT = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt"
SOURCES = ("node_low", "stiffness_low")
EXPECTED_CHECKPOINT = "e0275e1dbc8fd7695a003c92765dcee36d18d14ee0d22ae09e66ae1c9460f6c0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def box_data(graph) -> tuple[np.ndarray, np.ndarray]:
    lower = np.array([graph.box.x1, graph.box.y1], dtype=np.float64)
    upper = np.array([graph.box.x2, graph.box.y2], dtype=np.float64)
    length = upper - lower
    require(bool(np.all(np.isfinite(length)) and np.all(length > 0)), "Invalid physical box")
    return lower, length


def minimum_image(vector: np.ndarray, length: np.ndarray) -> np.ndarray:
    return vector - np.rint(vector / length) * length


def describe(trajectory: list, source: str, network: int) -> list[dict]:
    frames = trajectory[:21]
    require(len(frames) == 21, f"Missing early frames {source}/{network}")
    first = frames[0]
    require(int(first.source_index) == network and int(first.source_sim_id) == network,
            f"Source ID mismatch {source}/{network}")
    lower0, length0 = box_data(first)
    x0 = first.x[:, :2].detach().cpu().numpy().astype(np.float64)
    edges = first.edge_index.detach().cpu().numpy().astype(np.int64)
    require(edges.shape[0] == 2 and np.all(edges[0] != edges[1]), "Invalid edge index")
    canonical = np.sort(edges, axis=0).T
    unique_pairs = np.unique(canonical, axis=0)
    require(len(unique_pairs) == len(canonical), "Repeated or reciprocal raw edges need explicit deduplication")
    i, j = unique_pairs.T
    e0 = minimum_image(x0[j] - x0[i], length0)
    l0 = np.linalg.norm(e0, axis=1)
    require(bool(np.all(l0 > 0)), "Zero-length original edge")
    original_lengths = first.edge_attr[:, 2].detach().cpu().numpy()
    require(bool(np.allclose(np.sort(l0), np.sort(original_lengths), atol=2e-5, rtol=2e-5)),
            "Raw edge length column differs from periodic position geometry")
    s0 = (x0 - lower0) / length0
    last_fractional = s0.copy()
    unwrapped_fractional = s0.copy()
    rows = []
    for frame, graph in enumerate(frames):
        require(int(graph.source_index) == network and int(graph.source_sim_id) == network,
                f"Frame source ID mismatch {source}/{network}/{frame}")
        require(int(graph.time) == frame * 200, f"Frame time mismatch {source}/{network}/{frame}")
        require(np.array_equal(graph.edge_index.detach().cpu().numpy(), edges),
                f"Topology changed {source}/{network}/{frame}")
        lower, length = box_data(graph)
        x = graph.x[:, :2].detach().cpu().numpy().astype(np.float64)
        require(x.shape == x0.shape, "Node shape changed")
        fractional = (x - lower) / length
        step = fractional - last_fractional
        wrapped_step = step - np.rint(step)
        require(bool(np.all(np.isfinite(wrapped_step)) and np.max(np.abs(wrapped_step)) < .49),
                f"Fractional step near minimum-image ambiguity at {source}/{network}/{frame}")
        unwrapped_fractional += wrapped_step
        last_fractional = fractional
        displacement = lower + unwrapped_fractional * length - x0
        nonaffine = (unwrapped_fractional - s0) * length
        edge = minimum_image(x[j] - x[i], length)
        stretch = np.linalg.norm(edge, axis=1) - l0
        direction = e0 / l0[:, None]
        require(bool(np.all(np.isfinite(displacement)) and np.all(np.isfinite(stretch))), "Nonfinite motion")
        rows.append({
            "source": source, "trajectory_id": network, "frame": frame,
            "epsilon_x": length[0] / length0[0] - 1,
            "epsilon_y": length[1] / length0[1] - 1,
            "com_dx": displacement[:, 0].mean(), "com_dy": displacement[:, 1].mean(),
            "mean_dx": displacement[:, 0].mean(), "mean_dy": displacement[:, 1].mean(),
            "rms_dx": np.sqrt(np.mean(displacement[:, 0] ** 2)),
            "rms_dy": np.sqrt(np.mean(displacement[:, 1] ** 2)),
            "var_dx": np.var(displacement[:, 0]), "var_dy": np.var(displacement[:, 1]),
            "cov_dxdy": np.mean((displacement[:, 0] - displacement[:, 0].mean()) * (displacement[:, 1] - displacement[:, 1].mean())),
            "nonaffine_rms_x": np.sqrt(np.mean(nonaffine[:, 0] ** 2)),
            "nonaffine_rms_y": np.sqrt(np.mean(nonaffine[:, 1] ** 2)),
            "nonaffine_rms_total": np.sqrt(np.mean(np.sum(nonaffine ** 2, axis=1))),
            "nonaffine_absmean_x": np.mean(np.abs(nonaffine[:, 0])),
            "nonaffine_absmean_y": np.mean(np.abs(nonaffine[:, 1])),
            "nonaffine_msd": np.mean(np.sum(nonaffine ** 2, axis=1)),
            "edge_stretch_mean": stretch.mean(),
            "edge_stretch_rms": np.sqrt(np.mean(stretch ** 2)),
            "edge_stretch_x_projected_mean": np.mean(stretch * direction[:, 0] ** 2),
            "edge_stretch_y_projected_mean": np.mean(stretch * direction[:, 1] ** 2),
        })
    return rows


def bend(values: np.ndarray) -> np.ndarray:
    return values - np.linspace(0, 1, len(values))[:, None] * values[-1]


def errors(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    full = np.linalg.norm(pred - true) / np.linalg.norm(true)
    bt = bend(true)
    curved = np.linalg.norm(bend(pred) - bt) / np.linalg.norm(bt)
    return float(full), float(curved)


def fit_map(group: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    x = group[features].to_numpy(dtype=np.float64)
    y = group[["dz0", "dz1"]].to_numpy(dtype=np.float64)
    scale = np.sqrt(np.mean(x ** 2, axis=0))
    require(bool(np.all(scale > 1e-12)), f"Zero calibration feature: {features}")
    xs = x / scale
    beta_scaled = np.linalg.lstsq(xs, y, rcond=None)[0]
    return beta_scaled / scale[:, None], scale, float(np.linalg.cond(xs))


def main() -> None:
    torch.set_num_threads(2)
    require(sha256(CHECKPOINT) == EXPECTED_CHECKPOINT, "Frozen AE40 checkpoint mismatch")
    manifest = json.loads(MANIFEST.read_text())
    latents = pd.read_csv(LATENT)
    require(set(latents.source) == set(SOURCES), "Unexpected latent sources")
    records = []
    hashes = {}
    for source in SOURCES:
        dataset = manifest["datasets"][source]
        cache = Path(dataset["cache_path"])
        require(cache.parent == CACHE_DIR and cache.exists(), "Expected 500-frame cache missing")
        require(sha256(cache) == dataset["cache_sha256"], f"Cache hash mismatch: {source}")
        all_paths = torch.load(cache, map_location="cpu", weights_only=False)
        require(len(all_paths) == 120, f"Unexpected cached trajectory count: {source}")
        hashes[source] = {"cache": dataset["cache_sha256"], "original_trajectories": {}}
        for network in range(60, 120):
            record = dataset["records"][network]
            original = Path(record["trajectory_path"])
            require(original.exists(), f"Original trajectory missing: {source}/{network}")
            original_hash = sha256(original)
            require(original_hash == record["trajectory_sha256"],
                    f"Original trajectory hash mismatch: {source}/{network}")
            hashes[source]["original_trajectories"][str(network)] = original_hash
            require(int(all_paths[network][0].source_index) == network, "Cache ordering mismatch")
            require(int(all_paths[network][0].thermal_seed) == int(record["thermal_seed"]), "Thermal seed mismatch")
            records.extend(describe(all_paths[network], source, network))
        del all_paths
        print(f"Extracted {source}: 60/60 trajectories, frames 0–20", flush=True)
    data = pd.DataFrame(records)
    require(len(data) == 2 * 60 * 21, "Descriptor coverage mismatch")
    data = data.merge(latents, on=["source", "trajectory_id", "frame"], how="left", validate="one_to_one")
    require(not data[["dz0", "dz1"]].isna().any().any(), "Missing raw AE40 latents")
    curve = pd.read_csv(CURVES).query("model == 'orthogonal'")
    curve = curve.assign(epsilon_x=(curve.plus_true - curve.minus_true) / 2,
                         epsilon_y=(curve.plus_true + curve.minus_true) / 2)
    curve = curve.drop_duplicates(["family", "trajectory_id", "frame"])
    curve = curve.rename(columns={"family": "source"})
    check = data.merge(curve[["source", "trajectory_id", "frame", "epsilon_x", "epsilon_y"]],
                       on=["source", "trajectory_id", "frame"], suffixes=("", "_cached"),
                       how="left", validate="one_to_one")
    require(bool(np.max(np.abs(check.epsilon_x - check.epsilon_x_cached)) < 2e-6 and
                 np.max(np.abs(check.epsilon_y - check.epsilon_y_cached)) < 2e-6),
            "Raw box strain disagrees with frozen cached exact-box strain")
    data = data.sort_values(["source", "trajectory_id", "frame"]).reset_index(drop=True)
    models = {
        "box_only": ["epsilon_x", "epsilon_y"],
        "box_plus_nonaffine_rmsxy": ["epsilon_x", "epsilon_y", "nonaffine_rms_x", "nonaffine_rms_y"],
        "box_plus_edge_stretchstats": ["epsilon_x", "epsilon_y", "edge_stretch_rms", "edge_stretch_x_projected_mean", "edge_stretch_y_projected_mean"],
        "box_plus_comxy": ["epsilon_x", "epsilon_y", "com_dx", "com_dy"],
    }
    coefficients = []
    metric_rows = []
    local_rows = []
    for source in SOURCES:
        subset = data.query("source == @source")
        calibration = subset.query("60 <= trajectory_id <= 79")
        evaluation = subset.query("80 <= trajectory_id <= 119")
        require(len(calibration) == 20 * 21 and len(evaluation) == 40 * 21, "Split coverage mismatch")
        mean_bend = []
        mean_latent = []
        for _, group in calibration.groupby("trajectory_id"):
            ex20 = float(group.epsilon_x.iloc[-1])
            require(abs(ex20) > 1e-8, "Zero endpoint compression")
            ey = group.epsilon_y.to_numpy()[:, None]
            mean_bend.append((bend(ey) / ex20).ravel())
            mean_latent.append(group[["dz0", "dz1"]].to_numpy() / ex20)
        template_bend = np.mean(mean_bend, axis=0)
        template_latent = np.mean(mean_latent, axis=0)
        for model, features in models.items():
            beta, scale, condition = fit_map(calibration, features)
            coefficients.append({"source": source, "model": model, "features": features,
                                 "beta_original_units": beta.tolist(), "calibration_rms_scale": scale.tolist(),
                                 "scaled_condition_number": condition})
            for split, part in (("calibration", calibration), ("evaluation", evaluation)):
                for network, group in part.groupby("trajectory_id"):
                    pred = group[features].to_numpy() @ beta
                    true = group[["dz0", "dz1"]].to_numpy()
                    full, curved = errors(pred, true)
                    metric_rows.append({"source": source, "split": split, "trajectory_id": network,
                                        "model": model, "full_relative_l2": full, "bend_relative_l2": curved})
        for split, part in (("calibration", calibration), ("evaluation", evaluation)):
            for network, group in part.groupby("trajectory_id"):
                ex20 = float(group.epsilon_x.iloc[-1])
                true = group[["dz0", "dz1"]].to_numpy()
                full, curved = errors(template_latent * ex20, true)
                metric_rows.append({"source": source, "split": split, "trajectory_id": network,
                                    "model": "calibration_mean_latent_time_scaled_ex20", "full_relative_l2": full,
                                    "bend_relative_l2": curved})
                if split == "evaluation":
                    ex = group.epsilon_x.to_numpy()
                    ey = group.epsilon_y.to_numpy()
                    own_box = np.column_stack([ex, ey])
                    same_flex_time = np.column_stack([ex, template_bend * ex20])
                    for label, basis in (("own_box", own_box), ("matched_calibration_time", same_flex_time)):
                        beta = np.linalg.lstsq(basis, true, rcond=None)[0]
                        full, curved = errors(basis @ beta, true)
                        local_rows.append({"source": source, "trajectory_id": network, "model": label,
                                           "fit_scope": "same evaluation trajectory; descriptive in-sample only",
                                           "beta": json.dumps(beta.tolist()), "full_relative_l2": full,
                                           "bend_relative_l2": curved})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    descriptor_file = OUTPUT / "descriptor_table.csv"
    metric_file = OUTPUT / "per_network_metrics.csv"
    local_file = OUTPUT / "local_map_diagnostic.csv"
    data.to_csv(descriptor_file, index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(metric_file, index=False)
    local = pd.DataFrame(local_rows)
    local.to_csv(local_file, index=False)
    summary = []
    for (source, split, model), part in metrics.groupby(["source", "split", "model"]):
        summary.append({"source": source, "split": split, "model": model,
                        "valid": int(np.isfinite(part[["full_relative_l2", "bend_relative_l2"]]).all(axis=1).sum()),
                        "total": len(part), "median_full_relative_l2": float(part.full_relative_l2.median()),
                        "median_bend_relative_l2": float(part.bend_relative_l2.median()),
                        "p90_bend_relative_l2": float(part.bend_relative_l2.quantile(0.9))})
    local_summary = []
    for (source, model), part in local.groupby(["source", "model"]):
        local_summary.append({"source": source, "model": model, "valid": len(part), "total": 40,
                              "median_full_relative_l2": float(part.full_relative_l2.median()),
                              "median_bend_relative_l2": float(part.bend_relative_l2.median()),
                              "p90_bend_relative_l2": float(part.bend_relative_l2.quantile(.9)),
                              "min_bend_relative_l2": float(part.bend_relative_l2.min()),
                              "max_bend_relative_l2": float(part.bend_relative_l2.max())})
    result = {"question": "Do box deformation and measured internal motion explain raw AE40 early latent changes?",
              "fixed_map_summary": summary, "local_in_sample_summary": local_summary,
              "coefficients": coefficients}
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    provenance = {
        "scope": "Frozen ordinary-loss AE40 seed123, post-fit diagnostic, development IDs only",
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "calibration_ids": [60, 79], "evaluation_ids": [80, 119],
        "frames": [0, 20], "simulation_time_md_steps": [0, 4000],
        "manifest_sha256": sha256(MANIFEST), "cache_sha256": hashes,
        "input_sha256": {"latents": sha256(LATENT), "cached_exact_box_curves": sha256(CURVES)},
        "script_sha256": sha256(Path(__file__)),
        "motion_definition": "s_t=(x_t-box_lower_t)/box_length_t; cumulative fractional minimum-image steps unwrap s_t; displacement=box_lower_t+unwrapped_s_t*box_length_t-x_0; nonaffine=(unwrapped_s_t-s_0)*box_length_t. Frames 0–20, 200 MD steps/frame.",
        "edge_definition": "Unique raw undirected edges; periodic minimum-image length from x and current box; signed stretch=current length-frame0 length; x/y projected stretch uses squared frame0 unit-vector components. No physical spring energy: verified rest lengths unavailable from graph.",
        "fitting": "Source-specific pooled no-intercept least squares, calibration IDs60–79 frames0–20; each feature scaled by its calibration RMS then coefficients restored to original units. Models fixed before evaluation. Template=calibration mean of Δz(t)/epsilon_x(20), multiplied by evaluation epsilon_x(20). Local maps fit each evaluation trajectory itself and are descriptive in-sample, never transfer metrics. Matched time basis uses [epsilon_x(t),epsilon_x(20)*calibration-mean epsilon_y chord bend(t)/epsilon_x(20)].",
        "metrics": "Per-network Euclidean relative L2 over both raw latent axes and chord-removed relative L2; no Pearson or endpoint normalization.",
        "output_sha256": {p.name: sha256(p) for p in (descriptor_file, metric_file, local_file, OUTPUT / "summary.json")},
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"fixed_evaluation": [r for r in summary if r["split"] == "evaluation"],
                      "local_in_sample": local_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
