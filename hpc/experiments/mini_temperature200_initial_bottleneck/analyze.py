#!/usr/bin/env python3
"""Frozen-checkpoint comparisons and initial-graph physical probes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import directional_side_indices_from_box
from lss.dynamics.training import decode_latent_to_graph

from run import BASE, EVAL_IDS, OUT, ROOT, SOURCES, forward, labels, load_module, load_split, make_model


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    valid = np.isfinite(y) & np.isfinite(pred)
    return dict(r2=float(1 - np.square(y[valid] - pred[valid]).sum() /
                         np.square(y[valid] - y[valid].mean()).sum()),
                valid=int(valid.sum()), total=int(len(y)))


def reconstruction_rows(model, norm, simulations, evaluator, label):
    rows = []
    model.eval()
    model.edge_mode = "compact_stored"
    with torch.no_grad():
        for index, sim in enumerate(simulations):
            _, z, _ = forward(model, norm, simulations, [(index, 1)])
            graph = decode_latent_to_graph(model, sim, z[0], 1, pos_dim=2,
                                           ae_target_mode="normalized_delta",
                                           normalizers=norm, device="cpu")
            ref, _ = evaluator.pref(sim[0])
            sides = directional_side_indices_from_box(ref, quantile=0.10)
            true = evaluator.physical(sim[1], sim[0])
            pred = evaluator.physical(graph, sim[0])
            rows.append({"model": label, "source": str(sim[0].source_name),
                         "trajectory_id": int(sim[0].source_sim_id), "frame": 1,
                         "true_reconstruction_p_ratio": evaluator.pratio(ref, true, sides),
                         "pred_reconstruction_p_ratio": evaluator.pratio(ref, pred, sides)})
    return rows


def descriptors(simulations, evaluator):
    rows = []
    for sim in simulations:
        graph = sim[0]
        ref, _ = evaluator.pref(graph)
        xy = ref.x[:, :2].numpy()
        edge = graph.edge_index.numpy()
        lengths = np.linalg.norm(xy[edge[1]] - xy[edge[0]], axis=1)
        stiffness = graph.edge_attr[:, -1].numpy()
        degree = np.bincount(edge.reshape(-1), minlength=len(xy))
        rows.append({"source": str(graph.source_name), "trajectory_id": int(graph.source_sim_id),
                     "mean_stiffness": float(stiffness.mean()),
                     "stiffness_cv": float(stiffness.std() / stiffness.mean()),
                     "mean_edge_length": float(lengths.mean()),
                     "edge_length_cv": float(lengths.std() / lengths.mean()),
                     "mean_degree": float(degree.mean())})
    return pd.DataFrame(rows)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    baseline = ROOT / "notebooks/results/mini_temperature200_lowt_one/seed456"
    reference_recipe = json.loads((baseline / "recipe.json").read_text())
    params = {**reference_recipe["config"], **reference_recipe["source"]}
    simulations = load_split(manifest, EVAL_IDS, "val", params)
    evaluator = load_module("initial_bottleneck_eval_postfit", BASE / "code_v6/evaluate.py")
    truth = labels(simulations, evaluator)
    physical = descriptors(simulations, evaluator)
    physical["final_endpoint_p_ratio"] = truth
    physical.to_csv(OUT / "initial_physical_descriptors.csv", index=False)

    baseline_z = pd.read_csv(baseline / "initial_latents.csv")
    baseline_z = baseline_z[baseline_z.trajectory_id.isin(EVAL_IDS)].copy()
    assert baseline_z.groupby("source").size().eq(40).all()
    arms = {"full500_seed456": baseline_z}
    for name in ("ae2_seed456", "supervised_count1_seed456",
                 "supervised_count5_seed456", "supervised_count20_seed456"):
        assert json.loads((OUT / name / "completed.json").read_text())["status"] == "completed"
        arms[name] = pd.read_csv(OUT / name / "initial_latents.csv")
        arms[f"{name}_random_init"] = pd.read_csv(OUT / name / "random_initial_latents.csv")
    correlations = []
    for name, table in arms.items():
        for source in SOURCES:
            subset = table[table.source == source]
            assert len(subset) == 40 and set(subset.trajectory_id) == set(EVAL_IDS)
            for coordinate in ("z0", "z1"):
                correlations.append({"model": name, "source": source,
                                     "coordinate": coordinate,
                                     "pearson": subset[coordinate].corr(subset.final_endpoint_p_ratio),
                                     "spearman": subset[coordinate].corr(
                                         subset.final_endpoint_p_ratio, method="spearman"),
                                     "valid": int(np.isfinite(subset[coordinate]).sum()),
                                     "total": len(subset)})
            if "pred_final_p_ratio" in subset:
                value = score(subset.final_endpoint_p_ratio, subset.pred_final_p_ratio)
                correlations.append({"model": name, "source": source,
                                     "coordinate": "linear_head", "pearson": float("nan"),
                                     "spearman": float("nan"), "head_p_r2": value["r2"],
                                     "valid": value["valid"], "total": value["total"]})
    pd.DataFrame(correlations).to_csv(OUT / "matched_initial_correlations.csv", index=False)

    probes = []
    features = ("mean_stiffness", "stiffness_cv", "mean_edge_length",
                "edge_length_cv", "mean_degree")
    for name, table in arms.items():
        joined = table.merge(physical, on=["source", "trajectory_id"], suffixes=("", "_physical"), validate="one_to_one")
        for source in SOURCES:
            subset = joined[joined.source == source]
            for feature in features:
                probes.append({"model": name, "source": source, "feature": feature,
                               "feature_vs_final_p_pearson": subset[feature].corr(subset.final_endpoint_p_ratio),
                               "z0_vs_feature_pearson": subset.z0.corr(subset[feature]),
                               "z1_vs_feature_pearson": subset.z1.corr(subset[feature]),
                               "valid": int(np.isfinite(subset[feature]).sum()),
                               "total": len(subset)})
    pd.DataFrame(probes).to_csv(OUT / "physical_probe_correlations.csv", index=False)

    rows = []
    full = torch.load(baseline / "ae.pt", map_location="cpu", weights_only=False)
    full_norm = {key: full["stats"][key] for key in (
        "target_mean", "target_std", "node_feature_mean", "node_feature_std",
        "edge_mean", "edge_std", "ref_edge_mean", "ref_edge_std")}
    model = make_model(full_norm)
    model.load_state_dict(full["ae_state_dict"])
    rows.extend(reconstruction_rows(model, full_norm, simulations, evaluator, "full500_seed456"))
    new = torch.load(OUT / "ae2_seed456/checkpoint.pt", map_location="cpu", weights_only=False)
    model = make_model(new["normalizers"])
    model.load_state_dict(new["ae_state_dict"])
    rows.extend(reconstruction_rows(model, new["normalizers"], simulations, evaluator, "ae2_seed456"))
    reconstruction = pd.DataFrame(rows)
    reconstruction.to_csv(OUT / "frame1_reconstruction_p_ratio.csv", index=False)
    scores = []
    for (name, source), subset in reconstruction.groupby(["model", "source"]):
        value = score(subset.true_reconstruction_p_ratio, subset.pred_reconstruction_p_ratio)
        scores.append({"model": name, "source": source, "frame": 1,
                       "reconstruction_p_r2": value["r2"],
                       "valid": value["valid"], "total": value["total"]})
    pd.DataFrame(scores).to_csv(OUT / "frame1_reconstruction_summary.csv", index=False)
    (OUT / "analysis_completed.json").write_text(json.dumps({
        "status": "completed", "script_sha256": sha(Path(__file__).resolve()),
        "baseline_checkpoint_sha256": sha(baseline / "ae.pt"),
        "ae2_checkpoint_sha256": sha(OUT / "ae2_seed456/checkpoint.pt"),
        "estimator": "physical endpoint p-ratio with fixed frame0 sides quantile0.10",
        "evaluation_ids_per_source": EVAL_IDS,
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
