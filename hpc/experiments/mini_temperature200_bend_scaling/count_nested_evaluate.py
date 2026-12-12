#!/usr/bin/env python3
"""Post-fit matched physical-to-latent and AE response evaluation, count60/80."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.training import encode_frame_latent

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
STUDY = ROOT / "notebooks/results/mini_temperature200_bend_scaling"
_parser = argparse.ArgumentParser()
_parser.add_argument("--count", type=int, required=True, choices=(60, 80))
COUNT = _parser.parse_args().count
RUN = STUDY / f"count{COUNT}_seed123"
DATA = STUDY / "count100_data/data_manifest.json"
OUT = ROOT / f"notebooks/results/narrative03_200md/physical_to_latent_20_vs_40_vs_{COUNT}"
PRIOR = ROOT / "notebooks/results/narrative03_200md/physical_to_latent_20_vs_40"
BOX = ROOT / "notebooks/results/narrative03_200md/orthogonal_rotation/curves.csv"
SELECTION = ROOT / "notebooks/results/narrative03_200md/selection.csv"
FRAMES = np.arange(21)
FAMILIES = ("node_low", "stiffness_low")
MODELS = ("physical2", "compression1", "linear_y", "time_template")

_spec = importlib.util.spec_from_file_location("frozen_bend_evaluate", STUDY / "count100_code_v1/evaluate_old.py")
_frozen = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_frozen)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bend(path):
    return path - path[0] - FRAMES[:, None] / 20 * (path[-1] - path[0])


def relative(pred, truth):
    norm = np.linalg.norm(truth)
    return float(np.linalg.norm(pred - truth) / norm) if norm > 0 else float("nan")


def r2(truth, pred):
    denominator = float(np.square(truth - truth.mean()).sum())
    return float(1 - np.square(truth - pred).sum() / denominator) if denominator > 0 else float("nan")


def boxes_and_selection():
    boxes, duplicates = {}, 0
    for row in read(BOX):
        if row["model"] != "orthogonal":
            continue
        family, identity, frame = row["family"], int(row["trajectory_id"]), int(row["frame"])
        if family not in FAMILIES or identity not in range(60, 120) or frame not in FRAMES:
            continue
        minus, plus = float(row["minus_true"]), float(row["plus_true"])
        value = ((plus - minus) / 2, (plus + minus) / 2)
        key = family, identity, frame
        if key in boxes:
            assert boxes[key] == value
            duplicates += 1
        else:
            boxes[key] = value
    assert len(boxes) == 2 * 60 * 21 and duplicates == 210
    selected = {(r["source"], int(r["trajectory_id"])) for r in read(SELECTION)}
    assert all(sum(f == family for f, _ in selected) == 5 for family in FAMILIES)
    return boxes, selected


def main():
    torch.set_num_threads(8)
    assert json.loads((RUN / "completed.json").read_text())["status"] == "completed"
    recipe = json.loads((RUN / "recipe.json").read_text())
    manifest = json.loads(DATA.read_text())
    assert recipe["data_manifest_sha256"] == sha(DATA)
    assert recipe["training_ids"] == [*range(20), *range(40, 60), *range(120, 80 + COUNT)]
    assert recipe["readout_fit_ids"] == list(range(60, 80)) and recipe["evaluation_ids"] == list(range(80, 120))
    OUT.mkdir(parents=True, exist_ok=False)
    result = _load_ae_cache(RUN / "ae.pt", recipe["config"], device="cpu")
    result["ae"].eval()
    latent, p_rows = {}, []
    with torch.no_grad():
        for family in FAMILIES:
            sims = _frozen.source_data(family, list(range(60, 120)), result["params"], manifest)
            for sim in sims:
                identity = int(sim[0].source_sim_id)
                assert identity in range(60, 120)
                for frame in FRAMES:
                    z = encode_frame_latent(result["ae"], sim, int(frame), pos_dim=2,
                                            node_feature_mode=result["params"]["node_feature_mode"],
                                            normalizers=result["normalizers"], device="cpu").detach().cpu().reshape(-1).numpy()
                    assert z.shape == (2,) and np.isfinite(z).all()
                    latent[family, identity, int(frame)] = tuple(map(float, z))
                if identity >= 80:
                    _curves, endpoints = _frozen.score_simulation(result["ae"], result["params"],
                                                                  result["normalizers"], sim, COUNT, "evaluation")
                    p_rows.extend(endpoints)
                if identity % 10 == 9:
                    print(f"evaluated {family} through {identity}", flush=True)
            del sims
    assert len(latent) == 2520
    save(OUT / f"latent{COUNT}.csv", [{"source": f, "trajectory_id": i, "frame": t,
                                   "dz0": z[0] - latent[f, i, 0][0], "dz1": z[1] - latent[f, i, 0][1]}
                                  for (f, i, t), z in sorted(latent.items())])
    boxes, selected = boxes_and_selection()
    metrics = read(PRIOR / "per_network.csv")
    curves = read(PRIOR / "heldout_curves.csv")
    summary = read(PRIOR / "summary.csv")
    prior_provenance = json.loads((PRIOR / "provenance.json").read_text())
    coefficients = prior_provenance["coefficients"]
    coefficients[str(COUNT)] = {}
    for family in FAMILIES:
        strain, dz = {}, {}
        for identity in range(60, 120):
            strain[identity] = np.array([boxes[family, identity, int(t)] for t in FRAMES])
            z = np.array([latent[family, identity, int(t)] for t in FRAMES])
            dz[identity] = z - z[0]
            assert np.isfinite(strain[identity]).all() and np.isfinite(dz[identity]).all()
        train_e = np.concatenate([strain[i][1:] for i in range(60, 80)])
        train_z = np.concatenate([dz[i][1:] for i in range(60, 80)])
        A = np.linalg.lstsq(train_e, train_z, rcond=None)[0]
        a_only = np.linalg.lstsq(train_e[:, :1], train_z, rcond=None)[0][0]
        template = np.mean(np.stack([bend(dz[i]) / strain[i][-1, 0] for i in range(60, 80)]), axis=0)
        a, b = A
        coefficients[str(COUNT)][family] = {"a_epsilon_x": a.tolist(), "b_epsilon_y": b.tolist(),
                                        "compression_only_a": a_only.tolist(),
                                        "direction_cosine": float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)),
                                        "map_condition_number": float(np.linalg.cond(A)),
                                        "calibration_strain_condition_number": float(np.linalg.cond(train_e)),
                                        "calibration_time_template_per_endpoint_epsilon_x": template.tolist()}
        for identity in range(60, 120):
            e, truth = strain[identity], dz[identity]
            linear_e = np.column_stack((e[:, 0], e[-1, 1] * e[:, 0] / e[-1, 0]))
            predictions = {"physical2": e @ A, "compression1": e[:, :1] * a_only,
                           "linear_y": linear_e @ A, "time_template": e[-1, 0] * template}
            for model, prediction in predictions.items():
                metrics.append({"count": COUNT, "family": family, "cohort": "calibration20" if identity < 80 else "heldout40",
                                "trajectory_id": identity, "selected_five_auxetic": int((family, identity) in selected),
                                "model": model, "full_relative_l2": relative(prediction, truth) if model != "time_template" else float("nan"),
                                "bend_relative_l2": relative(bend(prediction) if model != "time_template" else prediction, bend(truth)),
                                "true_bend_norm": float(np.linalg.norm(bend(truth)))})
                if identity >= 80 and model != "time_template":
                    for frame in FRAMES:
                        curves.append({"count": COUNT, "family": family, "trajectory_id": identity, "model": model,
                                       "frame": int(frame), "true_dz0": truth[frame, 0], "true_dz1": truth[frame, 1],
                                       "pred_dz0": prediction[frame, 0], "pred_dz1": prediction[frame, 1],
                                       "epsilon_x": e[frame, 0], "epsilon_y": e[frame, 1]})
        for cohort, ids in (("all40", set(range(80, 120))),
                            ("selected_five", {i for f, i in selected if f == family})):
            for model in MODELS:
                current = [r for r in metrics if str(r["count"]) == str(COUNT) and r["family"] == family
                           and r["model"] == model and int(r["trajectory_id"]) in ids]
                bends = np.array([float(r["bend_relative_l2"]) for r in current])
                full = np.array([float(r["full_relative_l2"]) for r in current])
                assert len(current) == len(ids) and np.isfinite(bends).all()
                summary.append({"count": COUNT, "family": family, "cohort": cohort, "model": model,
                                "median_full_relative_l2": float(np.median(full)) if model != "time_template" else float("nan"),
                                "median_bend_relative_l2": float(np.median(bends)), "valid": len(current), "total": len(ids)})
    save(OUT / "per_network.csv", metrics)
    save(OUT / "heldout_curves.csv", curves)
    save(OUT / "summary.csv", summary)
    p = pd.DataFrame(p_rows)
    assert len(p) == 2 * 40 * len(_frozen.FRAMES)
    p.to_csv(OUT / "ae_pratio_per_network.csv", index=False)
    p_summary = []
    for (family, frame), group in p.groupby(["source", "frame"]):
        good = group.loc[np.isfinite(group["true_p_ratio"]) & np.isfinite(group["pred_p_ratio"])]
        p_summary.append({"count": COUNT, "source": family, "frame": frame,
                          "ae_reconstruction_p_ratio_r2": r2(good.true_p_ratio.to_numpy(float), good.pred_p_ratio.to_numpy(float)),
                          "valid": len(good), "total": len(group)})
    save(OUT / "ae_pratio_summary.csv", p_summary)
    (OUT / "provenance.json").write_text(json.dumps({
        "status": "completed", "job_id": os.environ["PBS_JOBID"], "training_job_id": recipe["job_id"],
        "question": f"Matched frozen physical-to-latent early-path comparison of 20/40/{COUNT} training trajectories per family",
        "split": {"training_ids": recipe["training_ids"], "validation_ids": recipe["validation_ids"],
                  "calibration_ids": [60, 79], "evaluation_ids": [80, 119], "final_untouched_ids": [180, 199],
                  "prior_final_test_reassigned_to_training_ids": recipe["prior_final_test_reassigned_to_training_ids"],
                  "authorization": recipe["authorization"],
                  "frames": [0, 20], "selected_five_ids": {f: sorted(i for ff, i in selected if ff == f) for f in FAMILIES}},
        "fit": f"Family-specific no-intercept pooled OLS Delta z = epsilon_x*a + epsilon_y*b, calibration frames1..20; count{COUNT} fitted independently; count20/40 rows copied unchanged from prior matched study",
        "metric": "Per-network vector full-path and chord-bend relative L2, median across networks; time template bend only",
        "ae_p_ratio": "Frozen AE reconstruction, physical-coordinate inversion, fixed initial quantile0.10 boundary sides; endpoint p-ratio at stated frame, not autonomous rollout",
        "scope": "Development evaluation only; no final test, retraining, p-ratio fitting, or autonomous model",
        "coefficients": coefficients, "checkpoint_sha256": {**prior_provenance["checkpoint_sha256"], str(COUNT): sha(RUN / "ae.pt")},
        "source_sha256": {"script": sha(Path(__file__)), "recipe": sha(RUN / "recipe.json"),
                          "data_manifest": sha(DATA), "box_curves": sha(BOX), "selection": sha(SELECTION),
                          "prior_provenance": sha(PRIOR / "provenance.json"),
                          "prior_summary": sha(PRIOR / "summary.csv"),
                          "prior_per_network": sha(PRIOR / "per_network.csv"),
                          "prior_heldout_curves": sha(PRIOR / "heldout_curves.csv")},
    }, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(summary).query("model == 'physical2' and cohort == 'all40'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
