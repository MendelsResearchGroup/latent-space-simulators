"""Frozen warm AE capacity comparison with matched response-selected propagators."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.paper_jepa_lowt_v1 import core as J
from hpc.experiments.paper_jepa_lowt_rollout_v1 import propagate as R
from hpc.experiments.lens_roll40_k_v1 import metric as M
from . import api


CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "capacity_protocol.json").read_text())
OUT = J.ROOT / "notebooks/results/lens_edge_v1/capacity"
SOURCES = tuple(J.SOURCES)


def warm(seed, arm, dim):
    if seed not in P["seeds"] or arm not in P["arms"] or dim not in P["dimensions"]:
        raise ValueError((seed, arm, dim))
    if dim == 2:
        ae, norm, receipt = api.load(seed, arm)
        checkpoint = J.ROOT / receipt["checkpoint"]
        return ae, norm, receipt, checkpoint
    folder = api.OUT / f"warm_{arm}{dim}_s{seed}"
    completed = json.loads((folder / "completed.json").read_text())
    if (completed["seed"], completed["arm"], completed["dim"]) != (seed, arm, dim):
        raise ValueError("Warm identity mismatch")
    checkpoint = folder / "ae.pt"
    J.checked(checkpoint, completed["ae_sha256"])
    J.checked(folder / "recipe.json", completed["recipe_sha256"])
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    recipe = json.loads((folder / "recipe.json").read_text())
    params = {**recipe["config"], **bundle["params"], **bundle["source_spec"]}
    if int(params["latent_dim"]) != dim or params["autoencoder_model"] != "message_passing_reference16":
        raise ValueError("Warm architecture mismatch")
    keys = ("target_mean", "target_std", "node_feature_mean", "node_feature_std",
            "edge_mean", "edge_std", "ref_edge_mean", "ref_edge_std")
    norm = {key: bundle["stats"][key].detach().cpu().float() for key in keys}
    cls = J._autoencoder_class(params["autoencoder_model"])
    ae = cls(pos_dim=2, node_feature_dim=2, edge_dim=4,
             hidden_size=int(params["hidden_size"]), latent_dim=dim,
             latent_tokens=int(params["latent_tokens"]), reconstruction_dim=2,
             message_passing_steps=int(params["message_passing_steps"])).cpu()
    ae.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                              norm["ref_edge_mean"], norm["ref_edge_std"])
    ae.load_state_dict(bundle["ae_state_dict"], strict=True)
    ae.edge_mode = "compact_stored"
    J.SPATIAL.S.widen_node_input(ae)
    ae.eval().requires_grad_(False)
    return ae, norm, completed, checkpoint


def cache(ae, norm, sims, frames, dim):
    if any(len(sim) < frames for sim in sims):
        raise ValueError("Incomplete simulation")
    h0, edges = J.SPATIAL.prepared(ae, norm, sims)
    parts = []
    for first in range(0, len(sims), 32):
        indices = list(range(first, min(first + 32, len(sims))))
        series = []
        for t in range(frames):
            rows = [(i, t) for i in indices]
            packed = J.SPATIAL.pack(sims, rows, "cpu")
            node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
            edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
            flag = torch.zeros(len(node), 1, dtype=node.dtype)
            static = torch.cat([h0[i] for i in indices])
            batch_z, _ = J.SPATIAL.B.encode(ae, torch.cat((node, flag), -1), static, edge,
                                             packed["edge_index"], packed["batch"], len(rows))
            series.append(batch_z.detach().cpu())
        parts.append(torch.stack(series, dim=1))
    z = torch.cat(parts).float().contiguous()
    context = torch.stack([value.mean(0) for value in h0]).detach().cpu().float()
    identity = [(sim[0].source_name, int(sim[0].source_sim_id)) for sim in sims]
    if z.shape != (len(sims), frames, dim) or context.shape != (len(sims), 16):
        raise ValueError("Latent cache shape changed")
    if not torch.isfinite(z).all() or not torch.isfinite(context).all():
        raise ValueError("Nonfinite latent cache")
    return dict(z=z, context=context, identity=identity)


def split(ae, norm, name, frames, dim):
    sims = J.load_split("forty", name)
    expected = [(source, i) for source in SOURCES for i in J._ids("forty", name)]
    data = cache(ae, norm, sims, frames, dim)
    if data["identity"] != expected:
        raise ValueError(f"Unexpected {name} split")
    return sims, data


def statistics(data, dim):
    z = data["z"][:, :-1].reshape(-1, dim)
    dz = (data["z"][:, 1:] - data["z"][:, :-1]).reshape(-1, dim)
    c = data["context"][:, None].expand(-1, 499, -1).reshape(-1, 16)
    values = {}
    for name, sample in (("z", z), ("dz", dz), ("context", c)):
        values[name + "_mean"] = sample.mean(0, keepdim=True)
        values[name + "_std"] = sample.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return values


def normalized(data, stats):
    z = (data["z"] - stats["z_mean"]) / stats["z_std"]
    dz = (data["z"][:, 1:] - data["z"][:, :-1] - stats["dz_mean"]) / stats["dz_std"]
    context = (data["context"] - stats["context_mean"]) / stats["context_std"]
    return z, dz, context


def epoch(model, optimizer, data, stats, dim):
    model.train()
    z, dz, context = normalized(data, stats)
    rows = [(i, t) for i in range(len(data["identity"])) for t in range(499)]
    random.shuffle(rows)
    totals = {source: 0. for source in SOURCES}
    counts = {source: 0 for source in SOURCES}
    for first in range(0, len(rows), 32):
        batch = rows[first:first + 32]
        losses = []
        for source in SOURCES:
            chosen = [row for row in batch if data["identity"][row[0]][0] == source]
            if chosen:
                i, t = torch.tensor(chosen).T
                loss = (model(z[i, t], context[i]) - dz[i, t]).square().mean(-1).mean()
                losses.append(loss)
                totals[source] += float(loss.detach()) * len(chosen)
                counts[source] += len(chosen)
        optimizer.zero_grad(set_to_none=True)
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    if counts != {source: 40 * 499 for source in SOURCES}:
        raise ValueError(f"Training coverage changed: {counts}")
    return {source: totals[source] / counts[source] for source in SOURCES}


@torch.inference_mode()
def rollout(model, data, stats, frames, dim):
    model.eval()
    z = data["z"][:, 0]
    context = (data["context"] - stats["context_mean"]) / stats["context_std"]
    output = [z]
    for _ in range(frames - 1):
        increment = model((z - stats["z_mean"]) / stats["z_std"], context)
        z = z + increment * stats["dz_std"] + stats["dz_mean"]
        output.append(z)
    result = torch.stack(output, dim=1)
    if result.shape != (len(data["identity"]), frames, dim):
        raise ValueError("Rollout shape changed")
    return result


@torch.inference_mode()
def one_step(model, data, stats):
    model.eval()
    z, dz, context = normalized(data, stats)
    result = {}
    for source in SOURCES:
        indices = [i for i, identity in enumerate(data["identity"]) if identity[0] == source]
        total = raw = count = 0
        for i in indices:
            prediction = model(z[i, :50], context[i:i + 1].expand(50, -1))
            residual = prediction - dz[i, :50]
            total += float(residual.square().sum())
            raw += float((residual * stats["dz_std"]).square().sum())
            count += residual.numel()
        result[source] = dict(normalized_dz_mse=total / count, raw_next_z_mse=raw / count,
                              transitions=len(indices) * 50)
    return result


@torch.inference_mode()
def physical_score(prepared, z, dim):
    if z.shape != (len(prepared.networks), 51, dim):
        raise ValueError("Physical score shape changed")
    rows = []
    finite = bool(torch.isfinite(z).all())
    for i, network in enumerate(prepared.networks):
        if not bool(torch.isfinite(z[i]).all()):
            rows.append(dict(source=network.source, index=network.index, true_p=network.true_p,
                             predicted_p=None, valid=False, failure="nonfinite_latent"))
            continue
        batch = torch.arange(51).repeat_interleave(network.nodes)
        decoded = prepared.ae.decode(z[i], network.context.repeat(51, 1), batch)
        target = decoded * prepared.target_std + prepared.target_mean
        normalized = network.reference[None] + target.reshape(51, network.nodes, 2) * network.scale
        positions = (normalized.double() * network.half + network.center).numpy()
        predicted, failure = M._boundary_p(positions, network.sides)
        rows.append(dict(source=network.source, index=network.index, true_p=network.true_p,
                         predicted_p=predicted, valid=failure is None, failure=failure))
    counts = {source: sum(row["valid"] for row in rows if row["source"] == source) for source in SOURCES}
    scores = {}
    for source in SOURCES:
        subset = [row for row in rows if row["source"] == source]
        scores[source] = None
        if len(subset) == prepared.total_per_source and counts[source] == len(subset):
            truth = np.array([row["true_p"] for row in subset])
            pred = np.array([row["predicted_p"] for row in subset])
            denominator = np.square(truth - truth.mean()).sum()
            if denominator > 0:
                value = 1 - np.square(pred - truth).sum() / denominator
                if np.isfinite(value):
                    scores[source] = float(value)
    eligible = finite and all(scores[source] is not None for source in SOURCES)
    return dict(score=float(np.mean(list(scores.values()))) if eligible else None,
                source_r2=scores, valid_per_source=counts, total_per_source=prepared.total_per_source,
                all_finite=finite, eligible_for_selection=eligible, rows=rows)


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def axes_and_correlations(ae, norm, dim, dev_data, dev_target):
    cal_sims, calibration = split(ae, norm, "calibration", 51, dim)
    cal_target = M.prepare(ae, norm, cal_sims)
    answer = {}
    for source in SOURCES:
        indices = [i for i, key in enumerate(calibration["identity"]) if key[0] == source]
        order = sorted(indices, key=lambda i: (cal_target.networks[i].true_p, calibration["identity"][i][1]))
        low, high = order[:5], order[-5:]
        answer[source] = {"low_ids": [calibration["identity"][i][1] for i in low],
                          "high_ids": [calibration["identity"][i][1] for i in high]}
        evaluation_indices = [i for i, key in enumerate(dev_data["identity"]) if key[0] == source]
        truth = [dev_target.networks[i].true_p for i in evaluation_indices]
        for frame in (0, 50):
            axis = (calibration["z"][high, frame].mean(0) - calibration["z"][low, frame].mean(0)).numpy()
            length = np.linalg.norm(axis)
            if not np.isfinite(length) or length <= 0:
                raise ValueError("Undefined calibration centroid axis")
            axis /= length
            projected = dev_data["z"][evaluation_indices, frame].numpy() @ axis
            answer[source][str(frame)] = dict(axis=axis.tolist(), pearson_r=correlation(projected, truth),
                                               valid=len(truth), total=len(evaluation_indices))
    return answer


def main(seed, arm, dim):
    if seed not in P["seeds"] or arm not in P["arms"] or dim not in P["dimensions"]:
        raise ValueError((seed, arm, dim))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    folder = OUT / f"{arm}{dim}_s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    prop = folder / "propagator"
    prop.mkdir()
    ae, norm, warm_receipt, checkpoint = warm(seed, arm, dim)
    if next(ae.parameters()).dtype != torch.float32 or next(ae.parameters()).device.type != "cpu":
        raise ValueError("Warm AE must be CPU float32")
    recipe = dict(seed=seed, arm=arm, dim=dim, host=platform.node(), python=sys.executable,
                  pid=os.getpid(), torch=torch.__version__, protocol_sha256=J.sha(CODE / "capacity_protocol.json"),
                  code_sha256=J.sha(Path(__file__)), warm_checkpoint=str(checkpoint),
                  warm_checkpoint_sha256=J.sha(checkpoint), warm_receipt=warm_receipt,
                  response_informed_selection=True)
    J.dump(folder / "recipe.json", recipe)
    _, training = split(ae, norm, "train", 500, dim)
    stats = statistics(training, dim)
    val_sims, validation = split(ae, norm, "validation", 51, dim)
    val_target = M.prepare(ae, norm, val_sims)
    R._seed_all(seed)
    model = R.DeltaLatentDynamicsMLP(dim, 64, context_dim=16, graph_context_dim=16,
                                     context_include_temperature=False, context_pool_mode="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best, chosen, history = -float("inf"), -1, []
    for number in range(201):
        item = {"epoch": number}
        if number:
            item["train"] = epoch(model, optimizer, training, stats, dim)
        if number % 2 == 0:
            estimate = rollout(model, validation, stats, 51, dim)
            item["validation"] = physical_score(val_target, estimate, dim)
            item["one_step"] = one_step(model, validation, stats)
            assessment = item["validation"]
            if assessment["eligible_for_selection"] and assessment["score"] > best + 1e-4:
                best, chosen = assessment["score"], number
                J.save(prop / "best.pt", dict(epoch=number, model_state_dict=model.state_dict(),
                    stats=stats, ae=recipe["warm_checkpoint_sha256"],
                    warm_checkpoint_sha256=recipe["warm_checkpoint_sha256"],
                    protocol_sha256=recipe["protocol_sha256"], validation=assessment))
        history.append(R._json_finite(item))
        J.dump(prop / "history.json", history)
        if number % 2 == 0:
            print(folder.name, number, item["validation"]["source_r2"], chosen, flush=True)
        if number % 2 == 0 and chosen >= 0 and number - chosen >= 20:
            break
    if chosen < 0:
        raise ValueError("No fully valid validation epoch")
    selected = torch.load(prop / "best.pt", map_location="cpu", weights_only=False)
    if selected["epoch"] != chosen or selected["ae"] != recipe["warm_checkpoint_sha256"]:
        raise ValueError("Selected propagator mismatch")
    J.save(prop / "selected_propagator.pt", selected)
    model.load_state_dict(selected["model_state_dict"])
    model.eval().requires_grad_(False)
    J.dump(prop / "selection.json", dict(selected_epoch=chosen, selected_score=best,
        selected_propagator_sha256=J.sha(prop / "selected_propagator.pt"),
        ae_selected_sha256=recipe["warm_checkpoint_sha256"],
        history=J.sha(prop / "history.json"), response_informed_selection=True,
        validation=selected["validation"]))
    J.load_split.cache_clear()
    dev_sims, development = split(ae, norm, "evaluation", 51, dim)
    dev_target = M.prepare(ae, norm, dev_sims)
    predicted = rollout(model, development, selected["stats"], 51, dim)
    reconstruction = physical_score(dev_target, development["z"], dim)
    autonomous = physical_score(dev_target, predicted, dim)
    associations = axes_and_correlations(ae, norm, dim, development, dev_target)
    J.save(folder / "development.pt", dict(identity=development["identity"], observed=development["z"],
                                            predicted=predicted))
    J.dump(folder / "summary.json", dict(recipe_sha256=J.sha(folder / "recipe.json"),
        selection_sha256=J.sha(prop / "selection.json"), seed=seed, arm=arm, dim=dim,
        split={"train": "0–19,40–59", "validation": "20–39", "calibration": "60–79",
               "development": "80–119", "final_test": "unopened"},
        estimator="Physical fixed q=.1 boundary OLS10–50 with frame-zero spans; all 40 per source required",
        reconstruction=reconstruction, autonomous_rollout=autonomous, associations=associations,
        development_sha256=J.sha(folder / "development.pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=P["seeds"])
    parser.add_argument("arm", choices=P["arms"])
    parser.add_argument("dim", type=int, choices=P["dimensions"])
    args = parser.parse_args()
    main(args.seed, args.arm, args.dim)
