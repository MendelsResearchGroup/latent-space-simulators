"""Two-frame direct normalized-acceleration GNN pilot."""
from __future__ import annotations

import copy
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN


def raw_edges_all(record: dict) -> torch.Tensor:
    src, dst = record["edge_index"]
    positions = record["positions"][1:499]
    reference = record["positions"][0]
    box = record["box0"]
    refvec = C.periodic(reference[dst]-reference[src], box)
    curvec = C.periodic(positions[:, dst]-positions[:, src], box)
    refvec = refvec.expand(len(positions), -1, -1)
    reflen = torch.linalg.vector_norm(refvec, dim=-1, keepdim=True)
    curlen = torch.linalg.vector_norm(curvec, dim=-1, keepdim=True)
    stiff = record["stiffness"].reshape(1, -1, 1).expand(len(positions), -1, -1)
    return torch.cat((refvec, curvec, reflen, curlen, curlen-reflen, stiff,
                      torch.ones_like(stiff), torch.zeros_like(stiff)), dim=-1)


def statistics(records: list[dict]) -> dict:
    node_sum = torch.zeros(6, dtype=torch.float64)
    node_sq = torch.zeros_like(node_sum)
    edge_sum = torch.zeros(10, dtype=torch.float64)
    edge_sq = torch.zeros_like(edge_sum)
    acc_sum = torch.zeros(2, dtype=torch.float64)
    acc_sq = torch.zeros_like(acc_sum)
    node_count = edge_count = acc_count = 0
    for r in records:
        positions = r["positions"]
        ref = positions[0]
        current = positions[1:499]
        previous = positions[:498]
        node = torch.cat((r["ref_physical"].expand(len(current), -1, -1),
                          current-ref, current-previous), dim=-1).double()
        accel = (positions[2:500]-2*current+previous).double()
        edges = raw_edges_all(r).double()
        node_sum += node.sum((0, 1)); node_sq += node.square().sum((0, 1))
        edge_sum += edges.sum((0, 1)); edge_sq += edges.square().sum((0, 1))
        acc_sum += accel.sum((0, 1)); acc_sq += accel.square().sum((0, 1))
        node_count += node.shape[0]*node.shape[1]
        edge_count += edges.shape[0]*edges.shape[1]
        acc_count += accel.shape[0]*accel.shape[1]
    def moments(total, squared, count):
        mean = total/count
        std = (squared/count-mean.square()).clamp_min(1e-12).sqrt()
        return mean.float(), std.float()
    nm, ns = moments(node_sum, node_sq, node_count)
    em, es = moments(edge_sum, edge_sq, edge_count)
    am, ass = moments(acc_sum, acc_sq, acc_count)
    # Each undirected spring is materialized in both directions; means of its
    # signed reference/current displacement vectors are exactly zero.
    em[:4] = 0
    es[:4] = (edge_sq[:4]/edge_count).clamp_min(1e-12).sqrt().float()
    es[8:] = 1
    return {"node_mean": nm, "node_std": ns, "edge_mean": em, "edge_std": es,
            "acc_mean": am, "acc_std": ass,
            "counts": {"nodes": node_count, "edges_undirected": edge_count,
                       "acceleration_nodes": acc_count}}


def pack(records: list[dict], examples: list[tuple[int, int]], stats: dict,
         positions_override: list[tuple[torch.Tensor, torch.Tensor]] | None = None):
    nodes, edges, edge_indices, targets, batch = [], [], [], [], []
    total = 0
    for k, (i, t) in enumerate(examples):
        record = records[i]
        if positions_override is None:
            previous, current = record["positions"][t-1], record["positions"][t]
        else:
            previous, current = positions_override[k]
        node = (C.node_features(record, previous, current)-stats["node_mean"])/stats["node_std"]
        edge = (C.edge_features(record, current)-stats["edge_mean"])/stats["edge_std"]
        nodes.append(node)
        edges.append(edge)
        edge_indices.append(record["edge_index"]+total)
        batch.append(torch.full((len(node),), k, dtype=torch.long))
        if positions_override is None:
            target = record["positions"][t+1]-2*current+previous
            targets.append((target-stats["acc_mean"])/stats["acc_std"])
        total += len(node)
    return (torch.cat(nodes), torch.cat(edges), torch.cat(edge_indices, 1),
            torch.cat(batch), torch.cat(targets) if targets else None,
            [len(records[i]["positions"][0]) for i,_ in examples])


def predict(model, stats: dict, packed):
    nodes, edges, index, batch, _, sizes = packed
    standardized = model(nodes, edges, index)
    return standardized*stats["acc_std"]+stats["acc_mean"]


@torch.no_grad()
def validate(model, stats: dict, records: list[dict]) -> tuple[float, dict]:
    model.eval()
    source_scores = {name: [] for name in C.PROTOCOL["sources"]}
    for i, record in enumerate(records):
        errors = []
        for start in range(0, len(C.VAL_TIMES), 32):
            times = C.VAL_TIMES[start:start+32]
            packed = pack(records, [(i,t) for t in times], stats)
            acceleration = predict(model, stats, packed)
            n = len(record["positions"][0])
            acceleration = acceleration.reshape(len(times), n, 2)
            current = record["positions"][list(times)]
            previous = record["positions"][[t-1 for t in times]]
            predicted = 2*current-previous+acceleration
            true = record["positions"][[t+1 for t in times]]
            errors.extend(((predicted-true)*record["half"]).square().mean((1,2)).tolist())
        source_scores[record["source"]].append(float(np.mean(errors)))
    per_source = {name: float(np.mean(values)) for name,values in source_scores.items()}
    return float(np.mean(list(per_source.values()))), per_source


@torch.no_grad()
def rollout(model, stats: dict, record: dict) -> torch.Tensor:
    # The inference record physically contains no frames after the two observed ones.
    seed = dict(record)
    seed["positions"] = record["positions"][:2]
    path = [seed["positions"][0], seed["positions"][1]]
    for t in range(1, 200):
        packed = pack([seed], [(0,t)], stats, [(path[-2], path[-1])])
        acceleration = predict(model, stats, packed)
        path.append(2*path[-1]-path[-2]+acceleration)
    return torch.stack(path)


@torch.no_grad()
def evaluate(model, stats: dict, manifest: dict, split: dict, folder: Path) -> None:
    model.eval()
    paths = []
    for sim in C.development_sims(manifest, split):
        record = C.prepare_record(sim)
        predicted = rollout(model, stats, record)
        truth = C.physical_truth(record)
        prediction = C.physical_xy(record, predicted)
        prediction[:2] = truth[:2]
        paths.append((record, truth, prediction))
    C.assert_baseline_truth_parity(paths)
    C.score_paths(folder/"direct", "direct", paths)


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    C.seed_everything(123)
    _, manifest, split, train_sims, val_sims = C.load_inputs()
    folder = C.OUT/"direct"
    folder.mkdir(exist_ok=False)
    C.dump(folder/"recipe.json", {"protocol_sha256": C.sha(C.CODE/"protocol.json"),
        "code_manifest_sha256": C.sha(C.CODE/"manifest.json"),
        "baseline_ae_sha256": C.PROTOCOL["baseline_ae_sha256"],
        "data_manifest_sha256": C.sha(C.ROOT/C.PROTOCOL["data_manifest"]),
        "split_sha256": C.sha(C.ROOT/C.PROTOCOL["split"]), "job_id": os.environ.get("PBS_JOBID"),
        "seed": 123, "model": "normalized_acceleration_gnn_hidden64_steps4",
        "train_transition_times": [1,498], "train_passes": 60, "batch_graphs": 32,
        "validation_times": C.VAL_TIMES, "response_training_or_selection": False,
        "final_test_used": False})
    train, val = C.prepare_records(train_sims), C.prepare_records(val_sims)
    stats = statistics(train)
    # Signed vector channels must remain exactly antisymmetric on edge reversal.
    sample = C.edge_features(train[0], train[0]["positions"][1])
    forward = (sample-stats["edge_mean"])/stats["edge_std"]
    backward = (sample*torch.tensor([-1.]*4+[1.]*6)-stats["edge_mean"])/stats["edge_std"]
    assert torch.allclose(forward[:, :4], -backward[:, :4], atol=1e-6)
    model = NormalizedAccelerationGNN(node_dim=6, edge_dim=10, hidden_dim=64, steps=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i,t) for i in range(40) for t in range(1,499)]
    assert len(rows) == 40*498
    history, best_score, steps = [], float("inf"), 0
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start+32]
            packed = pack(train, part, stats)
            target = packed[4]
            prediction = model(packed[0], packed[1], packed[2])
            loss = (prediction-target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(part)
        score, sources = validate(model, stats, val)
        history.append({"epoch": epoch, "optimizer_steps": steps,
                        "train_standardized_acceleration_mse": total/len(rows),
                        "val_physical_next_position_mse": score,
                        **{f"val_{name}": value for name,value in sources.items()}})
        pd.DataFrame(history).to_csv(folder/"history.csv", index=False)
        print("direct", epoch, score, flush=True)
        if score < best_score-1e-8:
            best_score, best_epoch = score, epoch
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                "normalizers": stats, "selected_epoch": best_epoch,
                "validation_mse": best_score}, folder/"model.pt")
    selected = torch.load(folder/"model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model_state_dict"])
    C.dump(folder/"fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_mse": best_score,
        "optimizer_steps": steps, "checkpoint_sha256": C.sha(folder/"model.pt"),
        "trained_parameter_count": sum(p.numel() for p in model.parameters()),
        "normalizer_counts": stats["counts"], "fit_wall_seconds": time.monotonic()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train, val
    evaluate(model, stats, manifest, split, folder)
    C.dump(folder/"completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": C.sha(folder/"model.pt"), "development_ids": split["development_ids"],
        "horizons": C.HORIZONS, "modes": ["direct"], "final_test_used": False,
        "total_wall_seconds": time.monotonic()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
