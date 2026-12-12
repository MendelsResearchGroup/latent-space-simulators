"""Paired expansion of the existing thermal spatial-JEPA encoder."""
import copy
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V

J = V.J
CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "protocol.json").read_text())
OUT = J.ROOT / "notebooks/results" / "jepa_width_v1_r1"
BASE = OUT.parent / "paper_spatial_jepa_evidence_v2"


def expand(warm, seed):
    """Preserve the warm function while letting two additional outputs specialize."""
    torch.manual_seed(seed)
    model = J.make_canonical_autoencoder(pos_dim=2, node_feature_dim=2, edge_feature_dim=4,
        reconstruction_dim=2, config=J.CanonicalDynamicsConfig(latent_dim=4))
    new = model.state_dict()
    with torch.no_grad():
        for name, weight in warm.state_dict().items():
            if name == "decoder_token_proj.weight":
                new[name].zero_()
                new[name][:, :2].copy_(weight)
            elif name in {"pool.tokens_20_to_latent." + suffix for suffix in
                          ("queries", "value_proj.weight", "value_proj.bias")}:
                new[name][:2].copy_(weight)
            else:
                new[name].copy_(weight)
    model.load_state_dict(new, strict=True)
    model.edge_reverse_offset.copy_(warm.edge_reverse_offset)
    model.ref_edge_reverse_offset.copy_(warm.ref_edge_reverse_offset)
    for module in (model.ref_node_in, model.ref_edge_in):
        module.requires_grad_(False)
    V.S.widen_node_input(model)
    return model.to(next(warm.parameters()).device)


class Predictor(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 4))

    def forward(self, z, context, scale):
        return super().forward(torch.cat([z / scale, context], -1))


@torch.no_grad()
def encode(model, norm, sims, static, frames, R):
    model.eval()
    records = []
    for i, sim in enumerate(sims):
        chunks = []
        for first in range(0, frames, 32):
            rows = [(i, t) for t in range(first, min(first+32, frames))]
            batch = J.pack(sims, rows)
            node = (batch["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
            edge = (batch["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
            masked = torch.cat((node, torch.zeros_like(node[:, :1])), -1)
            z, _ = V.B.encode(model, masked, static[i].repeat(len(rows), 1), edge,
                              batch["edge_index"], batch["batch"], len(rows))
            chunks.append(z.cpu())
        h0 = static[i].cpu()
        item = dict(source=sim[0].source_name, trajectory_id=int(sim[0].source_sim_id),
                    z=torch.cat(chunks), context=h0.mean(0), h0=h0)
        if frames == 201:
            record = R.M.prepare_record(sim)
            record.update(h0=h0, positions=record["positions"][:frames])
            item["record"] = record
        records.append(item)
    return records


def fit_ae(folder, seed, model, norm, train, val, R):
    train_static = V.prepared(model, norm, train)
    val_static = V.prepared(model, norm, val)
    initial = encode(model, norm, train, train_static[0], 500, R)
    scale = V.train_stats(initial)["z_std"].to(V.DEVICE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    torch.manual_seed(seed)
    predictor = Predictor().to(V.DEVICE)
    rows = [(i, t) for i in range(120) for t in (0, 63, 127, 191, 255, 319, 383, 499)]
    random.Random(seed).shuffle(rows)

    def losses(part, epoch):
        return V.spatial_losses(model, ema, predictor, norm, scale, train,
                                *train_static, part, seed, epoch, "spatial_jepa")[:2]

    with torch.no_grad():
        factors = torch.stack(losses(rows[:64], 0))
    if not torch.isfinite(factors).all() or factors.min() <= 0:
        raise ValueError("Invalid loss scaling")
    J.dump(folder / "scales.json", dict(z_std=scale.tolist(), losses=factors.tolist(), rows=rows[:64]))
    params = [p for p in model.parameters() if p.requires_grad] + list(predictor.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-5, weight_decay=1e-5)
    groups = [[(i, t) for i in range(j*60, (j+1)*60) for t in range(500)] for j in range(2)]
    history = []
    best, selected = float("inf"), -1
    for epoch in range(201):
        total = torch.zeros(2, device=V.DEVICE)
        if epoch:
            model.train()
            for j, group in enumerate(groups):
                random.Random(seed*1000003 + epoch*2 + j).shuffle(group)
            for start in range(0, 30000, 32):
                part = groups[0][start:start+32] + groups[1][start:start+32]
                optimizer.zero_grad(set_to_none=True)
                terms = torch.stack(losses(part, epoch))
                (terms / factors).sum().backward()
                nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                J.update_ema(model, ema)
                total += terms.detach() * len(part)
        row = dict(epoch=epoch, train_losses=(total / 60000).tolist() if epoch else None)
        if epoch % 2 == 0:
            report = V.ae_validation(model, norm, val, *val_static, seed, epoch, folder)
            row["validation"] = report
            if report["score"] < best * (1 - 1e-4):
                best, selected = report["score"], epoch
                J.save(folder / "selected_ae.pt", dict(ae_state_dict=model.state_dict(), epoch=epoch,
                                                       validation_hidden_mse=best))
        history.append(row)
        J.dump(folder / "ae_history.json", history)
        print("AE", seed, epoch, selected, best, flush=True)
        if epoch - selected >= 20:
            break
    path = folder / "selected_ae.pt"
    model.load_state_dict(torch.load(path, map_location=V.DEVICE, weights_only=False)["ae_state_dict"])
    model.eval().requires_grad_(False)
    J.dump(folder / "ae_selected_frozen.json", dict(epoch=selected, sha256=J.sha(path)))
    training = encode(model, norm, train, train_static[0], 500, R)
    validation = encode(model, norm, val, val_static[0], 201, R)
    stats = V.train_stats(training)
    J.save(folder / "train_statistics.pt", stats)
    return training, validation, stats


def verified_json(path, digest):
    if J.sha(path) != digest:
        raise ValueError(f"Changed input {path}")
    return json.loads(path.read_text())


def baseline():
    receipt = verified_json(BASE / "evaluation_completed.json", P["baseline_receipt_sha256"])
    ledger = verified_json(BASE / "frozen_selection_ledger.json", receipt["ledger_sha256"])
    for seed in P["seeds"]:
        label = f"spatial_jepa_s{seed}"
        for stage in ("ae", "prop"):
            if J.sha(V.OUT / label / f"selected_{stage}.pt") != ledger["selections"][label][stage+"_checkpoint_sha256"]:
                raise ValueError(f"2D {label} {stage} checkpoint changed")
    return receipt, ledger["selections"]


def freeze_code(R, prop):
    files = set(CODE.glob("*.py")) | {CODE / "protocol.json", V.CODE / "protocol.json",
            J.CODE / "protocol.json", V.H.CODE / "protocol.json",
            J.ROOT / "src/lss/dynamics/history_graph_propagator.py"}
    for module in [*list(sys.modules.values()), R, R.M, R.L, V.S, V.B, prop]:
        loc = getattr(module, "__file__", None)
        if loc and loc.endswith(".py") and Path(loc).is_absolute() and Path(loc).resolve().is_relative_to(J.ROOT):
            files.add(Path(loc).resolve())
    hashes = {}
    for path in sorted(files):
        name = path.relative_to(J.ROOT)
        target = OUT / "source_snapshot" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
        hashes[str(name)] = J.sha(target)
    J.dump(OUT / "recipe.json", dict(protocol=P, hashes=hashes, pid=os.getpid(), host=platform.node(),
           environment=sys.executable, python=sys.version, torch=torch.__version__,
           gpu=torch.cuda.get_device_name(0), cpu_threads=torch.get_num_threads()))
    return hashes


def verify_code(hashes):
    for name, digest in hashes.items():
        if J.sha(J.ROOT / name) != digest:
            raise ValueError(f"Study code changed: {name}")


def paired_scores(summaries, receipt, selections):
    rows = []
    for mode, tables in summaries.items():
        path = BASE / f"heldout_{mode}_source_horizon.csv"
        if J.sha(path) != receipt[mode + "_summary_sha256"]:
            raise ValueError("2D scores changed")
        old = pd.read_csv(path)
        for seed, table in tables.items():
            label = f"spatial_jepa_s{seed}"
            key = selections[label]["ae_checkpoint_sha256"] if mode == "ae" else label
            pair = table.merge(old.loc[old.label == key], how="inner", on=["source", "horizon"],
                               suffixes=("_4d", "_2d"), validate="one_to_one")
            if len(pair) != 8 or not (pair[["total_4d", "total_2d"]] == 100).all().all():
                raise ValueError("Incomplete comparison")
            rows.append(pair.assign(seed=seed, mode=mode, delta=pair.p_ratio_r2_4d-pair.p_ratio_r2_2d))
    scores = pd.concat(rows, ignore_index=True)
    scores.to_csv(OUT / "paired.csv", index=False)
    scores.groupby(["mode", "source", "horizon"]).agg(
        mean_2d=("p_ratio_r2_2d", "mean"), sd_2d=("p_ratio_r2_2d", "std"),
        mean_4d=("p_ratio_r2_4d", "mean"), sd_4d=("p_ratio_r2_4d", "std"),
        paired_mean=("delta", "mean"), paired_sd=("delta", "std"), n_pairs=("delta", "count"),
        valid_4d=("valid_4d", "sum"), total_4d=("total_4d", "sum"),
        valid_2d=("valid_2d", "sum"), total_2d=("total_2d", "sum")).to_csv(OUT / "summary.csv")


def main():
    from . import propagate
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=False)
    R = V.H.frozen_modules()
    hashes = freeze_code(R, propagate)
    receipt, selections = baseline()
    warm, norm = J.warm_model()
    norm_cpu = {k: v.cpu() for k, v in norm.items()}
    train, train_hash = J.load_raw(0, 59)
    val, val_hash = J.load_raw(60, 99)
    inputs = {"train": train_hash, "validation": val_hash}
    if inputs != verified_json(V.OUT / "spatial_jepa_s123/raw_trajectory_hashes.json",
                              "dc03ad68f452e0b036b5799f599f4da6d3d76e4f76595581812165c0fbfc69e8"):
        raise ValueError("2D and 4D input identities differ")
    J.dump(OUT / "inputs.json", inputs)
    models, frozen = {}, {}
    for seed in P["seeds"]:
        verify_code(hashes)
        folder = OUT / f"seed{seed}"
        folder.mkdir()
        print("Fitting paired expansion", seed, flush=True)
        ae = expand(warm, seed)
        training, validation, stats = fit_ae(folder, seed, ae, norm, train, val, R)
        V.ae_reconstruction(ae.cpu(), norm_cpu, validation, folder)
        model = propagate.fit(folder, seed, training, validation, stats, ae, norm_cpu, R)
        models[seed] = (ae, model, stats)
        frozen[seed] = {name: J.sha(folder / name) for name in
                        ("selected_ae.pt", "selected_prop.pt", "train_statistics.pt")}
    del train, val
    verify_code(hashes)
    J.dump(OUT / "frozen_before_evaluation.json", frozen)
    expected = verified_json(BASE / "heldout_raw_hashes.json", receipt["raw_hashes_sha256"])
    dev, dev_hash = J.load_raw(100, 199)
    for source, records in dev_hash.items():
        for ident, entry in records.items():
            if entry["sha256"] != expected[source][ident]["sha256"]:
                raise ValueError("Development data changed")
    J.dump(OUT / "development_inputs.json", dev_hash)
    summaries = {"ae": {}, "rollout": {}}
    for seed, (ae, model, stats) in models.items():
        folder = OUT / f"seed{seed}"
        for name, digest in frozen[seed].items():
            if J.sha(folder / name) != digest:
                raise ValueError("Frozen files changed")
        target = folder / "development"
        target.mkdir()
        static = J.static_h0(ae.to(V.DEVICE), norm, dev)
        records = encode(ae, norm, dev, static, 201, R)
        V.ae_reconstruction(ae.cpu(), norm_cpu, records, target)
        summaries["ae"][seed] = pd.read_csv(target / "ae_reconstruction_source_horizon.csv")
        paths = propagate.rollout_paths(model, records, stats, ae, norm_cpu, R)
        rows, table = R.score_physical_paths(paths, V.HORIZONS)
        rows.to_csv(target / "rollout_per_network.csv", index=False)
        table.to_csv(target / "rollout_source_horizon.csv", index=False)
        summaries["rollout"][seed] = table
    paired_scores(summaries, receipt, selections)
    J.dump(OUT / "completed.json", {name: J.sha(OUT/name) for name in
           ("recipe.json", "frozen_before_evaluation.json", "paired.csv", "summary.csv")})


if __name__ == "__main__":
    main()
