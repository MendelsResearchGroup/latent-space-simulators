"""Frozen-AE, one-step latent-delta arm of the matched two-frame pilot."""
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
from lss.dynamics.simulation import batch_delta_graphs, compact_reference_edge_features, reference_positions_for_model
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator


@torch.no_grad()
def static_reference(ae, norm: dict, sim: list) -> torch.Tensor:
    ref = sim[0]
    ref_pos = reference_positions_for_model(ref, pos_dim=2, device="cpu")
    attr = compact_reference_edge_features(ref, pos_dim=2, device="cpu")
    h0 = ae.encode_reference_graph(ref_pos,
        (attr-norm["ref_edge_mean"])/norm["ref_edge_std"], ref.edge_index.long())
    assert h0.shape == (len(ref.x), 16)
    return h0.detach()


@torch.no_grad()
def encode_times(ae, norm: dict, sim: list, times: list[int]) -> torch.Tensor:
    output = []
    for start in range(0, len(times), 32):
        part = times[start:start+32]
        packed = batch_delta_graphs([sim], [(0,t) for t in part], pos_dim=2,
            device="cpu", node_feature_mode="normalized_delta", edge_mode="compact_stored")
        z, _ = ae.encode(
            (packed["node_feature"]-norm["node_feature_mean"])/norm["node_feature_std"],
            packed["ref_pos"],
            (packed["edge_attr"]-norm["edge_mean"])/norm["edge_std"],
            (packed["ref_edge_attr"]-norm["ref_edge_mean"])/norm["ref_edge_std"],
            packed["edge_index"], packed["batch"])
        output.append(z.detach())
    return torch.cat(output)


@torch.no_grad()
def decode_many(ae, norm: dict, record: dict, z: torch.Tensor) -> torch.Tensor:
    h0 = record["h0"]
    nodes = h0.shape[0]
    output = []
    for start in range(0, len(z), 32):
        part = z[start:start+32]
        batch = torch.arange(len(part)).repeat_interleave(nodes)
        decoded = ae.decode(part, h0.repeat(len(part), 1), batch).reshape(len(part), nodes, 2)
        displacement = decoded*norm["target_std"] + norm["target_mean"]
        ref = record["positions"][0]
        scale = (ref.amax(0)-ref.amin(0)).clamp_min(1e-6)
        output.append(ref + displacement*scale)
    return torch.cat(output)


def latent_stats(records: list[dict]) -> dict:
    z = torch.cat([r["z"][1:499] for r in records])
    dz = torch.cat([r["z"][2:500]-r["z"][1:499] for r in records])
    context = torch.stack([r["context"] for r in records])
    return {"z_mean": z.mean(0), "z_std": z.std(0).clamp_min(1e-6),
        "dz_mean": dz.mean(0), "dz_std": dz.std(0).clamp_min(1e-6),
        "context_mean": context.mean(0), "context_std": context.std(0).clamp_min(1e-6)}


def next_z(model, stats: dict, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    raw = model((z-stats["z_mean"])/stats["z_std"],
                (context-stats["context_mean"])/stats["context_std"])
    return z + raw*stats["dz_std"]+stats["dz_mean"]


@torch.no_grad()
def validate(model, ae, norm: dict, stats: dict, records: list[dict]) -> tuple[float, dict]:
    model.eval()
    totals = {name: [] for name in C.PROTOCOL["sources"]}
    for record in records:
        z = record["z"]
        times = torch.tensor(C.VAL_TIMES)
        predicted_z = next_z(model, stats, z, record["context"].expand(len(z), -1))
        predicted = decode_many(ae, norm, record, predicted_z)
        true = record["positions"][times+1]
        mse = ((predicted-true)*record["half"]).square().mean(dim=(1,2))
        totals[record["source"]].append(float(mse.mean()))
    source = {name: float(np.mean(values)) for name,values in totals.items()}
    return float(np.mean(list(source.values()))), source


@torch.no_grad()
def evaluate(ae, norm: dict, model, stats: dict, manifest: dict, split: dict, folder: Path) -> None:
    model.eval()
    paths = {"latent": [], "constant_velocity": [], "ae_reconstruction": []}
    for sim in C.development_sims(manifest, split):
        record = C.prepare_record(sim)
        record["h0"] = static_reference(ae, norm, sim)
        record["context"] = record["h0"].mean(0)
        z1 = encode_times(ae, norm, sim, [1])[0]
        predicted_z = [z1]
        for _ in range(2, 201):
            predicted_z.append(next_z(model, stats, predicted_z[-1].unsqueeze(0),
                         record["context"].unsqueeze(0)).squeeze(0))
        decoded = decode_many(ae, norm, record, torch.stack(predicted_z[1:]))
        autonomous = torch.cat((record["positions"][:2], decoded), dim=0)
        assert autonomous.shape[0] == 201
        z_all = encode_times(ae, norm, sim, list(range(201)))
        recon = decode_many(ae, norm, record, z_all)
        time = torch.arange(201, dtype=torch.float32).reshape(-1,1,1)
        constant = record["positions"][0] + time*(record["positions"][1]-record["positions"][0])
        truth = C.physical_truth(record)
        for mode, estimated in (("latent", autonomous), ("constant_velocity", constant),
                                ("ae_reconstruction", recon)):
            prediction = C.physical_xy(record, estimated)
            if mode != "ae_reconstruction":
                prediction[:2] = truth[:2]
            paths[mode].append((record, truth, prediction))
    C.assert_baseline_truth_parity(paths["latent"])
    for mode, rows in paths.items():
        C.score_paths(folder / mode, mode, rows)


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    C.seed_everything(123)
    base, manifest, split, train_sims, val_sims = C.load_inputs()
    ae, norm = C.load_ae()
    folder = C.OUT / "latent"
    folder.mkdir(exist_ok=False)
    C.dump(folder / "recipe.json", {"protocol_sha256": C.sha(C.CODE/"protocol.json"),
        "code_manifest_sha256": C.sha(C.CODE/"manifest.json"),
        "baseline_ae_sha256": C.PROTOCOL["baseline_ae_sha256"],
        "data_manifest_sha256": C.sha(C.ROOT/C.PROTOCOL["data_manifest"]),
        "split_sha256": C.sha(C.ROOT/C.PROTOCOL["split"]), "job_id": os.environ.get("PBS_JOBID"),
        "seed": 123, "model": "deltaMLP64", "train_transition_times": [1,498],
        "train_passes": 60, "batch_graphs": 32, "validation_times": C.VAL_TIMES,
        "response_training_or_selection": False, "final_test_used": False})
    train_records, val_records = C.prepare_records(train_sims), C.prepare_records(val_sims)
    for sims, records, times in ((train_sims, train_records, list(range(500))),
                                 (val_sims, val_records, list(C.VAL_TIMES))):
        for sim, record in zip(sims, records):
            record["h0"] = static_reference(ae, norm, sim)
            record["context"] = record["h0"].mean(0)
            record["z"] = encode_times(ae, norm, sim, times)
    stats = latent_stats(train_records)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    model.train()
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
            z = torch.stack([train_records[i]["z"][t] for i,t in part])
            dz = torch.stack([train_records[i]["z"][t+1]-train_records[i]["z"][t] for i,t in part])
            context = torch.stack([train_records[i]["context"] for i,t in part])
            target = (dz-stats["dz_mean"])/stats["dz_std"]
            prediction = model((z-stats["z_mean"])/stats["z_std"],
                               (context-stats["context_mean"])/stats["context_std"])
            loss = (prediction-target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(part)
        score, sources = validate(model, ae, norm, stats, val_records)
        history.append({"epoch": epoch, "optimizer_steps": steps, "train_standardized_delta_mse": total/len(rows),
                        "val_physical_next_position_mse": score,
                        **{f"val_{name}": value for name,value in sources.items()}})
        pd.DataFrame(history).to_csv(folder/"history.csv", index=False)
        print("latent", epoch, score, flush=True)
        if score < best_score-1e-8:
            best_score, best_epoch = score, epoch
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()),
                "latent_stats": stats, "selected_epoch": best_epoch, "validation_mse": best_score},
                folder/"model.pt")
    selected = torch.load(folder/"model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model_state_dict"])
    C.dump(folder/"fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_mse": best_score,
        "optimizer_steps": steps, "checkpoint_sha256": C.sha(folder/"model.pt"),
        "frozen_ae_sha256": C.sha(C.ROOT/C.PROTOCOL["baseline_ae"]),
        "parameter_counts": {"frozen_ae": sum(p.numel() for p in ae.parameters()),
                             "trained_delta_mlp": sum(p.numel() for p in model.parameters())},
        "fit_wall_seconds": time.monotonic()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train_records, val_records
    evaluate(ae, norm, model, stats, manifest, split, folder)
    C.dump(folder/"completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": C.sha(folder/"model.pt"), "development_ids": split["development_ids"],
        "horizons": C.HORIZONS, "modes": ["latent", "constant_velocity", "ae_reconstruction"],
        "final_test_used": False, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
