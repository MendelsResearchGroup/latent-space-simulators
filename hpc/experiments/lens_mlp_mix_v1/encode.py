"""Encode two thermal realizations with the frozen spatial paper autoencoder."""
from __future__ import annotations

import platform
import json
import time
import sys
from pathlib import Path

import torch

from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V
from auxetic.compression import compression_dump_to_trajectory
from lss import data


BASES = (104730, 224738)
REPEATS = V.ROOT / "notebooks/results/lens_mlp_mix_v1/repeats"
PARITY_FRAMES = (0, 1, 50, 200, 499)
BATCH = 16


def _trajectory(path: Path, original: list, source: str, ident: int) -> list:
    """Use the same raw-dump conversion and paper preprocessing as the source data."""
    sim = compression_dump_to_trajectory(
        path, original[0], temperature=float(original[0].temperature_K),
        frame_count=500, frame_selection="first",
    )
    if len(sim) != 500 or any(int(g.time) != 200 * t for t, g in enumerate(sim)):
        raise ValueError(f"Wrong 500-frame/200-step cadence: {path}")
    data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    data.tag_simulation_source(sim, source)
    for frame in sim:
        frame.source_sim_id = ident
    ref = sim[0]
    if not torch.isfinite(ref.x).all() or not torch.isfinite(ref.edge_attr).all():
        raise ValueError(f"Nonfinite reference geometry: {path}")
    return sim


def _original_inputs(source: str, ident: int):
    raw = V.J.source_dir(source) / f"network_{ident:05d}.pt"
    original = torch.load(raw, map_location="cpu", weights_only=False)
    if len(original) < 500:
        raise ValueError(f"Original trajectory is incomplete: {raw}")
    if any(int(g.time) != 200 * t for t, g in enumerate(original[:500])):
        raise ValueError(f"Original cadence changed: {raw}")
    # The converter needs only the physical reference topology and stiffness.
    original = [original[0]]
    dump = raw.parent.parent / "runs" / f"network_{ident:05d}" / "trajectory.lammpstrj"
    network = dump.parent / "network.lmp"
    return original, raw, dump, network


def _batch(models, norm, sim, frames):
    """Pack current graph features only once for all frozen AE checkpoints."""
    values = {seed: [] for seed in models}
    refs = {seed: V.J.static_h0(ae, norm, [sim])[0] for seed,ae in models.items()}
    assert all(torch.equal(sim[0].edge_index, sim[t].edge_index) for t in frames)
    for start in range(0,len(frames),BATCH):
        rows = [(0,t) for t in frames[start:start+BATCH]]
        packed = V.J.pack([sim],rows)
        node = (packed["node_feature"]-norm["node_feature_mean"])/norm["node_feature_std"]
        edge = (packed["edge_attr"]-norm["edge_mean"])/norm["edge_std"]
        flagged = torch.cat((node,torch.zeros_like(node[:,:1])),-1)
        for seed, ae in models.items():
            z, _ = V.B.encode(ae,flagged,refs[seed].repeat(len(rows),1),edge,
                              packed["edge_index"],packed["batch"],len(rows))
            values[seed].append(z)
    result = {}
    for seed, parts in values.items():
        z = torch.cat(parts).cpu()
        h = refs[seed].cpu()
        assert z.shape == (len(frames),2) and torch.isfinite(z).all() and torch.isfinite(h).all()
        result[seed] = (z,h.mean(0),h)
    return result


@torch.inference_mode()
def prepare_all(folder):
    from hpc.experiments.lens_mlp_mix_v1 import train as T
    folder.mkdir()
    start = time.monotonic()
    models, samples, hashes = {}, {}, {}
    for seed in T.SEEDS:
        ae, norm, train, val, meta = T.load_original(seed)
        models[seed] = ae
        hashes[seed] = meta["selected_ae_sha256"]
        samples[seed] = {r["source"]:r for r in train if r["trajectory_id"] == 0}
    # All AEs share the fixed normalizers of the same warm pretraining checkpoint.
    provenance = dict(host=platform.node(), python=sys.executable, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), code_sha256=V.J.sha(Path(__file__)),
        paper_runner_sha256=V.J.sha(Path(V.__file__)), ae_sha256=hashes,
        seed_bases=BASES, frames=500, md_steps_between_frames=200,records=[])
    parity = []
    for source in V.SOURCES:
        original, raw, dump, _ = _original_inputs(source,0)
        sim = _trajectory(dump,original,source,0)
        for seed,(z,c,h) in _batch(models,norm,sim,PARITY_FRAMES).items():
            r = samples[seed][source]
            errors = [(z-r["z"][list(PARITY_FRAMES)]).abs().max().item(),
                      (c-r["context"]).abs().max().item(), (h-r["h0"]).abs().max().item()]
            parity.append(dict(source=source,seed=seed,frames=PARITY_FRAMES,errors_z_c_h=errors))
    V.J.dump(folder/"parity.json",parity)
    assert max(max(p["errors_z_c_h"]) for p in parity)<1e-4
    print("Thermal conversion parity passed",flush=True)
    results = {s:[] for s in T.SEEDS}
    originals = {}
    for base in BASES:
        for item in train:
            source, ident = item["source"],int(item["trajectory_id"])
            if (source,ident) not in originals:
                originals[source,ident] = _original_inputs(source,ident)
            original,raw,_,network = originals[source,ident]
            thermal = base+ident
            run = REPEATS/source/f"network_{ident:05d}"/f"seed_{thermal}"
            receipt = json.loads((run/"receipt.json").read_text())
            traj = run/"trajectory.lammpstrj"
            assert receipt["status"]=="completed" and receipt["seed"]==thermal
            assert receipt["temperature_K"]==float(original[0].temperature_K)
            assert V.J.sha(network)==V.J.sha(run/"network.lmp")==receipt["network_sha256"]
            assert V.J.sha(traj)==receipt["trajectory_sha256"]
            sim = _trajectory(traj,original,source,ident)
            batch = _batch(models,norm,sim,range(500))
            for seed, (z,c,_) in batch.items():
                results[seed].append(dict(source=source,trajectory_id=ident,z=z,context=c,thermal_seed=thermal))
            provenance["records"].append(dict(source=source,trajectory_id=ident,thermal_seed=thermal,
                raw_pt_sha=V.J.sha(raw),trajectory=str(traj),trajectory_sha=receipt["trajectory_sha256"],
                network_sha=receipt["network_sha256"]))
            print("Encoded",len(provenance["records"]),"/240",round(time.monotonic()-start,2),flush=True)
    provenance["encoded_sha"] = {}
    for seed, values in results.items():
        path = folder/f"s{seed}.pt"
        V.J.save(path,values)
        provenance["encoded_sha"][seed] = V.J.sha(path)
    V.J.dump(folder/"provenance.json",provenance)


def encode_repeats(ae,norm,train,folder):
    """Reuse the same conversion for the five fits, returning the matching latent cache."""
    from hpc.experiments.lens_mlp_mix_v1 import train as T
    cache = T.OUT/"encoded"
    seed = int(folder.name.split("_")[1])
    if seed == T.SEEDS[0]:
        prepare_all(cache)
    receipt = json.loads((cache/"provenance.json").read_text())
    path = cache/f"s{seed}.pt"
    assert V.J.sha(path) == receipt["encoded_sha"][str(seed)]
    assert receipt["ae_sha256"][str(seed)] == json.loads((folder.parent/f"input_{seed}.json").read_text())["selected_ae_sha256"]
    return torch.load(path,map_location="cpu",weights_only=False)
