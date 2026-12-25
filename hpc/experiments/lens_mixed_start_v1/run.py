"""Fixed-weight initialization and rolling-history diagnostic, validation only."""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V

OUT = V.ROOT / "notebooks/results/lens_mixed_start_v1"
SEEDS = (123, 456, 786, 1024, 2048)
ARMS = ("observed3", "observed1", "current_only", "reconstruction")


def decode(ae, norm, rec, z):
    h = rec["h0"].cuda()
    ref = rec["positions"][0].cuda()
    batch = torch.arange(len(z), device="cuda").repeat_interleave(len(h))
    y = ae.decode(z, h.repeat(len(z), 1), batch).reshape(len(z), len(h), 2)
    disp = y * norm["target_std"] + norm["target_mean"]
    return (ref + disp * (ref.amax(0) - ref.amin(0)).clamp_min(1e-6)).cpu()


def forecast(R, model, val, stats, arm):
    n = 3 if arm == "observed3" else 1
    past = torch.stack([v["z"][:n] for v in val]).cuda()
    window = past.expand(-1, 3, -1).contiguous()
    tokens, mask = R.tokens_for(val, list(range(len(val))), train=False)
    mask = mask.cuda()
    context = torch.stack([v["context"] for v in val]).cuda()
    c, encoded = R.context_features(model, context, tokens.cuda(), mask, stats)
    future = []
    for _ in range(n, 201):
        z = R.step(model, window, c, stats, encoded, mask)
        future.append(z)
        if arm == "current_only":
            window = z[:, None].expand(-1, 3, -1).contiguous()
        else:
            window = torch.cat([window[:, 1:], z[:, None]], dim=1)
    return n, torch.stack(future, dim=1)


def evaluate(R, seed):
    folder = V.OUT / f"spatial_jepa_s{seed}"
    ae_info, prop_info = [json.loads((folder / f"{name}_completed.json").read_text())
                          for name in ("ae", "prop")]
    files = {}
    for name in ("selected_ae", "selected_prop", "train_statistics", "validation_cache"):
        path = folder / f"{name}.pt"
        files[name] = V.J.sha(path)
        assert files[name] == (ae_info | prop_info)[name + "_sha256"]
    V.J.dump(OUT / f"inputs_{seed}.json", dict(folder=str(folder), files=files,
              ae_epoch=ae_info["selected_epoch"], prop_epoch=prop_info["selected_epoch"]))

    def load(name):
        return torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)

    val = load("validation_cache")
    assert sorted((x["source"], x["trajectory_id"]) for x in val) == sorted(
        (s, i) for s in V.SOURCES for i in range(60, 100))
    stats = {k: v.cuda() for k, v in load("train_statistics").items() if torch.is_tensor(v)}
    ae, norm = V.J.warm_model()
    V.S.widen_node_input(ae)
    ae.load_state_dict(load("selected_ae")["ae_state_dict"])
    ae.cuda().eval()
    model = R.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(load("selected_prop")["model_state_dict"])
    model.cuda().eval()
    tables, summaries = [], []
    for arm in ARMS:
        if arm == "reconstruction":
            n, z = 0, torch.stack([v["z"][:201] for v in val]).cuda()
        else:
            n, z = forecast(R, model, val, stats, arm)
        paths = []
        for item, latents in zip(val, z):
            rec = item["record"]
            truth = R.M.physical_truth(rec)
            pred = np.concatenate((truth[:n], R.M.physical_xy(rec, decode(ae, norm, rec, latents))))
            paths.append((rec, truth, pred))
        table, summary = R.score_physical_paths(paths, (199, 200))
        temps = {(x["source"], x["trajectory_id"]): float(x["record"]["reference"].temperature_K) for x in val}
        table["temperature_K"] = [temps[s, i] for s, i in zip(table.source, table.trajectory_id)]
        table["finite_path"] = np.repeat([np.isfinite(p).all() for _, _, p in sorted(
            paths, key=lambda a: (a[0]["source"], a[0]["trajectory_id"]))], 2)
        if arm == "observed3":
            archive = folder / "prop_validation" / f"epoch_{prop_info['selected_epoch']:03d}" / "source_horizon.csv"
            old = pd.read_csv(archive).query("horizon == 200").set_index("source")
            now = summary.query("horizon == 200").set_index("source")
            diff = (now.p_ratio_r2 - old.p_ratio_r2).abs()
            print("Archived validation R2 discrepancies", diff.to_dict(), flush=True)
            assert (diff < 0.001).all() and (now.valid == 40).all()
        tables.append(table.assign(seed=seed, arm=arm))
        summaries.append(summary.assign(seed=seed, arm=arm))
        print(seed, arm, summary.query("horizon == 199")[["source", "p_ratio_r2", "p_ratio_mae", "valid", "total"]].to_dict("records"), flush=True)
    pd.concat(tables).to_csv(OUT / f"per_network_{seed}.csv", index=False)
    return pd.concat(summaries)


@torch.inference_mode()
def main():
    start = time.monotonic()
    R = V.H.frozen_modules()
    OUT.mkdir(exist_ok=True)
    assert not (OUT / "protocol.json").exists()
    V.J.dump(OUT / "protocol.json", dict(seeds=SEEDS, arms=ARMS, host=platform.node(),
        python=sys.executable, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        source_sha256={str(p): V.J.sha(Path(p)) for p in [__file__, V.__file__, V.H.__file__, V.J.__file__,
          V.S.__file__, R.__file__, R.M.__file__, sys.modules["scoring"].__file__,
          sys.modules["history_graph_propagator"].__file__, sys.modules["thermal_metric"].__file__]},
        train=[0,59], validation=[60,99], primary_frames=[0,199], archive_check=[0,200],
        selection="Frozen response-informed validation selection, no refitting or held-out access",
        initialization="observed3 uses z0:2, observed1 repeats z0 then rolls, current_only repeats current at every step"))
    summaries = []
    for seed in SEEDS:
        summaries.append(evaluate(R, seed))
        all_rows = pd.concat(summaries)
        all_rows.to_csv(OUT / "seed_metrics.csv", index=False)
        agg = all_rows.groupby(["horizon", "arm", "source"])[["p_ratio_r2","p_ratio_mae","valid","total"]].agg(["mean","std","min"])
        agg.to_csv(OUT / "summary.csv")
        print("Completed", seed, round(time.monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
