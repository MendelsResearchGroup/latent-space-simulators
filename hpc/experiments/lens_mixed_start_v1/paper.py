"""Post hoc check of the same pre-specified contrasts on the existing paper split."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hpc.experiments.lens_mixed_start_v1 import run as A
from hpc.experiments.paper_spatial_jepa_evidence_v2 import evaluate_v3 as E

V = A.V
OUT = A.OUT / "paper"
READOUT = A.OUT.parent / "lens_horizon_readout"


def prepare(R, manifest):
    records = []
    for i in range(100, 200):
        for s in V.SOURCES:
            sim, identity = E.load_network(s, i)
            assert identity == manifest[s][str(i)]
            rec = R.M.prepare_record(sim)
            rec["positions"] = rec["positions"][:201].clone()
            records.append((sim[:3], rec))
        if (i + 1) % 10 == 0:
            print("Read", len(records), "records", round(time.monotonic() - START, 2), flush=True)
    return records


def check_seed(R, seed, records, ae_table, archived):
    info = json.loads((A.OUT / f"inputs_{seed}.json").read_text())
    def load(name):
        file = Path(info["folder"]) / f"{name}.pt"
        assert V.J.sha(file) == info["files"][name]
        return torch.load(file, weights_only=False, map_location="cpu")
    model = R.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(load("selected_prop")["model_state_dict"])
    model.cuda().eval()
    stats = {k: v.cuda() for k, v in load("train_statistics").items() if torch.is_tensor(v)}
    ae, norm = V.J.warm_model()
    V.S.widen_node_input(ae)
    ae.load_state_dict(load("selected_ae")["ae_state_dict"])
    ae.cuda().eval()
    sims = [sim for sim, _ in records]
    h, edges = V.prepared(ae, norm, sims)
    val, temps = [], {}
    for i, (sim, rec) in enumerate(records):
        rec["h0"] = h[i].cpu()
        z = torch.stack([V.unmasked_latent(ae, norm, sims, h, edges, (i, t)) for t in range(3)])
        val.append(dict(record=rec, z=z, context=rec["h0"].mean(0)))
        temps[rec["source"], rec["trajectory_id"]] = float(sim[0].temperature_K)
    tables = []
    for arm in A.ARMS:
        if arm == "reconstruction":
            table = ae_table[ae_table.ae_checkpoint_sha256 == info["files"]["selected_ae"]].copy()
        else:
            n, z = A.forecast(R, model, val, stats, arm)
            paths = []
            for (_, rec), latents in zip(records, z):
                truth = R.M.physical_truth(rec)
                pred = np.concatenate((truth[:n], R.M.physical_xy(rec, A.decode(ae, norm, rec, latents))))
                paths.append((rec, truth, pred))
            table, _ = R.score_physical_paths(paths, (199,))
            assert all(np.isfinite(p[:200]).all() for _, _, p in paths)
            if arm == "observed3":
                keys = ["source","trajectory_id"]
                pairs = table.merge(archived[archived.label == f"spatial_jepa_s{seed}"], on=keys, validate="1:1")
                assert len(pairs) == 200 and np.allclose(pairs.true_p_ratio_x, pairs.true_p_ratio_y, atol=1e-8)
                err = (pairs.pred_p_ratio_x - pairs.pred_p_ratio_y).abs().max()
                print(seed, "max archived abs p difference", err, flush=True)
                assert err < .001
        assert len(table) == 200
        table["temperature_K"] = [temps[s,i] for s,i in zip(table.source,table.trajectory_id)]
        tables.append(table.assign(seed=seed, arm=arm, label=f"{arm}_s{seed}"))
    return pd.concat(tables, ignore_index=True)


@torch.inference_mode()
def main():
    R = V.H.frozen_modules()
    raw = E.OUT / "heldout_raw_hashes.json"
    aa, ar = [READOUT / f"heldout_{name}_per_network.csv" for name in ("ae", "rollout")]
    files = [Path(__file__), Path(A.__file__), Path(E.__file__), raw, aa, ar, A.OUT/"protocol.json"]
    OUT.mkdir(exist_ok=False)
    V.J.dump(OUT/"protocol.json", dict(inputs={str(p): V.J.sha(p) for p in files},
        seeds=A.SEEDS, arms=A.ARMS, ids=[100,199], frames=[0,199],
        scope="Frozen manuscript analysis follow-up. Same contrasts as validation. No model selection. Archived AE readout."))
    ae_table, archived = [pd.read_csv(f).query("horizon==199") for f in (aa, ar)]
    records = prepare(R, json.loads(raw.read_text()))
    summaries = []
    for seed in A.SEEDS:
        table = check_seed(R, seed, records, ae_table, archived)
        table.to_csv(OUT / f"per_network_{seed}.csv", index=False)
        _, summary = E.summarize(table.to_dict("records"))
        summary["arm"] = summary.label.str.rsplit("_s", n=1).str[0]
        summaries.append(summary.assign(seed=seed))
        pd.concat(summaries).to_csv(OUT/"seed_metrics.csv", index=False)
        print(seed, round(time.monotonic()-START, 2), summary.to_string(index=False), flush=True)
    all_rows = pd.concat(summaries)
    all_rows.groupby(["arm","source"])[["p_ratio_r2","p_ratio_mae","valid","total"]].agg(
        ["mean","std","min"]).to_csv(OUT/"summary.csv")


if __name__ == "__main__":
    START = time.monotonic()
    main()
