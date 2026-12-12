"""One frozen held-out record and archived truth check before the full batch."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from hpc.experiments.paper_prop_gradient_balance_v1 import evaluate_transfer_v1 as T
from hpc.experiments.paper_fresh_structure30_v1 import evaluate as E


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    _, R, stats, ae, norm, cache_sha, frozen = T.dependencies()
    models, receipts = T.load_models(R, stats)
    cohort_hash = T.sha(T.COHORT / "cohort_manifest.json")
    freeze_hash = T.sha(T.COHORT / "global_freeze.json")
    item = json.loads((T.COHORT / "cohort_manifest.json").read_text())["records"]["node_mixed"][0]
    ident = int(item["source_index"])
    if ident != 200:
        raise ValueError("First held-out identity changed")
    replicas = {key: {} for key in models}
    for base in T.BASES:
        sim, status, _ = E.load_simulation(frozen, item, base, cohort_hash, freeze_hash)
        if status != "complete":
            raise ValueError(f"First thermal replica missing: {base}/{status}")
        record = E.prepare_record(frozen, sim)
        truth = E.physical(record, record["positions"])
        truth[0] = record["physical_reference"].x[:, :2].double().numpy()
        curve_truth = T.physical_strain_curve(R, record["physical_reference"], truth)
        record["h0"] = R.L.static_reference(ae, norm, sim)
        latent = {"source": item["source"], "trajectory_id": ident, "record": record,
                  "context": record["h0"].mean(0),
                  "z": R.L.encode_times(ae, norm, sim, list(range(201)))}
        for key, model in models.items():
            pred = R.rollout_paths(model, [latent], stats, ae, norm)[0][2]
            curve_pred = T.physical_strain_curve(R, record["physical_reference"], pred)
            replicas[key][base] = {"truth": curve_truth, "prediction": curve_pred,
                                   "complete_truth": bool(np.isfinite(truth).all() and np.isfinite(curve_truth).all()),
                                   "complete_prediction": bool(np.isfinite(pred).all() and np.isfinite(curve_pred).all())}
    archived = pd.read_csv(T.COHORT / "evaluation/per_network.csv")
    max_drift = 0.0
    for key, three in replicas.items():
        scored = T.fit_replicas(frozen, three, {}, item["source"], ident, str(key))
        for row in scored:
            old = archived[(archived.source == item["source"]) & (archived.trajectory_id == ident)
                           & (archived.horizon == row["horizon"])
                           & (archived["mode"] == "ae_reconstruction")]
            if len(old) != 1:
                raise ValueError("Archived truth missing")
            drift = abs(float(old.iloc[0].true_p_ratio) - float(row["true_p_ratio"]))
            if not np.isfinite(drift) or drift > 1e-10:
                raise ValueError(f"Ground truth parity failed: {key}/{row['horizon']}/{drift}")
            max_drift = max(max_drift, drift)
    output = T.G.OUT / "transfer_preflight_v1.json"
    T.G.dump(output, {"status": "passed", "source": item["source"], "trajectory_id": ident,
                       "replicas": len(T.BASES), "models": len(models), "selectors": list(T.SELECTORS),
                       "ground_truth_max_abs_difference": max_drift,
                       "selected_receipts": receipts, "cache_receipt_sha256": cache_sha,
                       "evaluator_sha256": T.sha(T.Path(T.__file__)),
                       "preflight_sha256": T.sha(T.Path(__file__)),
                       "host": os.uname().nodename})
    print("passed", len(models), "selectors", "truth max drift", max_drift, flush=True)


if __name__ == "__main__":
    main()
