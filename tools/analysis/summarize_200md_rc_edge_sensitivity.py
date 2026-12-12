"""Summarize completed symmetric model-only edge interventions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity"


def main():
    effects = pd.read_csv(OUT / "model_effects.csv")
    transient = pd.read_csv(OUT / "transient_curves.csv")
    if len(effects) != 184 or len(transient) != 3680:
        raise ValueError(f"Incomplete intervention coverage: {len(effects)}, {len(transient)}")
    if not effects[["p_fit_valid", "p_endpoint_valid"]].all().all() or not transient.p_valid.all():
        raise ValueError("Invalid model p-ratio in intervention panel")
    keys = ["source", "objective", "mode", "kind", "trial"]
    rows = []
    for key, group in effects.loc[effects.kind != "baseline"].groupby(keys, sort=True):
        if sorted(group.polarity.tolist()) != [-1, 1]:
            raise ValueError(f"Missing symmetry for {key}")
        minus, plus = (group.loc[group.polarity==sign].iloc[0] for sign in (-1, 1))
        sub = transient.loc[(transient.source==key[0]) & (transient.objective==key[1]) &
                            (transient["mode"]==key[2]) & (transient.kind==key[3]) &
                            (transient.trial==key[4]) & transient.frame.between(5,20)]
        wide = sub.pivot(index="frame",columns="polarity",values="p")
        if len(wide) != 16 or list(wide.columns) != [-1,1]:
            raise ValueError(f"Early frame coverage mismatch for {key}")
        odd = (wide[1]-wide[-1]).to_numpy()/2
        straight = np.linspace(odd[0],odd[-1],len(odd))
        rows.append(dict(zip(keys,key)) | {
            "odd_fit_p": (plus.p_fit_30_199-minus.p_fit_30_199)/2,
            "odd_endpoint_p": (plus.p_endpoint_199-minus.p_endpoint_199)/2,
            "early_mean_odd_p_5_20": float(odd.mean()),
            "early_bend_odd_p_rms_5_20": float(np.sqrt(np.mean((odd-straight)**2))),
            "max_abs_early_odd_p_5_20":float(np.abs(odd).max()),
            "logk_l2": float(plus.logk_l2),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "symmetric_effects.csv",index=False)
    comparison=[]
    metrics=["odd_fit_p","odd_endpoint_p","early_mean_odd_p_5_20","early_bend_odd_p_rms_5_20"]
    for (source,objective,mode),g in table.groupby(["source","objective","mode"],sort=True):
        top=g.loc[g.kind=="top"].iloc[0]
        random=g.loc[g.kind=="random"]
        if len(random)!=10:
            raise ValueError("Expected ten controls")
        for metric in metrics:
            values=random[metric].to_numpy(float)
            target=float(top[metric])
            comparison.append({"source":source,"objective":objective,"mode":mode,"metric":metric,
                               "target":target,"random_mean":float(values.mean()),
                               "random_sd":float(values.std(ddof=1)),
                               "random_abs_max":float(np.abs(values).max()),
                               "target_exceeds_all_random_abs":bool(abs(target)>np.abs(values).max()),
                               "controls":10,"target_count":1})
    pd.DataFrame(comparison).to_csv(OUT / "comparison.csv",index=False)
    print(pd.DataFrame(comparison).to_string(index=False))


if __name__=="__main__":
    main()
