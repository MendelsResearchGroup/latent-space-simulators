"""Descriptive PCA of frozen two-coordinate encodings, with no fitting of LENS."""
import csv
import datetime
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.lens_repeat_v1.plan import OUT, RESULTS, FAMILIES, SEEDS, read, sha, write
from hpc.experiments.lens_repeat_v1.predictions import check, csv_write, path_for


def pca(x):
    z = np.asarray(x, dtype=float).reshape(-1, 2)
    assert np.isfinite(z).all()
    y = z - z.mean(0)
    v, u = np.linalg.eigh(y.T @ y)
    return dict(states=len(z), variance_fraction=v[1]/v.sum(),
                r=np.corrcoef(y.T)[0, 1], residual_rms=np.sqrt(v[0]/len(z))), u[:, 1]


def main():
    dest = OUT / "latent_rank"
    angles = RESULTS / "lens_ae1_angles_v1"
    inputs = {}
    def register(path):
        inputs[str(path)] = sha(path)
    register(angles/"summary.json")
    cases = read(angles/"summary.json")["cases"]
    assert len(cases)==71 and len({row["case"] for row in cases})==71
    by_family = {source:[] for source in FAMILIES}
    for row in cases:
        path = angles / row["csv"]
        check(path, row["csv_sha256"])
        register(path)
        with path.open() as fp:
            trace = np.array([json.loads(r["z"]) for r in csv.DictReader(fp)])
        assert trace.shape == (row["accepted_steps"]+1, 3, 2)
        by_family[row["source"]].append(trace)
    rows = []
    for i, seed in enumerate(SEEDS):
        for draw in ("p0","t0"):
            model = path_for(draw, seed)
            path = model/"paths.pt"
            register(path)
            signals = torch.load(path, map_location="cpu", weights_only=False)
            assert signals["identity"] == [(s,j) for s in FAMILIES for j in range(40,120)]
            z = signals["z"].double().numpy()
            assert z.shape==(160,200,2)
            for source in (*FAMILIES, "both"):
                cohort = [j for j,key in enumerate(signals["identity"]) if source in (key[0],"both")]
                x = z[cohort]
                _, start_axis = pca(x[:,0])
                def add(measure, x, n):
                    stats, axis = pca(x)
                    angle = np.rad2deg(np.arccos(np.clip(abs(axis@start_axis),0,1)))
                    rows.append(dict(model=draw, seed=seed, source=source, measure=measure,
                                     networks=n, **stats, angle_to_eval_initial_deg=angle))
                add("evaluation_initial",x[:,0],len(x))
                add("evaluation_all_frames",x,len(x))
                add("within_network_centered",x-x.mean(1,keepdims=True),len(x))
                if draw=="p0":
                    curves=[a[:,i] for f,v in by_family.items() if source in (f,"both") for a in v]
                    add("design_initial",[a[0] for a in curves],len(curves))
                    add("design_all_states",np.concatenate(curves),len(curves))
                    add("design_final",[a[-1] for a in curves],len(curves))
    dest.mkdir()
    csv_write(dest/"per_fit.csv",rows)
    write(dest/"provenance.json",dict(host=platform.node(),python=sys.executable,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),numpy=np.__version__,
        torch=torch.__version__,inputs=inputs,code=sha(Path(__file__)),output=sha(dest/"per_fit.csv"),
        seeds=SEEDS,method="Center raw z1,z2 by column, no scaling. Fraction of total variance on principal axis. Designs include step zero through last accepted step. All available states pooled, no carry forward. Compression uses observed encoded frames 0..199. Within-network centering subtracts each trajectory's mean. The acute angle compares each fitted axis with the axis of initial evaluation structures from the same family group, model and seed."))
    for r in rows:
        if r["seed"]==123 and (r["source"]=="both" or r["measure"]=="design_initial"):
            print(r["model"],r["source"],r["measure"],r["networks"],
                  round(r["variance_fraction"]*100,6),round(r["angle_to_eval_initial_deg"],3))


if __name__ == "__main__":
    main()
