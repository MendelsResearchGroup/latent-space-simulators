"""Frozen AE20 axis calibration and separate development readout."""
import csv
from pathlib import Path
import numpy as np
from hpc.experiments.lens_dense_v1 import collect as base

ROOT = base.ROOT
CODE = Path(__file__).resolve().parent
P = base.read(CODE/'protocol.json')
OUT = ROOT/'notebooks/results'/P['job']
FOLDER = OUT.parent/'paper_jepa_lowt_rollout_v1/twenty_s123'
RAW = FOLDER/'propagator/heldout_raw_latents.csv'
CAL = OUT.parent/'lens_motion_k_v1/s123/calibration.json'


def paths(first,last):
    result = {}
    with RAW.open() as stream:
        for r in csv.DictReader(stream):
            i,t = int(r['trajectory_id']),int(r['frame'])
            if first<=i<=last and t in (0,50):
                for mode in ('ae','rollout'):
                    result[r['source'],i,t,mode] = np.array([float(r[mode+'_z'+j]) for j in '01'])
    return result


def axes():
    groups = base.read(CAL)
    z = paths(60,79)
    result = {}
    for src,c in groups.items():
        def mean(ids):
            return np.mean([z[src,i,50,'ae'] for i in ids],axis=0)
        d = mean(c['high']) - mean(c['low'])
        result[src] = (d / np.linalg.norm(d)).tolist()
    return result


def summary():
    z, d, orig = paths(80,119), axes(), base.parent_rows()
    rows = []
    for src in base.SOURCES:
        ids = range(80,120)
        p = [orig[f'{src}_{i:05d}','f100']['boundary_original'] for i in ids]
        for mode in ('ae','rollout'):
            motion = [d[src] @ (z[src,i,50,mode]-z[src,i,0,mode]) for i in ids]
            if not np.isfinite([p,motion]).all():
                raise ValueError(src)
            rows.append(dict(source=src,mode=mode,r=float(np.corrcoef(p,motion)[0,1]),valid=40,total=40))
    return rows


if __name__=='__main__':
    print(summary())
