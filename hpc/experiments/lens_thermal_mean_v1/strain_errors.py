"""Deformation errors for the frozen Fig. 4 models. No training or selection."""
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def strains(xy, sides):
    span = np.stack([xy[:, sides[right], axis].mean(1) - xy[:, sides[left], axis].mean(1)
                     for axis, (left, right) in enumerate([("left", "right"), ("bottom", "top")])], 1)
    return span / span[0] - 1


def measure(truth, pred, sides, target):
    """Evaluate only predicted frames. Vector displacement errors in physical units."""
    assert truth.shape == pred.shape == (200, len(truth[0]), 2)
    assert target.shape == (200, 2)
    assert np.allclose(truth[0], pred[0], atol=1e-5, rtol=0)
    assert all(np.isfinite(x).all() for x in (pred, truth, target))
    delta = strains(pred, sides)[1:] - target[1:]
    mx, my = np.mean(delta**2, axis=0)
    sx, sy = np.mean(target[1:]**2, axis=0)
    disp = truth[1:] - truth[0]
    diff = pred[1:] - pred[0] - disp
    return dict(mse_x=mx, mse_y=my, signal_x=sx, signal_y=sy,
                node_mse=np.mean(np.sum(diff**2, axis=2)),
                node_signal=np.mean(np.sum(disp**2, axis=2)), nodes=len(truth[0]))


def main():
    import torch
    from hpc.experiments.lens_mlp_mix_v1 import train as T
    from hpc.experiments.lens_mixed_start_v1 import paper as P
    V, J = T.V, T.J
    R = V.H.frozen_modules()
    from graph_utils import directional_side_indices_from_box
    out = T.OUT.parent / 'lens_thermal_mean_v1'
    dest = out / 'errors'
    dest.mkdir()
    P.START = time.monotonic()
    raw = P.E.OUT/'heldout_raw_hashes.json'
    lock = T.OUT/'frozen_ledger.json'
    ledger = json.loads(lock.read_text())
    inputs = [raw, lock, Path(__file__), Path(T.__file__), Path(P.__file__),
              Path(T.A.__file__), out/'mean_strains.npz', out/'trajectory_inputs.json']
    with np.load(out/'mean_strains.npz') as f:
        targets = dict(f)
    records = P.prepare(R, json.loads(raw.read_text()))
    sims = [sim for sim, rec in records]
    rows = []
    for seed in T.SEEDS:
        ae, norm, _, _, meta = T.load_original(seed)
        h0, edges = V.prepared(ae, norm, sims)
        data = []
        for i, (_, rec) in enumerate(records):
            rec['h0'] = h0[i].cpu()
            z0 = V.unmasked_latent(ae, norm, sims, h0, edges, (i, 0))
            data.append(dict(z=z0[None], context=rec['h0'].mean(0), record=rec))
        name = f'thermal1/s{seed}_h1'
        ckpt = T.OUT/name/'selected.pt'
        ae_file = V.OUT/f'spatial_jepa_s{seed}'/'selected_ae.pt'
        assert J.sha(ckpt) == ledger[name]['sha256']
        assert J.sha(ae_file) == meta['selected_ae_sha256']
        state = torch.load(ckpt, map_location='cuda', weights_only=False)
        model = T.model_for(seed)
        model.load_state_dict(state['model'])
        table = T.OUT/'analysis'/f'mlp_h1_thermal1_s{seed}.csv'
        inputs.extend([ckpt, ae_file, table])
        archive = pd.read_csv(table).set_index(['source', 'trajectory_id'])
        def capture(paths, horizons):
            for rec, truth, pred in paths:
                s, i = rec['source'], int(rec['trajectory_id'])
                sides = directional_side_indices_from_box(rec['physical_reference'], quantile=.10)
                vals = measure(truth[:200], pred[:200], sides, targets[f'{s}_{i}'])
                rows.append(dict(source=s, trajectory_id=i, seed=seed, **vals))
            return R.score_physical_paths(paths, horizons)
        scorer = SimpleNamespace(M=R.M, score_physical_paths=capture)
        res, _, finite = T.score(scorer, model, data, ae, norm, state['stats'])
        check = res.set_index(['source','trajectory_id']).loc[archive.index]
        assert finite and len(check) == 200 and check.pred_valid.all()
        err = (check.pred_p_ratio - archive.pred_p_ratio).abs().max()
        assert err < 1e-5, err
        fit = pd.DataFrame(rows[-200:])
        fit.to_csv(dest/f'mixed_{seed}.csv', index=False)
        print(seed, 'max p error', err, 'seconds', time.monotonic()-P.START, flush=True)
        print(np.sqrt(fit.groupby('source')[['mse_x','mse_y','signal_x','signal_y','node_mse','node_signal']].mean()).to_string(),flush=True)
    J.dump(dest/'protocol.json', dict(host=platform.node(), python=sys.executable,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), seeds=T.SEEDS,
        job='lens_strain_rmse_v1', model='mlp_h1_thermal1', analysis_ids=[100,199],
        recipe='Predicted frames 1-199. Frame-0 q=.1 fixed groups. Strains vs three-run mean. Euclidean displacements vs original trajectory. Signal denotes zero-motion MSE. Physical inversion as for Fig. 4.',
        inputs={str(p):J.sha(p) for p in inputs},
        outputs={p.name:J.sha(p) for p in dest.glob('*.csv')}))


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main()
