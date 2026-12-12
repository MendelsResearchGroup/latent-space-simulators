"""Bounded raw-graph import, inversion, phase-window, and gradient check."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import run as R


HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    R.validate_protocol()
    rows=R.input_rows()
    choices={'train':{'node_low':[R.COHORTS['train']['node_low'][0]],'stiffness_low':[]},
             'validation':{'node_low':[],'stiffness_low':[R.COHORTS['validation']['stiffness_low'][0]]}}
    train,_=R.load_sims(rows,'train',choices['train'])
    val,_=R.load_sims(rows,'validation',choices['validation'])
    if len(train)!=1 or len(val)!=1:
        raise ValueError('Focused check network count changed')
    norm=R.B.raw_normalizers(train,499)
    ae=R.ae_model(norm)
    target=R.B.target_cache(train,'raw',499)
    loss=R.B.objective(ae,norm,train,target,[(0,0),(0,50)],target='raw')
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('AE batch nonfinite')
    loss.backward()
    ae_grads=[p.grad for p in ae.parameters() if p.grad is not None]
    if not ae_grads or not all(bool(torch.isfinite(g).all()) for g in ae_grads):
        raise ValueError('AE gradient absent/nonfinite')
    ae.eval().requires_grad_(False)
    train_records=R.encode_records(ae,norm,train,all_frames=True)
    val_records=R.encode_records(ae,norm,val,all_frames=True)
    stats=R.latent_stats(train_records)
    model=R.PhaseAccelerationPropagator()
    one,h16=R.prop_losses(model,train_records,[(0,1),(0,483)],stats)
    if not bool(torch.isfinite(one)) or not bool(torch.isfinite(h16)):
        raise FloatingPointError('Phase loss nonfinite')
    h16.backward()
    phase_grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not phase_grads or not all(bool(torch.isfinite(g).all()) for g in phase_grads):
        raise ValueError('Phase gradient absent/nonfinite')
    model.eval().requires_grad_(False)
    ref=val_records[0]['record']
    decoded=R.L.decode_many(ae,norm,ref,val_records[0]['z'][:3])
    if decoded.shape!=(3,len(ref['positions'][0]),2) or not bool(torch.isfinite(decoded).all()):
        raise ValueError('Physical decoder shape/finite check failed')
    reconstructed=R.M.physical_xy(ref,decoded)
    physical_truth=R.M.physical_truth(ref)
    if reconstructed.shape!=(3,decoded.shape[1],2) or physical_truth.shape[0]!=201 or \
            not np.isfinite(physical_truth).all():
        raise ValueError('Physical inverse shape/finite check failed')
    physical_rows, physical_summary=R.score_paths([(ref,physical_truth,physical_truth.copy())],[200])
    if len(physical_rows)!=1 or len(physical_summary)!=1 or \
            not bool(physical_rows.iloc[0].true_valid) or \
            abs(float(physical_rows.iloc[0].true_p_ratio)-
                float(physical_rows.iloc[0].pred_p_ratio))>1e-12:
        raise ValueError('Physical scoring API check failed')
    check={'status':'passed','protocol_sha256':R.sha(HERE/'protocol.json'),
           'run_sha256':R.sha(HERE/'run.py'),'checks_sha256':R.sha(HERE/'checks.py'),
           'split_manifest_sha256':R.sha(R.ROOT/R.P['split_manifest']),
           'train_network':choices['train']['node_low'][0],
           'validation_network':choices['validation']['stiffness_low'][0],
           'ae_objective':float(loss.detach()),'phase_one_step':float(one.detach()),
           'phase_h16':float(h16.detach()),
           'physical_truth_frames':len(physical_truth),
           'raw_graphs_loaded':2,'training_performed':False}
    R.write_json(HERE/'check_receipt.json',check)
    print(json.dumps(check,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
