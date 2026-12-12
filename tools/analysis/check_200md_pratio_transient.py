"""Frozen normal-loss AE: do latent curves reproduce early endpoint p-ratio?"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'notebooks/results/mini_temperature200_frames500/joint_low'
OUT = ROOT/'notebooks/results/mini_temperature200_shape_search/pratio_transient'


def main():
    latent_path = BASE/'test/low_temperature_latents.csv'
    physical_path = BASE/'test/per_network.csv'
    z = pd.read_csv(latent_path)
    p = pd.read_csv(physical_path)
    p = p.loc[p['mode'].eq('ae_reconstruction'),
              ['source','trajectory_id','frame','true_p_ratio','true_boundary_strain_x']]
    data = z.merge(p, on=['source','trajectory_id','frame'], validate='one_to_one')
    rows, curves, calibrations = [], [], []
    for source, g in data.groupby('source'):
        end = g.loc[g.frame.eq(199)].set_index('trajectory_id').true_p_ratio
        threshold = end.loc[end.index < 80].quantile(.25)
        records = []
        for network, v in g.groupby('trajectory_id'):
            v = v.sort_values('frame').set_index('frame')
            dz = v.loc[1:20,['z0','z1']].to_numpy(dtype=float)-v.loc[0,['z0','z1']].to_numpy(dtype=float)
            target = v.loc[1:20,'true_p_ratio'].to_numpy()
            ex = v.loc[1:20,'true_boundary_strain_x'].to_numpy()
            assert len(target) == 20 and np.isfinite(target).all() and (abs(ex)>1e-10).all()
            # Reject a whole ratio curve when its denominator crosses zero or
            # comes within 1% of its own maximum magnitude. Never clip ratios.
            safe = (abs(dz[:,0]) > max(1e-10,.01*abs(dz[:,0]).max())).all()
            safe = safe and ((dz[:,0]>0).all() or (dz[:,0]<0).all())
            records.append((network, target, {'dz0':dz[:,0], 'dz1':dz[:,1],
                           'dz1_over_dz0':dz[:,1]/dz[:,0] if safe else np.full(20,np.nan)}))
        for candidate in ['dz0','dz1','dz1_over_dz0','time_template']:
            fit = [r for r in records if r[0]<80 and
                   (candidate=='time_template' or np.isfinite(r[2][candidate]).all())]
            if candidate == 'time_template':
                template = np.mean([r[1] for r in fit],axis=0)
            else:
                x = np.concatenate([r[2][candidate] for r in fit])
                y = np.concatenate([r[1] for r in fit])
                coef = np.linalg.lstsq(np.c_[np.ones(len(x)),x],y,rcond=None)[0]
                calibrations.append(dict(source=source,candidate=candidate,
                                         intercept=coef[0],scale=coef[1],fit_valid=len(fit),fit_total=40))
            for network, target, candidates in records:
                if network < 80: continue
                raw = candidates.get(candidate, np.zeros(20))
                valid = np.isfinite(raw).all()
                result = dict(source=source,trajectory_id=network,candidate=candidate,
                              auxetic=bool(end.loc[network]<=threshold),valid=bool(valid))
                if valid:
                    pred = template if candidate=='time_template' else coef[0]+coef[1]*raw
                    error = pred-target
                    temporal = target-target.mean()
                    line = np.linspace(target[0],target[-1],20)
                    bend = target-line
                    pred_bend = pred-np.linspace(pred[0],pred[-1],20)
                    result.update(rmse=float(np.sqrt(np.mean(error**2))),
                        temporal_error=float(np.linalg.norm(error-error.mean())/np.linalg.norm(temporal)),
                        bend_error=float(np.linalg.norm(pred_bend-bend)/np.linalg.norm(bend)))
                    # Shape-only endpoint normalization: diagnostic, not a readout.
                    trange=target[-1]-target[0]; prange=pred[-1]-pred[0]
                    stable=abs(trange)>max(1e-10,.05*np.ptp(target)) and abs(prange)>max(1e-10,.05*np.ptp(pred))
                    result['shape_valid']=bool(stable)
                    if stable:
                        tn=(target-target[0])/trange;pn=(pred-pred[0])/prange
                        result['normalized_shape_rmse']=float(np.sqrt(np.mean((tn-pn)**2)))
                        result['normalized_bend_error']=float(np.linalg.norm(tn-pn)/np.linalg.norm(tn-np.linspace(0,1,20)))
                    for frame,(truth,value) in enumerate(zip(target,pred),1):
                        curves.append(dict(source=source,trajectory_id=network,candidate=candidate,
                                           frame=frame,true_p_ratio=truth,readout_p_ratio=value))
                rows.append(result)
    results=pd.DataFrame(rows);summary=[]
    for (source,candidate),g in results.groupby(['source','candidate']):
        for cohort,group in [('all',g),('auxetic',g.loc[g.auxetic])]:
            v=group.loc[group.valid]
            summary.append(dict(source=source,candidate=candidate,cohort=cohort,
                valid=len(v),total=len(group),shape_valid=int(v.shape_valid.fillna(False).sum()),
                **{c:float(v[c].median()) for c in ['rmse','temporal_error','bend_error',
                                                  'normalized_shape_rmse','normalized_bend_error']}))
    OUT.mkdir(parents=True,exist_ok=True)
    results.to_csv(OUT/'per_network.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'curves.csv',index=False)
    pd.DataFrame(calibrations).to_csv(OUT/'calibration.csv',index=False)
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'summary.csv',index=False)
    provenance=dict(model=str(BASE),seed=123,frames=[1,20],fit_ids=[40,79],evaluation_ids=[80,119],
        estimator='GT boundary endpoint p=-epsilon_y/epsilon_x, not trajectory fit',
        calibration='one affine map per candidate and family on fit networks only; no per-network fitting',
        shape_diagnostic='separate endpoint normalization, only as explicitly labeled shape-only diagnostic',
        auxetic='fit-network frame199 p25 threshold per family',final_test=False,
        hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [latent_path,physical_path,Path(__file__)]})
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(summary.round(4).to_string(index=False))


if __name__=='__main__': main()
