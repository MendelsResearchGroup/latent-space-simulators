"""Post-hoc orthogonal latent-axis interpretation; never changes the AE."""
import numpy as np
import pandas as pd


def r2(y, predicted):
    y, predicted = np.asarray(y), np.asarray(predicted)
    denominator = np.square(y-y.mean()).sum()
    return float(1-np.square(y-predicted).sum()/denominator) if denominator > 0 else np.nan


def rotation_fit(z, physical):
    """One rotation plus independent scalar readouts, fitted on calibration only."""
    z, physical = np.asarray(z), np.asarray(physical)
    best = None
    for angle in np.linspace(0, np.pi, 721, endpoint=False):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        q = z@rotation
        coefficients = np.array([np.linalg.lstsq(np.c_[np.ones(len(q)), q[:,i]], physical[:,i], rcond=None)[0]
                                 for i in range(2)])
        prediction = coefficients[:,0]+q*coefficients[:,1]
        quality = np.mean([r2(physical[:,i], prediction[:,i]) for i in range(2)])
        if best is None or quality > best['fit_score']:
            best = dict(rotation=rotation, coefficients=coefficients, fit_score=quality)
    return best


def interpret_axes(frames):
    """Fit early-frame hypotheses, return all results without test-set selection."""
    data = frames.sort_values(['source','trajectory_id','frame']).copy()
    keys = ['source','trajectory_id']
    for latent in ['z0','z1']:
        data['d'+latent] = data[latent]-data.groupby(keys)[latent].transform('first')
    for name in ['z0','z1','ex','ey']:
        data['step_'+name] = data.groupby(keys)[name].diff()
    for name in ['ex','ey']:
        data['next_'+name] = data.groupby(keys)[name].shift(-1)-data[name]
    data['difference'] = data.ey-data.ex
    data['sum'] = data.ey+data.ex
    hypotheses = {
        'x and y deformation': (['dz0','dz1'], ['ex','ey']),
        'deformation difference and sum': (['dz0','dz1'], ['difference','sum']),
        'x and y step changes': (['step_z0','step_z1'], ['step_ex','step_ey']),
        'next-frame x and y response': (['z0','z1'], ['next_ex','next_ey']),
    }
    results, fitted = [], {}
    for name,(zcols,targets) in hypotheses.items():
        fit = data.loc[data.group.eq('readout fit') & data.frame.between(1,20)]
        model = rotation_fit(fit[zcols],fit[targets])
        model.update(zcols=zcols, targets=targets)
        fitted[name] = model
        for end in [20,199]:
            stop = min(end,198) if targets[0]=='next_ex' else end
            test = data.loc[data.group.eq('readout evaluation') & data.frame.between(1,stop)]
            for source,g in test.groupby('source'):
                q = g[zcols].to_numpy()@model['rotation']
                prediction = model['coefficients'][:,0]+q*model['coefficients'][:,1]
                for i,target in enumerate(targets):
                    results.append(dict(hypothesis=name, source=source, frames=f'1–{stop}',
                                        axis=i+1, physical=target, fit_score=model['fit_score'],
                                        r2=r2(g[target],prediction[:,i]),
                                        mae=float(np.mean(abs(g[target]-prediction[:,i]))),
                                        valid=len(g), total=len(g)))
    # Response-free rotation: smallest mean-square change from the initial state.
    fit = data.loc[data.group.eq('readout fit') & data.frame.between(1,20)]
    delta = fit[['dz0','dz1']].to_numpy()
    _, axes = np.linalg.eigh(delta.T@delta/len(delta))
    static_rows=[]
    for source,g in data.loc[data.group.eq('readout evaluation')].groupby('source'):
        initial=g.loc[g.frame.eq(0)].sort_values('trajectory_id')
        endpoint=g.loc[g.frame.eq(199)].sort_values('trajectory_id')
        assert np.array_equal(initial.trajectory_id,endpoint.trajectory_id)
        initial_q=initial[['z0','z1']].to_numpy()@axes
        for end in [20,199]:
            movement=g.loc[g.frame.between(1,end),['dz0','dz1']].to_numpy()@axes
            for i in range(2):
                static_rows.append(dict(source=source, frames=f'1–{end}', axis=i+1,
                    motion_over_initial_spread=float(np.sqrt(np.mean(movement[:,i]**2))/initial_q[:,i].std()),
                    initial_p_abs_r=float(abs(pd.Series(initial_q[:,i]).corr(pd.Series(endpoint.true_p_ratio.to_numpy())))),
                    valid=len(initial), total=len(initial)))
    # Pick the displayed hypothesis using ONLY fit networks, not reported test scores.
    selected=max(fitted,key=lambda name:fitted[name]['fit_score'])
    return data, pd.DataFrame(results), fitted, selected, pd.DataFrame(static_rows)
