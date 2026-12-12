"""Family simplifications derived from learned weights, not fitted surrogates."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'notebooks/results/tiny_edge_mlp_200'
OUT = BASE/'static_formula_analysis'


def r2(y, p):
    return float(1-np.square(y-p).sum()/np.square(y-y.mean()).sum())


def main():
    formulas = json.loads((OUT/'exact_initial_formulas.json').read_text())
    calibrations = pd.read_csv(OUT/'heldout_response_readouts.csv')
    rows, descriptions = [], []
    for formula in formulas:
        seed = formula['seed']
        a, c, w, b = [np.asarray(formula[k]) for k in ['A','c','W','b']]
        inputs = torch.load(BASE/f'seed{seed}/static_inputs.pt', weights_only=False)
        latent = pd.read_csv(BASE/f'seed{seed}/initial_latents.csv').query("model=='trained'")
        for source in ['node_low','stiffness_low']:
            data = [v for v in inputs if v['source']==source]
            def orient(x):
                return np.concatenate([x, x*[-1,-1,1,1]])
            fit = [orient(v['ref_edge'].numpy().astype(float)) for v in data if v['trajectory_id']<80]
            center = np.mean([x.mean(0) for x in fit],axis=0)
            t = np.tanh(a@center+c)
            gradient = (w*(1-t*t))@a
            hessian = np.einsum('kh,hi,hj->kij',w*(-2*t*(1-t*t)),a,a)
            moments = np.mean([(x-center).T@(x-center)/len(x) for x in fit],axis=0)
            # Analytic Taylor coefficients; input-only geometry expectation
            # replaces nearly fixed geometry terms, never fit to latent or p.
            k0 = center[3]
            const = b+w@t+.5*np.einsum('kij,ij->k',hessian,moments)-.5*hessian[:,3,3]*moments[3,3]
            descriptions.append(dict(seed=seed,source=source,center=center.tolist(),
                stiffness_quadratic_constant=const.tolist(),
                stiffness_linear=gradient[:,3].tolist(),
                stiffness_quadratic=(.5*hessian[:,3,3]).tolist(),
                node_formula='b + W mean_edges[tanh(v)-0.5*L^2*(A_dx^2+A_dy^2)*tanh(v)*(1-tanh(v)^2)]',
                node_v='c + A_length*L + A_stiffness/L',
                A=a.tolist(),c=c.tolist(),W=w.tolist(),b=b.tolist()))
            for item in data:
                if item['trajectory_id']<80:
                    continue
                x = item['ref_edge'].numpy().astype(float)
                exact = b+w@np.tanh(orient(x)@a.T+c).mean(0)
                if source=='node_low':
                    length = x[:,2,None]
                    v = c+length*a[:,2]+a[:,3]/length
                    tv = np.tanh(v)
                    pred = b+w@(tv-.5*length**2*(a[:,0]**2+a[:,1]**2)*tv*(1-tv*tv)).mean(0)
                    assumption_error = float(np.max(np.abs(x[:,3]*x[:,2]-1)))
                else:
                    dk = x[:,3]-k0
                    pred = const+gradient[:,3]*dk.mean()+.5*hessian[:,3,3]*np.mean(dk**2)
                    assumption_error = None
                truth = latent.loc[latent.source.eq(source)&latent.trajectory_id.eq(item['trajectory_id'])].iloc[0]
                for j in range(2):
                    calibration = calibrations.loc[calibrations.seed.eq(seed)&calibrations.model.eq('trained')&calibrations.source.eq(source)&calibrations.features.eq(f'z{j}')].iloc[0]
                    slope = json.loads(calibration.coefficients)[0]
                    rows.append(dict(seed=seed,source=source,trajectory_id=item['trajectory_id'],coordinate=f'z{j}',
                        exact=float(exact[j]),simplified=float(pred[j]),true_p=float(truth.final_endpoint_p_ratio),
                        exact_calibrated_p=float(calibration.intercept+slope*exact[j]),
                        simplified_calibrated_p=float(calibration.intercept+slope*pred[j]),
                        calibration_slope=slope,calibration_intercept=calibration.intercept,
                        max_k_length_identity_error=assumption_error))
    table = pd.DataFrame(rows)
    summary=[]
    for key,g in table.groupby(['seed','source','coordinate']):
        summary.append(dict(zip(['seed','source','coordinate'],key),
            latent_fidelity_r2=r2(g.exact,g.simplified),
            max_abs_latent_error=float(abs(g.exact-g.simplified).max()),
            exact_calibrated_p_r2=r2(g.true_p,g.exact_calibrated_p),
            simplified_calibrated_p_r2=r2(g.true_p,g.simplified_calibrated_p),valid=len(g),total=40))
    table.to_csv(OUT/'family_formula_predictions.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'family_formula_summary.csv',index=False)
    (OUT/'family_formula_coefficients.json').write_text(json.dumps(descriptions,indent=2)+'\n')
    (OUT/'family_formula_provenance.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formula_sha256=hashlib.sha256((OUT/'exact_initial_formulas.json').read_bytes()).hexdigest(),
        approximation='analytic learned-weight derivation; no surrogate coefficient fitting',
        centers='family input means on IDs40–79; equal graph weights',
        evaluation='IDs80–119, previously inspected development data',
        calibrated_p='existing separate slope/intercept fits on IDs40–79'),indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False))
    print('SEED123 STIFFNESS',descriptions[1]['stiffness_quadratic_constant'],descriptions[1]['stiffness_linear'],descriptions[1]['stiffness_quadratic'],descriptions[1]['center'][3])


if __name__=='__main__':
    main()
