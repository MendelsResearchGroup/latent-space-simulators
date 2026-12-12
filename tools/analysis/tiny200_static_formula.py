"""Extract the exact initial-state map; keep response calibration post-hoc.

Run after all three tiny_edge_mlp_200 jobs complete. No training/selection.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def metrics(y, predicted):
    y, predicted = np.asarray(y), np.asarray(predicted)
    assert np.isfinite(y).all() and np.isfinite(predicted).all()
    sst = np.square(y - y.mean()).sum()
    return dict(r2=float(1 - np.square(y - predicted).sum() / sst) if sst > 0 else None,
                mae=float(np.abs(y - predicted).mean()), valid=len(y), total=len(y))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    probes, readouts, validations, formulas, approximations, response_formulas = [], [], [], [], [], []
    input_hashes = {}
    for seed in (123, 456, 786):
        folder = args.results / f'seed{seed}'
        assert json.loads((folder / 'completed.json').read_text())['status'] == 'completed'
        for name in ['model_exact_map.json', 'initial_latents.csv', 'static_inputs.pt', 'recipe.json']:
            input_hashes[f'seed{seed}/{name}'] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        completion = json.loads((folder / 'completed.json').read_text())
        assert completion['static_inputs_sha256'] == input_hashes[f'seed{seed}/static_inputs.pt']
        exact = json.loads((folder / 'model_exact_map.json').read_text())
        state = {key: np.asarray(value, dtype=float) for key, value in exact['state_dict'].items()}
        w1, b1 = state['encoder.0.weight'], state['encoder.0.bias']
        w2, b2 = state['encoder.2.weight'], state['encoder.2.bias']
        mean, std = state['feature_mean'], state['feature_std']
        a = w1[:, :4] / std[:4]
        c = b1 - w1 @ (mean / std)
        center = mean[:4]
        activation = np.tanh(a @ center + c)
        first = 1 - activation ** 2
        second = -2 * activation * first
        intercept = b2 + w2 @ activation
        gradient = (w2 * first) @ a
        hessian = np.einsum('kh,hi,hj->kij', w2 * second, a, a)
        # At t=0 all four evolving edge channels are exactly zero. Fold their
        # nonzero training means into the intercept rather than dropping them.
        def encode(reference):
            both = np.concatenate([reference, reference * [-1, -1, 1, 1]])
            return b2 + np.tanh(both @ a.T + c).mean(axis=0) @ w2.T

        formulas.append(dict(seed=seed, feature_order=['ref_dx', 'ref_dy', 'ref_length', 'stiffness'],
                             formula='z(0) = b + W mean_edges[(tanh(A r+c)+tanh(A D r+c))/2]',
                             D=[-1, -1, 1, 1], A=a.tolist(), c=c.tolist(),
                             W=w2.tolist(), b=b2.tolist(),
                             taylor_about=center.tolist(), taylor_intercept=intercept.tolist(),
                             taylor_gradient=gradient.tolist(), taylor_hessian=hessian.tolist(),
                             taylor_formula='z ≈ intercept + gradient @ mean(r-center) + 0.5 * sum_ij Hessian_ij * mean((r-center)_i*(r-center)_j); average both orientations',
                             note='Exact learned static-to-latent formula, not a p-ratio predictor.'))
        latent = pd.read_csv(folder / 'initial_latents.csv')
        trained = latent.loc[latent.model.eq('trained')].set_index(['source', 'trajectory_id'])
        inputs = torch.load(folder / 'static_inputs.pt', map_location='cpu', weights_only=False)
        assert len(inputs) == 160
        for item in inputs:
            reference = item['ref_edge'].numpy().astype(float)
            value = encode(reference)
            expected = trained.loc[(item['source'], item['trajectory_id']), ['z0', 'z1']].to_numpy(float)
            error = float(np.max(np.abs(value - expected)))
            np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-5)
            validations.append(dict(seed=seed, source=item['source'], trajectory_id=item['trajectory_id'],
                                    max_absolute_formula_error=error))
            centered = np.concatenate([reference, reference * [-1, -1, 1, 1]]) - center
            linear = intercept + gradient @ centered.mean(axis=0)
            quadratic = linear + 0.5 * np.einsum('kij,ij->k', hessian, centered.T @ centered / len(centered))
            for coordinate in range(2):
                approximations.append(dict(seed=seed, source=item['source'], trajectory_id=item['trajectory_id'],
                                           coordinate=f'z{coordinate}', exact=value[coordinate],
                                           linear=linear[coordinate], quadratic=quadratic[coordinate]))
            # Fixed input-channel probes, not realizable graph interventions.
            # Holding a channel at its train mean removes its variation; no
            # response values determine replacement values or channel groups.
            for name, columns in [('stiffness', [3]), ('geometry', [0, 1, 2])]:
                altered = reference.copy()
                altered[:, columns] = mean[columns]
                changed = encode(altered)
                for coordinate in range(2):
                    probes.append(dict(seed=seed, source=item['source'], trajectory_id=item['trajectory_id'],
                                       feature_group=name, coordinate=f'z{coordinate}',
                                       original=float(value[coordinate]), probe=float(changed[coordinate]),
                                       change=float(changed[coordinate] - value[coordinate])))
        for model, table in latent.groupby('model'):
            for source in ('node_low', 'stiffness_low', 'pooled'):
                data = table if source == 'pooled' else table.loc[table.source.eq(source)]
                fit = data.loc[data.trajectory_id.between(40, 79)]
                test = data.loc[data.trajectory_id.between(80, 119)]
                assert len(fit) == len(test) == (80 if source == 'pooled' else 40)
                for features in (['z0'], ['z1'], ['z0', 'z1']):
                    x = np.column_stack([np.ones(len(fit)), fit[features]])
                    coef = np.linalg.lstsq(x, fit.final_endpoint_p_ratio, rcond=None)[0]
                    pred = np.column_stack([np.ones(len(test)), test[features]]) @ coef
                    readouts.append(dict(seed=seed, model=model, source=source,
                                         features='+'.join(features), intercept=float(coef[0]),
                                         coefficients=json.dumps(coef[1:].tolist()),
                                         **metrics(test.final_endpoint_p_ratio, pred)))
                    if model == 'trained':
                        coordinates = [int(name[1]) for name in features]
                        response_formulas.append(dict(
                            seed=seed, source=source, features='+'.join(features),
                            formula='p_hat = intercept + weights @ mean_edges[(tanh(A r+c)+tanh(A D r+c))/2]',
                            intercept=float(coef[0] + coef[1:] @ b2[coordinates]),
                            weights=(coef[1:] @ w2[coordinates]).tolist(),
                            A=a.tolist(), c=c.tolist(), D=[-1, -1, 1, 1],
                            fit_ids=[40, 79], evaluation_ids=[80, 119],
                            note='Response-calibrated static readout: uses held-out p-ratio labels for calibration, NOT the AE decoder or autonomous physics.',
                            **metrics(test.final_endpoint_p_ratio, pred)))
    output = args.results / 'static_formula_analysis'
    output.mkdir(exist_ok=True)
    (output / 'provenance.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=input_hashes, seeds=[123,456,786],
        readout_fit_ids=list(range(40,80)), readout_evaluation_ids=list(range(80,120)),
        target='physical endpoint p-ratio at frame199; 200MD spacing',
        response_used_for_ae_training=False, response_used_for_readout_calibration=True,
        final_test_used=False), indent=2) + '\n')
    (output / 'exact_initial_formulas.json').write_text(json.dumps(formulas, indent=2) + '\n')
    (output / 'calibrated_response_formulas.json').write_text(json.dumps(response_formulas, indent=2) + '\n')
    pd.DataFrame(validations).to_csv(output / 'formula_validation.csv', index=False)
    probe = pd.DataFrame(probes)
    probe.to_csv(output / 'input_channel_probes.csv', index=False)
    summary = []
    for key, data in probe.groupby(['seed', 'source', 'feature_group', 'coordinate']):
        scale = float(data.original.std(ddof=0))
        summary.append(dict(zip(['seed', 'source', 'feature_group', 'coordinate'], key),
                            rms_change=float(np.sqrt(np.mean(data.change ** 2))),
                            centered_change_over_latent_std=float(data.change.std(ddof=0) / scale) if scale > 0 else None,
                            valid=len(data), total=len(data)))
    pd.DataFrame(summary).to_csv(output / 'probe_summary.csv', index=False)
    pd.DataFrame(readouts).to_csv(output / 'heldout_response_readouts.csv', index=False)
    approximation = pd.DataFrame(approximations)
    approximation.to_csv(output / 'taylor_predictions.csv', index=False)
    approximation_summary = []
    for key, data in approximation.groupby(['seed', 'source', 'coordinate']):
        for order in ['linear', 'quadratic']:
            approximation_summary.append(dict(zip(['seed', 'source', 'coordinate'], key),
                                               approximation=order, **metrics(data.exact, data[order])))
    pd.DataFrame(approximation_summary).to_csv(output / 'taylor_summary.csv', index=False)
    (output / 'README.md').write_text(
        '# Static-to-latent formula\n\n'
        'Exact numerical weights: exact_initial_formulas.json. Each initial edge '
        'contributes eight tanh functions of reference dx, dy, length and stiffness; '
        'average both orientations and all edges, then mix into two coordinates. '
        'This is not an exact p-ratio formula.\n\n'
        'Linear/quadratic Taylor approximations use analytic derivatives at the '
        'training feature mean, without fitting response or held-out latent values. '
        'Their accuracy is explicitly tested; use a polynomial interpretation only '
        'if its approximation errors support it. Orientation averaging cancels '
        'odd vector terms, while even geometry moments can survive.\n\n'
        'Response readouts are separately fitted on IDs40–79 and evaluated on '
        'IDs80–119 per family; these are exploratory, previously inspected data. '
        'They must not be presented as autonomous AE predictions. Both coordinates '
        'and both trained/untrained models are reported without response-based selection.\n\n'
        'Channel probes replace geometry or stiffness with training means. These '
        'are input-dependence diagnostics, not physical graph edits or causal importance.\n')
    print(pd.DataFrame(readouts).groupby(['model', 'source', 'features']).r2.agg(['mean', 'std']))
    print('Maximum exact-formula error:', max(row['max_absolute_formula_error'] for row in validations))


if __name__ == '__main__':
    main()
