import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('latent_axes', Path(__file__).resolve().parents[1]/'src/lss/dynamics/latent_axes.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_rotation_is_orthogonal_and_recovers_rotated_signals():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(100,2))
    angle = .6
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    physical = (z@rotation)*[2,-3]+[.2,.7]
    fit = module.rotation_fit(z,physical)
    np.testing.assert_allclose(fit['rotation'].T@fit['rotation'],np.eye(2),atol=1e-12)
    assert np.linalg.det(fit['rotation']) > .999999
    assert fit['fit_score'] > .99999


def test_evaluation_targets_cannot_select_rotation_or_hypothesis():
    rows=[]
    for source in ['node_low','stiffness_low']:
        for identity in range(4):
            for frame in range(200):
                rows.append(dict(source=source,trajectory_id=identity,frame=frame,
                    z0=identity+frame*.02,z1=identity*.3+(frame*.01)**2,
                    ex=-frame*.0002,ey=(identity+1)*frame*.0001,
                    true_p_ratio=(identity+1)*.5,
                    group='readout fit' if identity<2 else 'readout evaluation'))
    data=pd.DataFrame(rows)
    _,_,first,choice,_=module.interpret_axes(data)
    data.loc[data.group.eq('readout evaluation'),'ey'] *= -30
    _,_,second,new_choice,_=module.interpret_axes(data)
    assert choice == new_choice
    for key in first:
        np.testing.assert_array_equal(first[key]['rotation'],second[key]['rotation'])
        np.testing.assert_array_equal(first[key]['coefficients'],second[key]['coefficients'])
