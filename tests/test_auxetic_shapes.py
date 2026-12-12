import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('auxetic_shapes',Path(__file__).resolve().parents[1]/'src/lss/dynamics/auxetic_shapes.py')
shapes=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shapes)


def test_endpoint_normalization_preserves_shape_and_reports_invalid():
    physical=np.array([[0,.4,.75,1.],[0,.2,.5,1.]])
    latent=physical*np.array([[4.],[-2.]])
    result=shapes.score(latent,physical)
    assert result['shape_rmse']==0
    assert result['bend_error']==0
    assert result['valid']==result['total']==2
    _,valid=shapes.normalized(np.array([[0.,1.,0.],[0.,.5,1.]]))
    np.testing.assert_array_equal(valid,[False,True])


def test_direction_search_ignores_evaluation_curves():
    t=np.linspace(0,1,21)
    xy=np.array([np.c_[t, (1+i*.1)*t+.2*t*(1-t)] for i in range(5)])
    z=xy@np.array([[.8,-.6],[.6,.8]])
    fit=np.array([True,True,True,False,False])
    before=shapes.search(z,xy,fit,'bend')
    z[~fit]*=100
    xy[~fit]*=-20
    after=shapes.search(z,xy,fit,'bend')
    for a,b in zip(before,after):np.testing.assert_array_equal(a,b)
