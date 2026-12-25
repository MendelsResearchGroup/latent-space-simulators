"""Resolve the exact seed-matched model, normalizers and selected propagator."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
from hpc.experiments.paper_jepa_lowt_v1 import core as J

CODE = Path(__file__).resolve().parent
P = json.loads((CODE/'protocol.json').read_text())
RESULTS = J.ROOT/'notebooks/results'
OUT = RESULTS/P['job']
BASE = deepcopy(J.P)


def read(p):
    return json.loads(p.read_text())


@contextmanager
def fit_context(seed, arm):
    if seed not in P['seeds'] or arm not in ('node','edge'):
        raise ValueError((seed,arm))
    spec = deepcopy(BASE)
    if arm=='node' and seed==123:
        root=RESULTS/'paper_jepa_lowt_v1'
    else:
        root=RESULTS/'lens_axis_v1' if arm=='node' else OUT/'masked'
        folder=OUT/f'warm_edge2_s{seed}' if arm=='edge' else root/f'warm_s{seed}'
        done=read(folder/'completed.json')
        J.checked(folder/'recipe.json',done['recipe_sha256'])
        if done['seed']!=seed or read(folder/'recipe.json')['config']['model_seed']!=seed:
            raise ValueError('Mismatched warm seed')
        if arm=='edge':
            if (done['arm'],done['dim'])!=('edge',2):
                raise ValueError('Incorrect warm arm')
            J.checked(CODE/'protocol.json',read(folder/'recipe.json')['code'][str((CODE/'protocol.json').relative_to(J.ROOT))])
        entry=dict(checkpoint=str((folder/'ae.pt').relative_to(J.ROOT)),
                   sha256=done['ae_sha256'],recipe_sha256=done['recipe_sha256'])
        spec['studies']['forty'].update(seeds=[seed],warm={str(seed):entry})
    with patch.multiple(J,P=spec,OUT=root):
        yield


def load(seed,arm):
    """Unmasked weights only. The extra flag column is identically zero."""
    with fit_context(seed,arm):
        ae,norm,receipt=J.load_warm('forty',seed)
        entry,path=J._warm_entry('forty',seed)
        assert receipt['warm_ae_sha256']==entry['sha256']
        return ae,norm,dict(seed=seed,arm=arm,masked_training=False,
            selected_ae_sha256=entry['sha256'],recipe_sha256=entry['recipe_sha256'],
            checkpoint=str(path.relative_to(J.ROOT)),response_informed_selection=False)


def prop_path(seed,arm):
    path=OUT/f'capacity/{arm}2_s{seed}/propagator/selected_propagator.pt'
    selection=read(path.with_name('selection.json'))
    J.checked(path,selection['selected_propagator_sha256'])
    with fit_context(seed,arm):
        entry,_=J._warm_entry('forty',seed)
    if selection['ae_selected_sha256']!=entry['sha256']:
        raise ValueError('Mismatched AE and propagator')
    return path
