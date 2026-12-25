"""Use the archived trainer and loader with isolated, independently trained warm weights."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch
import json
import sys
from hpc.experiments.paper_jepa_lowt_v1 import core as J, train
from .warm import OUT, P, ROOT


@contextmanager
def fresh(seed):
    if seed not in P['seeds']:
        raise ValueError(seed)
    folder = OUT/f'warm_s{seed}'
    receipt = json.loads((folder/'completed.json').read_text())
    J.checked(folder/'recipe.json',receipt['recipe_sha256'])
    recipe = json.loads((folder/'recipe.json').read_text())
    if recipe['config']['model_seed'] != seed or receipt['seed'] != seed:
        raise ValueError('Incorrect initialization')
    for path, digest in recipe['code'].items():
        J.checked(ROOT/path,digest)
    spec = deepcopy(J.P)
    entry = dict(checkpoint=str((folder/'ae.pt').relative_to(ROOT)),
                 sha256=receipt['ae_sha256'], recipe_sha256=receipt['recipe_sha256'])
    spec['studies']['forty'].update(seeds=[seed],warm={str(seed):entry})
    with patch.object(J,'P',spec), patch.object(J,'OUT',OUT):
        yield


if __name__=='__main__':
    seed = int(sys.argv[1])
    with fresh(seed):
        train.fit('forty',seed)
        J.load_selected('forty',seed)
