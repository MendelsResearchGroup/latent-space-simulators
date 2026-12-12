"""Explicit AE20 adapter for the pinned low-temperature JEPA trainer.

The original trainer is an active dependency: it preserves the already tested
mask, scales, optimization, and selection while this study changes exposure.
"""
from functools import lru_cache
import json
from pathlib import Path
import torch
from hpc.experiments.paper_jepa_lowt_v1 import core as base

ROOT, SOURCES, SPATIAL = base.ROOT, base.SOURCES, base.SPATIAL
sha, dump, save, checked = base.sha, base.dump, base.save, base.checked
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/paper_jepa_lowt_rollout_v1'
P = json.loads((CODE / 'protocol.json').read_text())
_manifest = base._manifest


def study_spec(study):
    return P['studies'][study]


def _ids(study, split):
    first, last = study_spec(study)[split + '_ids']
    return list(range(first, last + 1))


def source_spec():
    paths = base._data_paths()
    components = [dict(name=s, label=s, path=str(paths[s]), train_count=20,
                       val_count=20, split_indices={'train':list(range(20)),
                       'val':list(range(20,40)), 'test':[]}) for s in SOURCES]
    return dict(name='joint_low', label='joint_low', path=components[0]['path'],
                dataset_name='joint_low', source_name='joint_low',
                dataset_mixture=components, coordinate_normalization='position_normalization')


@lru_cache(maxsize=3)
def load_split(study, split):
    ids = _ids(study, split)
    results = []
    for source, path in base._data_paths().items():
        component = dict(name=source,label=source,path=str(path),train_count=0,
                         val_count=len(ids),split_indices={'train':[],'val':ids,'test':[]})
        spec = dict(name=source,label=source,path=str(path),dataset_name=source,
                    source_name=source,dataset_mixture=[component],
                    coordinate_normalization='position_normalization')
        _, sims, _, _ = base.resolve_train_val_test(spec,dict(pos_dim=2,
            node_feature_mode='normalized_delta',edge_mode='compact_stored',split_seed=123),split_seed=123)
        assert [int(s[0].source_sim_id) for s in sims] == ids
        assert all(len(s)==500 and all(int(g.time)==t*200 and
            float(g.temperature_K)==1e-7 for t,g in enumerate(s)) for s in sims)
        results.extend(sims)
    return results


def selected_folder(study, seed):
    assert seed in study_spec(study)['seeds']
    return OUT / f'{study}_s{seed}'


def _warm_entry(study, seed):
    folder = selected_folder(study,seed) / 'warm'
    receipt = json.loads((folder/'completed.json').read_text())
    assert receipt['status']=='completed'
    checked(folder/'ae.pt',receipt['checkpoint_sha256'])
    checked(folder/'recipe.json',receipt['recipe_sha256'])
    return dict(sha256=receipt['checkpoint_sha256'],recipe_sha256=receipt['recipe_sha256']), folder/'ae.pt'


def load_warm(study, seed, device='cpu'):
    entry,path = _warm_entry(study,seed)
    bundle = torch.load(path,map_location=device,weights_only=False)
    params = bundle['params']
    keys = ('target_mean','target_std','node_feature_mean','node_feature_std',
            'edge_mean','edge_std','ref_edge_mean','ref_edge_std')
    norm = {k:bundle['stats'][k].to(device) for k in keys}
    ae = base._autoencoder_class('message_passing_reference16')(
        pos_dim=2,node_feature_dim=2,edge_dim=4,hidden_size=96,latent_dim=2,
        latent_tokens=32,reconstruction_dim=2,message_passing_steps=2).to(device)
    ae.set_edge_normalization(norm['edge_mean'],norm['edge_std'],norm['ref_edge_mean'],norm['ref_edge_std'])
    ae.load_state_dict(bundle['ae_state_dict'],strict=True)
    ae.edge_mode='compact_stored'
    SPATIAL.S.widen_node_input(ae)
    ae.eval().requires_grad_(False)
    return ae,norm,dict(warm_ae_sha256=entry['sha256'],warm_recipe_sha256=entry['recipe_sha256'],params=params)


def load_selected(study,seed,device='cpu'):
    ae,norm,warm = load_warm(study,seed,device)
    folder = selected_folder(study,seed)
    receipt = json.loads((folder/'ae_selected_frozen.json').read_text())
    assert receipt['warm_ae_sha256']==warm['warm_ae_sha256']
    checked(folder/'selected_ae.pt',receipt['selected_ae_sha256'])
    state=torch.load(folder/'selected_ae.pt',map_location=device,weights_only=False)
    assert state['epoch']==receipt['selected_epoch'] and state['protocol_sha256']==sha(CODE/'protocol.json')
    ae.load_state_dict(state['ae_state_dict'],strict=True)
    return ae,norm,receipt
