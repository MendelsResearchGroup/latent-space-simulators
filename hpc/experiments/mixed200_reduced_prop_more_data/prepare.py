"""Extend the frozen-AE latent training cache to all IDs0..59 per source."""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import time
from pathlib import Path

import torch

import common as M

ROOT=Path(os.environ['LSS_PROJECT_ROOT'])
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mixed200_reduced_prop_more_data'
PROTOCOL=json.loads((CODE/'protocol.json').read_text())


def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C=imported('frozen_count_runner',ROOT/PROTOCOL['count_frozen_code']/'run.py')
F=imported('frozen_prop_prepare',ROOT/PROTOCOL['prop_frozen_code']/'prepare.py')


def main():
    started=time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(123)
    assert M.sha(ROOT/PROTOCOL['frozen_ae'])==PROTOCOL['frozen_ae_sha256']
    assert M.sha(ROOT/PROTOCOL['data_manifest'])==PROTOCOL['data_manifest_sha256']
    assert M.sha(ROOT/PROTOCOL['split'])==PROTOCOL['split_sha256']
    old=ROOT/PROTOCOL['baseline_cache']
    assert M.sha(old/'cache_manifest.json')==PROTOCOL['baseline_cache_manifest_sha256']
    receipt=json.loads((old/'cache_manifest.json').read_text())
    assert receipt['status']=='completed' and receipt['frozen_ae_sha256']==PROTOCOL['frozen_ae_sha256']
    assert M.sha(old/'training.pt')==receipt['files_sha256']['training']
    originals=torch.load(old/'training.pt',map_location='cpu',weights_only=False)
    assert len(originals)==40
    original={(r['source'],r['trajectory_id']):r for r in originals}
    assert len(original)==40
    split=json.loads((ROOT/PROTOCOL['split']).read_text())
    manifest=json.loads((ROOT/PROTOCOL['data_manifest']).read_text())
    assert split['train_ids_by_count']['20']==PROTOCOL['original_train_ids']
    assert split['validation_ids']==list(range(60,80))
    assert split['development_ids']==list(range(80,120))
    train_sims,_=C.load_partitions(manifest,{'sources':PROTOCOL['sources'],
                                             'train_ids':list(range(60))})
    ae,norm=M.load_ae()
    training=[]
    reused=encoded=0
    for sim in train_sims:
        key=(str(sim[0].source_name),int(sim[0].source_sim_id))
        if key in original:
            item=original[key]
            reused+=1
        else:
            item=F.encode(sim,ae,norm,list(range(500)),False)
            encoded+=1
        assert item['source']==key[0] and item['trajectory_id']==key[1]
        assert item['z'].shape==(500,2) and item['context'].shape==(16,)
        training.append(item)
    assert reused==40 and encoded==80 and len(training)==120
    for name in PROTOCOL['sources']:
        assert [r['trajectory_id'] for r in training if r['source']==name]==list(range(60))
    cache=OUT/'cache'
    cache.mkdir(parents=True,exist_ok=False)
    torch.save(training,cache/'training.pt')
    M.dump(cache/'cache_manifest.json',{'status':'completed',
        'job_id':os.environ.get('PBS_JOBID'),'frozen_ae_sha256':PROTOCOL['frozen_ae_sha256'],
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'data_manifest_sha256':M.sha(ROOT/PROTOCOL['data_manifest']),
        'split_sha256':M.sha(ROOT/PROTOCOL['split']),
        'baseline_cache_manifest_sha256':M.sha(old/'cache_manifest.json'),
        'baseline_training_cache_sha256':M.sha(old/'training.pt'),
        'training_sha256':M.sha(cache/'training.pt'),
        'training_ids':list(range(60)),
        'validation_ids':list(range(60,80)),
        'development_ids':list(range(80,120)),
        'sources':PROTOCOL['sources'],'counts':{'training':120,'reused':reused,'new_encoded':encoded},
        'frames_per_training_network':500,'development_used_for_training_or_selection':False,
        'wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=='__main__':
    main()
