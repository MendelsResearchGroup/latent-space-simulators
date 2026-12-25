"""Reproduce both stages of the ordinary AE40 fit from independent initializations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import platform
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
OUT = ROOT/'notebooks/results/lens_axis_v1'
P = json.loads((CODE/'protocol.json').read_text())
JOB = 'lens_axis_v1_warm'


def fit(seed):
    from hpc.experiments.paper_jepa_lowt_v1 import core as J
    from hpc.experiments.mini_temperature200_frames500 import train as W
    import torch
    torch.set_num_threads(8)
    W.seed_everything(seed)
    _, template = J._warm_entry('forty', 123)
    recipe = json.loads((template.parent/'recipe.json').read_text())
    folder = OUT/f'warm_s{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    source, cfg = recipe['source'], recipe['config']
    cfg.update(cache_path=str(folder/'ae.pt'), model_seed=seed)
    data = J._data_paths()
    for part in source['dataset_mixture']:
        part['path'] = str(data[part['name']])
        if part['split_indices'] != dict(train=J._ids('forty','train'), val=J._ids('forty','validation'), test=[]):
            raise ValueError('Unexpected split')
    source['path'] = source['dataset_mixture'][0]['path']
    files = [CODE/'warm.py', CODE/'protocol.json', Path(W.__file__), J.CODE/'core.py',
             *sorted((ROOT/'src/lss/dynamics').rglob('*.py'))]
    recipe.update(question=P['question'], seed=seed, job_id=JOB, host=platform.node(),
                  pid=os.getpid(), python=sys.executable, torch=torch.__version__,
                  code={str(f.relative_to(ROOT)):J.sha(f) for f in files})
    J.dump(folder/'recipe.json',recipe)
    print('Starting independent initialization', seed, time.ctime(),flush=True)
    result = W.run_latent_experiment(source,cfg,device='cpu')
    for split, key in [('train','train_data'),('validation','val_data')]:
        for name in J.SOURCES:
            sims = [s for s in result[key] if str(s[0].source_name)==name]
            if ([int(s[0].source_sim_id) for s in sims]!=J._ids('forty',split)
                    or any(len(s)!=500 or int(s[-1].time)!=99800 for s in sims)):
                raise ValueError((split,name))
    result['ae_history'].to_csv(folder/'ae_warmup_history.csv',index=False)
    digest = W.fit_uniform(result,folder,60)
    J.dump(folder/'completed.json',dict(seed=seed,ae_sha256=digest,
           recipe_sha256=J.sha(folder/'recipe.json'),job_id=JOB,finished=time.time()))


def run(seed):
    log = OUT/f'warm_s{seed}.log'
    with log.open('xb') as stream:
        subprocess.run([sys.executable,'-u','-m',__spec__.name,str(seed)],stdout=stream,
                       stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        OUT.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run,P['seeds']))
    else:
        seed=int(sys.argv[1])
        if seed not in P['seeds']:
            raise ValueError(seed)
        fit(seed)
