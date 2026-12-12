"""Verify both frozen seed results and aggregate source-wise OOD metrics."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(os.environ['LSS_PROJECT_ROOT'])
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/lowt200_response_ood_v1'
P=json.loads((CODE/'protocol.json').read_text())
SPLIT=json.loads((ROOT/P['split_manifest']).read_text())


def sha(path:Path)->str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if sha(CODE/'manifest.json') != ledger['code_manifest_sha256'] or \
            sha(ROOT/P['split_manifest']) != P['split_manifest_sha256']:
        raise ValueError('Frozen code/cohort changed')
    result={'study':P['study'],'status':'completed','job_id':os.environ.get('PBS_JOBID'),
            'split_manifest_sha256':P['split_manifest_sha256'],
            'protocol_sha256':sha(CODE/'protocol.json'),
            'code_manifest_sha256':sha(CODE/'manifest.json'),
            'development_ids_only':True,'final_test_used':False,
            'seed_results':{},'failures':[],'aggregate':[]}
    for seed in P['seeds']:
        seed_folder=OUT/f's{seed}'
        stage_receipts={}
        for stage,filename in (('ae','fit_completed.json'),('prop','fit_completed.json'),
                               ('score','completed.json')):
            path=seed_folder/stage/filename
            if not path.exists():
                result['failures'].append({'seed':seed,'stage':stage,
                                           'reason':'missing_completed_receipt',
                                           'job_id':ledger['jobs'].get(f'{stage}{seed}',{}).get('job_id')})
            else:
                stage_receipts[stage]=json.loads(path.read_text())
        if len(stage_receipts)!=3:
            continue
        ae,prop,score=(stage_receipts[k] for k in ('ae','prop','score'))
        if any(r['status']!='completed' or r['seed']!=seed or
               r['protocol_sha256']!=sha(CODE/'protocol.json') for r in (ae,prop,score)):
            raise ValueError(f'Receipt identity mismatch: {seed}')
        if sha(seed_folder/'ae'/'selected.pt')!=ae['selected_checkpoint_sha256'] or \
                sha(seed_folder/'prop'/'selected.pt')!=prop['selected_checkpoint_sha256'] or \
                prop['selected_ae_sha256']!=ae['selected_checkpoint_sha256'] or \
                score['selected_ae_sha256']!=ae['selected_checkpoint_sha256'] or \
                score['selected_prop_sha256']!=prop['selected_checkpoint_sha256']:
            raise ValueError(f'Frozen checkpoint linkage mismatch: {seed}')
        rows=[]
        for cohort in ('validation','iid','ood'):
            for mode in ('ae','rollout'):
                folder=seed_folder/'score'/cohort
                info=score['outputs'][cohort][mode]
                network_path=folder/f'{mode}_per_network.csv'
                summary_path=folder/f'{mode}_source_horizon.csv'
                if sha(network_path)!=info['per_network_sha256'] or \
                        sha(summary_path)!=info['source_horizon_sha256']:
                    raise ValueError(f'Scored artifact changed: {seed}/{cohort}/{mode}')
                network=pd.read_csv(network_path)
                summary=pd.read_csv(summary_path)
                expected={(source,i,h) for source in P['sources']
                          for i in SPLIT['splits'][source][cohort] for h in P['horizons']}
                if len(network)!=len(expected) or \
                        set(zip(network.source,network.trajectory_id,network.horizon))!=expected:
                    raise ValueError(f'Scored IDs changed: {seed}/{cohort}/{mode}')
                for source in P['sources']:
                    for horizon in P['horizons']:
                        part=summary[(summary.source==source)&(summary.horizon==horizon)]
                        if len(part)!=1:
                            raise ValueError('Missing source/horizon summary')
                        item=part.iloc[0]
                        r2=float(item.p_ratio_r2); mae=float(item.p_ratio_mae)
                        rows.append({'cohort':cohort,'mode':mode,'source':source,
                            'horizon':horizon,'p_ratio_r2':r2 if math.isfinite(r2) else None,
                            'p_ratio_mae':mae if math.isfinite(mae) else None,
                            'valid':int(item.valid),'true_valid':int(item.true_valid),
                            'total':int(item.total),'sign_correct':int(item.sign_correct),
                            'sign_total':int(item.sign_total)})
        result['seed_results'][str(seed)]={'ae_job_id':ae['job_id'],
            'prop_job_id':prop['job_id'],'score_job_id':score['job_id'],
            'ae_selected_epoch':ae['selected_epoch'],
            'prop_selected_epoch':prop['selected_epoch'],
            'ae_checkpoint_sha256':ae['selected_checkpoint_sha256'],
            'prop_checkpoint_sha256':prop['selected_checkpoint_sha256'],
            'rows':rows}
    for cohort in ('validation','iid','ood'):
        for mode in ('ae','rollout'):
            for source in P['sources']:
                for horizon in P['horizons']:
                    pair=[(seed,next(r for r in result['seed_results'][str(seed)]['rows']
                          if (r['cohort'],r['mode'],r['source'],r['horizon'])==
                          (cohort,mode,source,horizon))) for seed in P['seeds']
                          if str(seed) in result['seed_results']]
                    values=np.array([r['p_ratio_r2'] for _,r in pair],dtype=float)
                    result['aggregate'].append({'cohort':cohort,'mode':mode,'source':source,
                        'horizon':horizon,'seed_mean_r2':float(values.mean()) if len(values)==2 and
                        np.isfinite(values).all() else None,
                        'seed_sample_sd_r2':float(values.std(ddof=1)) if len(values)==2 and
                        np.isfinite(values).all() else None,
                        'per_seed':[{'seed':seed,**row} for seed,row in pair]})
    if result['failures']:
        result['status']='incomplete'
    path=OUT/'collected.json'
    pending=path.with_suffix('.json.pending')
    pending.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pending.replace(path)
    print(json.dumps({'status':result['status'],'failures':result['failures'],
                      'aggregate_rows':len(result['aggregate'])},indent=2))


if __name__=='__main__':
    main()
