"""Rank the prespecified union on old validation only; require three seeds."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/paper_gnn_stability_v1'
PRIOR=ROOT/'notebooks/results/paper_gnn_tuning_v1'
OLD=ROOT/'notebooks/results/paper_matched_gnn60_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from hpc.experiments.paper_gnn_stability_v1.run import P,sha,dump
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
ORDER=[P['baseline_config'],*P['prior_config_order'],*P['config_order']]

def selected(config,seed):
    if config==P['baseline_config'] and seed in (123,456):
        path=OLD/f'gnn_s{seed}/selected_frozen.json';expected=P[f'baseline_seed{seed}_selected_sha256']
    elif config in P['prior_configs'] and seed==123:
        path=PRIOR/f'{config}_s123/selected_frozen.json';expected=None
    else:
        path=OUT/f'{config}_s{seed}/selected_frozen.json';expected=None
    if not path.exists():return None
    if expected and sha(path)!=expected:raise ValueError(f'Pinned baseline changed: {seed}')
    row=json.loads(path.read_text())
    if row['status']!='frozen_before_transfer' or row['seed']!=seed:raise ValueError('Selected receipt mismatch')
    return {'score':float(row['selection_validation_h200_mean_r2']),
            'receipt_sha256':sha(path),'selected_epoch':row['selected_epoch']}

def parameters(config):
    c=(P['configs'][config] if config in P['configs'] else
       P['baseline_repeat_config'] if config==P['baseline_config'] else P['prior_configs'][config])
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=c['width'],steps=c['depth'])
    return sum(p.numel() for p in model.parameters())

def screen():
    for config in P['prior_config_order']:
        if not (PRIOR/f'{config}_s123/fit_completed.json').exists():
            raise RuntimeError(f'Original screen incomplete: {config}')
    for config in P['config_order']:
        if not (OUT/f'{config}_s123/fit_completed.json').exists():
            raise RuntimeError(f'Stability screen incomplete: {config}')
    if sha(PRIOR/'job_ledger.json')!=P['prior_tuning_job_ledger_sha256'] or \
       sha(PRIOR/'source_snapshot/hashes.json')!=P['prior_tuning_snapshot_hashes_sha256']:
        raise ValueError('Original tuning source/job receipt changed')
    candidates=[];failures=[]
    for config in ORDER:
        item=selected(config,123)
        if item is None:
            failures.append({'config':config,'reason':'no_eligible_selected_checkpoint'})
        else:candidates.append({'config':config,'seed123':item,'parameters':parameters(config)})
    if len(candidates)<2:raise RuntimeError('Fewer than two eligible configurations')
    candidates.sort(key=lambda r:(-r['seed123']['score'],r['parameters'],ORDER.index(r['config'])))
    finalists=candidates[:2]
    dump(OUT/'screen_selection.json',{'status':'two_validation_finalists_frozen',
        'protocol_sha256':sha(CODE/'protocol.json'),'ranked':candidates,'failures':failures,
        'finalists':finalists,'max2k_transfer_used_for_selection':False})
    print([r['config'] for r in finalists])

def repeat():
    path=OUT/'screen_selection.json';screen=json.loads(path.read_text())
    if screen['protocol_sha256']!=sha(CODE/'protocol.json'):raise ValueError('Screen protocol changed')
    complete=[];missing=[]
    for row in screen['finalists']:
        config=row['config'];scores=[]
        for seed in (123,*P['repeat_seeds']):
            item=selected(config,seed)
            if item is None:missing.append((config,seed))
            else:scores.append({'seed':seed,**item})
        if len(scores)==3:complete.append({'config':config,'parameters':row['parameters'],
            'seed_scores':scores,'mean_validation_score':sum(r['score'] for r in scores)/3})
    if missing:
        dump(OUT/'repeat_selection.json',{'status':'incomplete_no_transfer_selection',
            'missing_or_failed_seeds':missing,'protocol_sha256':sha(CODE/'protocol.json'),
            'screen_selection_sha256':sha(path)})
        print('incomplete',missing);return
    complete.sort(key=lambda r:(-r['mean_validation_score'],r['parameters'],ORDER.index(r['config'])))
    dump(OUT/'repeat_selection.json',{'status':'three_seed_validation_selection_frozen',
        'winner':complete[0],'ranked':complete,'protocol_sha256':sha(CODE/'protocol.json'),
        'screen_selection_sha256':sha(path),'max2k_transfer_used_for_selection':False})
    print('winner',complete[0]['config'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('screen','repeat'))
    args=parser.parse_args()
    if args.phase=='screen':screen()
    else:repeat()

if __name__=='__main__':main()
