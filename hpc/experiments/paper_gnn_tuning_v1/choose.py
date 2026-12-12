"""Choose validation-only finalists; require all three seeds before final ranking."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/paper_gnn_tuning_v1'
OLD=ROOT/'notebooks/results/paper_matched_gnn60_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from hpc.experiments.paper_gnn_tuning_v1.run import P,sha,dump
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN

def selected(config,seed):
    if config==P['baseline_config'] and seed in (123,456):
        path=OLD/f'gnn_s{seed}/selected_frozen.json'
        expected=P[f'baseline_seed{seed}_selected_sha256']
    else:
        path=OUT/f'{config}_s{seed}/selected_frozen.json';expected=None
    if not path.exists():return None
    if expected and sha(path)!=expected:raise ValueError(f'Pinned baseline changed: {seed}')
    row=json.loads(path.read_text())
    if row['status']!='frozen_before_transfer' or row['seed']!=seed:raise ValueError('Selected receipt mismatch')
    return {'score':float(row['selection_validation_h200_mean_r2']),
            'receipt_sha256':sha(path),'selected_epoch':row['selected_epoch']}

def parameter_count(config):
    c=P['baseline_repeat_config'] if config==P['baseline_config'] else P['configs'][config]
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=c['width'],steps=c['depth'])
    return sum(p.numel() for p in model.parameters())

def screen():
    for config in P['config_order']:
        completion=OUT/f'{config}_s123/fit_completed.json'
        if not completion.exists():raise RuntimeError(f'Screen still incomplete: {config}')
        row=json.loads(completion.read_text())
        if row['status'] not in ('completed','selection_failure'):raise ValueError('Unknown fit status')
    candidates=[]
    for config in [P['baseline_config'],*P['config_order']]:
        item=selected(config,123)
        if item is not None:candidates.append({'config':config,'seed123':item,'parameters':parameter_count(config)})
    if len(candidates)<2:raise RuntimeError('Fewer than two eligible configs')
    order=[P['baseline_config'],*P['config_order']]
    candidates.sort(key=lambda r:(-r['seed123']['score'],r['parameters'],order.index(r['config'])))
    finalists=candidates[:2]
    dump(OUT/'screen_selection.json',{'status':'two_validation_finalists_frozen','protocol_sha256':sha(CODE/'protocol.json'),
        'baseline_seed123_sha256':P['baseline_seed123_selected_sha256'],'ranked':candidates,'finalists':finalists})
    print([r['config'] for r in finalists])

def repeat():
    screen_path=OUT/'screen_selection.json';frozen=json.loads(screen_path.read_text())
    if frozen['protocol_sha256']!=sha(CODE/'protocol.json'):raise ValueError('Screen protocol changed')
    finalists=[];missing=[]
    for row in frozen['finalists']:
        config=row['config'];scores=[]
        for seed in (123,*P['repeat_seeds']):
            item=selected(config,seed)
            if item is None:missing.append((config,seed))
            else:scores.append({'seed':seed,**item})
        if len(scores)==3:finalists.append({'config':config,'parameters':row['parameters'],
            'seed_scores':scores,'mean_validation_score':sum(r['score'] for r in scores)/3})
    if missing:
        dump(OUT/'repeat_selection.json',{'status':'incomplete_no_transfer_selection','missing_or_failed_seeds':missing,
            'protocol_sha256':sha(CODE/'protocol.json'),'screen_selection_sha256':sha(screen_path)})
        print('incomplete',missing);return
    order=[P['baseline_config'],*P['config_order']]
    finalists.sort(key=lambda r:(-r['mean_validation_score'],r['parameters'],order.index(r['config'])))
    dump(OUT/'repeat_selection.json',{'status':'three_seed_validation_selection_frozen','winner':finalists[0],
        'ranked':finalists,'protocol_sha256':sha(CODE/'protocol.json'),
        'screen_selection_sha256':sha(screen_path),'max2k_transfer_used_for_selection':False})
    print('winner',finalists[0]['config'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('screen','repeat'))
    args=parser.parse_args()
    if args.phase=='screen':screen()
    else:repeat()

if __name__=='__main__':main()
