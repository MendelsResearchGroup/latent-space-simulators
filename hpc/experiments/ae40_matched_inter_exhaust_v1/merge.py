"""Freeze every iterative design before allowing any physical verification."""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_matched_inter_exhaust_v1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'global_freeze.json').exists():
        raise FileExistsError('Global iterative freeze already exists')
    protocol_hash=sha(CODE/'protocol.json')
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=protocol_hash:raise ValueError('Protocol/ledger mismatch')
    source_hashes=json.loads((OUT/'source_snapshot/hashes.json').read_text())
    if ledger['source_snapshot_hashes_sha256']!=sha(OUT/'source_snapshot/hashes.json'):raise ValueError('Snapshot ledger mismatch')
    for rel,expected in source_hashes.items():
        if sha(ROOT/rel)!=expected or sha(OUT/'source_snapshot'/rel)!=expected:raise ValueError(f'Snapshot mismatch: {rel}')
    rows=[];networks={};receipts={}
    for index in range(80,120):
        job=ledger['jobs'].get(f'stage_{index}')
        if not job:raise ValueError(f'Missing stage job: {index}')
        stage_path=OUT/'stage'/f'network_{index:05d}.json'
        receipt_path=OUT/'stage'/f'network_{index:05d}_receipt.json'
        stage=json.loads(stage_path.read_text());receipt=json.loads(receipt_path.read_text())
        if stage['trajectory_id']!=index or stage['job_id']!=job or stage['protocol_sha256']!=protocol_hash or receipt['job_id']!=job or receipt['stage_sha256']!=sha(stage_path):raise ValueError(f'Stage provenance mismatch: {index}')
        if len(stage['conditions'])!=22 or {c['endpoint'] for c in stage['conditions']}!={'step40','terminal'} or stage['termination'] not in ('exhausted','budget_limited') or stage['attempt_count']>1000 or not stage['prefix_checks']:raise ValueError(f'Incomplete stage: {index}')
        if stage['actual_step']>0 and (stage['fd_check'] is None or len(stage['fd_check']['ladder'])!=3 or not stage['fd_check']['feasible'] or stage['fd_check']['cumulative_delta_norm']<=0):raise ValueError(f'Missing feasible gradient check: {index}')
        for endpoint in ('step40','terminal'):
            subset=[c for c in stage['conditions'] if c['endpoint']==endpoint]
            if len(subset)!=11 or {(c['kind'],c['trial']) for c in subset}!={('top',-1),*[('random',j) for j in range(10)]}:raise ValueError(f'Condition matrix mismatch: {index}/{endpoint}')
            top=next(c for c in subset if c['kind']=='top')
            if any(c['attempt_count']!=top['attempt_count'] or c['actual_step']!=top['actual_step'] or c['distinct_moved_count']!=top['distinct_moved_count'] for c in subset):raise ValueError(f'Endpoint metadata mismatch: {index}/{endpoint}')
            if len(top['support_union_node_ids'])!=top['distinct_moved_count'] or any(c['distinct_moved_count']!=sum(any(abs(v)>0 for v in xy) for xy in c['requested_delta_xy']) for c in subset):raise ValueError(f'Permutation support mismatch: {index}/{endpoint}')
            for control in (c for c in subset if c['kind']=='random'):
                expected=sorted(tuple(xy) for xy in top['requested_delta_xy']+[[0.0,0.0]]*(len(control['node_ids'])-top['distinct_moved_count']))
                if len(control['node_ids'])<top['distinct_moved_count'] or sorted(tuple(xy) for xy in control['requested_delta_xy'])!=expected:raise ValueError(f'Permutation vector mismatch: {index}/{endpoint}/{control["trial"]}')
        if receipt['feasible']!=sum(c['feasible'] for c in stage['conditions']) or receipt['total']!=22:raise ValueError(f'Stage count mismatch: {index}')
        for row in stage['conditions']:
            if row['trajectory_id']!=index:raise ValueError('Condition ID mismatch')
            if row['feasible']:
                for kind in ('network','script'):
                    if sha(OUT/row[f'{kind}_path'])!=row[f'{kind}_sha256']:raise ValueError(f'Frozen input changed: {row["condition_id"]}')
            elif not row['infeasible_reason']:raise ValueError(f'No infeasibility reason: {row["condition_id"]}')
        rows.extend(stage['conditions'])
        networks[str(index)]={key:stage[key] for key in ('trajectory_id','parent_study','source_network_sha256','selection_sha256','original_fixed_side_indices','thermal_seed','mean_rest','q_original','fd_check','prefix_checks','initial_support','support_history','retired_groups','retired_node_ids','termination','attempt_count','actual_step')}
        receipts[str(index)]={'stage_sha256':sha(stage_path),'stage_job_id':job,'stage_receipt_sha256':sha(receipt_path)}
    if len(rows)!=880 or len({r['condition_id'] for r in rows})!=880:raise ValueError('Incomplete global matrix')
    counts={'feasible':sum(r['feasible'] for r in rows),'infeasible':sum(not r['feasible'] for r in rows)}
    dump(OUT/'frozen_designs.json',{'study':'ae40_matched_inter_exhaust_v1','protocol_sha256':protocol_hash,'networks':networks,'stage_receipts':receipts,'conditions':rows,'counts':counts})
    dump(OUT/'global_freeze.json',{'status':'all_880_conditions_frozen_before_lammps','job_id':os.getenv('PBS_JOBID'),'finished_at_unix':time.time(),'protocol_sha256':protocol_hash,'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),'networks_total':40,'conditions_total':880,'feasible_total':counts['feasible'],'infeasible_total':counts['infeasible']})
    print(json.dumps(counts),flush=True)

if __name__=='__main__':main()
