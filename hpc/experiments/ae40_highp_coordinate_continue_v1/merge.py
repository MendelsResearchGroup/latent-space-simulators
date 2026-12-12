"""Freeze all 24 continuation designs before any physical verification."""
from __future__ import annotations
import json,os,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.experiments.ae40_matched_inter_dose_v1.common import sha,dump
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_highp_coordinate_continue_v1'
PARENT=ROOT/'notebooks/results/ae40_matched_inter_exhaust_v1'


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'global_freeze.json').exists():raise FileExistsError('Continuation global freeze already exists')
    protocol=json.loads((CODE/'protocol.json').read_text());protocol_hash=sha(CODE/'protocol.json')
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=protocol_hash or os.environ.get('PBS_JOBID')!=ledger['jobs']['merge']:
        raise ValueError('Merge job/ledger/protocol mismatch')
    hashes_path=OUT/'source_snapshot/hashes.json'
    if ledger['source_snapshot_hashes_sha256']!=sha(hashes_path):raise ValueError('Source snapshot ledger mismatch')
    for relative,expected in json.loads(hashes_path.read_text()).items():
        if sha(ROOT/relative)!=expected or sha(OUT/'source_snapshot'/relative)!=expected:raise ValueError(f'Frozen source changed: {relative}')
    for key,name in (('parent_protocol_sha256','protocol.json'),('parent_frozen_designs_sha256','frozen_designs.json'),('parent_global_freeze_sha256','global_freeze.json'),('parent_physical_completion_sha256','physical_completion.json'),('parent_effects_sha256','exhaust_effects.csv')):
        path=(ROOT/'hpc/experiments/ae40_matched_inter_exhaust_v1' if name=='protocol.json' else PARENT)/name
        if sha(path)!=protocol[key]:raise ValueError(f'Parent artifact changed: {name}')
    rows=[];networks={};receipts={}
    for index in protocol['cohort']['ids']:
        job=ledger['jobs'].get(f'stage_{index}')
        stage_path=OUT/'stage'/f'network_{index:05d}.json';receipt_path=OUT/'stage'/f'network_{index:05d}_receipt.json'
        stage=json.loads(stage_path.read_text());receipt=json.loads(receipt_path.read_text())
        if stage['trajectory_id']!=index or stage['job_id']!=job or stage['protocol_sha256']!=protocol_hash or receipt['job_id']!=job or receipt['stage_sha256']!=sha(stage_path):raise ValueError(f'Stage provenance mismatch: {index}')
        if len(stage['conditions'])!=2 or {c['endpoint'] for c in stage['conditions']}!={'sweep5','terminal'} or receipt['total']!=2 or receipt['feasible']!=sum(c['feasible'] for c in stage['conditions']):raise ValueError(f'Condition matrix mismatch: {index}')
        if stage['continuation_q_difference']>1e-10 or stage['termination'] not in ('no_accepted_full_sweep','two_small_gain_sweeps','attempt_cap','sweep_cap') or len(stage['sweeps'])>20 or len(stage['node_trace'])>3000:raise ValueError(f'Optimizer trace invalid: {index}')
        for c in stage['conditions']:
            if c['trajectory_id']!=index or c['kind']!='top' or c['trial']!=-1 or c['q_gain']< -1e-10:raise ValueError(f'Condition metadata invalid: {index}')
            if c['feasible']:
                for field in ('network','script'):
                    if sha(OUT/c[f'{field}_path'])!=c[f'{field}_sha256']:raise ValueError(f'Frozen input changed: {c["condition_id"]}')
            elif not c['infeasible_reason']:raise ValueError(f'Unlabelled infeasibility: {c["condition_id"]}')
        rows.extend(stage['conditions'])
        networks[str(index)]={key:stage[key] for key in ('trajectory_id','parent_study','parent_terminal_condition_id','parent_terminal_stage_sha256','parent_frozen_designs_sha256','source_network_sha256','selection_sha256','original_fixed_side_indices','thermal_seed','mean_rest','q_at_continuation_start','parent_conditional_ae_q','continuation_q_difference','q_gain_threshold','termination')}
        receipts[str(index)]={'stage_sha256':sha(stage_path),'stage_job_id':job,'stage_receipt_sha256':sha(receipt_path)}
    if len(rows)!=24 or len({c['condition_id'] for c in rows})!=24:raise ValueError('Incomplete global matrix')
    counts={'feasible':sum(c['feasible'] for c in rows),'infeasible':sum(not c['feasible'] for c in rows)}
    dump(OUT/'frozen_designs.json',{'study':protocol['study'],'protocol_sha256':protocol_hash,'networks':networks,'stage_receipts':receipts,'conditions':rows,'counts':counts})
    dump(OUT/'global_freeze.json',{'status':'all_24_conditions_frozen_before_lammps','job_id':os.environ['PBS_JOBID'],'finished_at_unix':time.time(),'protocol_sha256':protocol_hash,'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),'networks_total':12,'conditions_total':24,'feasible_total':counts['feasible'],'infeasible_total':counts['infeasible']})
    print(counts,flush=True)

if __name__=='__main__':main()
