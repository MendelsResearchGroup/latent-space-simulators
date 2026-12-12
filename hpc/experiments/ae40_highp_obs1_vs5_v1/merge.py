"""Freeze the complete 12 x 2 x 2 fresh-start window matrix before physics."""
from __future__ import annotations
import json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.experiments.ae40_matched_inter_dose_v1.common import sha,dump
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_highp_obs1_vs5_v1'
ARMS=('static1','early5')


def main():
    if (OUT/'frozen_designs.json').exists() or (OUT/'global_freeze.json').exists():raise FileExistsError('Global freeze already exists')
    protocol=json.loads((CODE/'protocol.json').read_text());protocol_hash=sha(CODE/'protocol.json')
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=protocol_hash or ledger['jobs']['merge']!=os.environ.get('PBS_JOBID'):raise ValueError('Merge provenance mismatch')
    hashes=OUT/'source_snapshot/hashes.json'
    if ledger['source_snapshot_hashes_sha256']!=sha(hashes):raise ValueError('Source snapshot ledger mismatch')
    for relative,expected in json.loads(hashes.read_text()).items():
        if sha(ROOT/relative)!=expected or sha(OUT/'source_snapshot'/relative)!=expected:raise ValueError(f'Frozen source changed: {relative}')
    rows=[];networks={};receipts={}
    for index in protocol['cohort']['ids']:
        arms={};original=None
        for arm in ARMS:
            job=ledger['jobs'].get(f'stage_{index}_{arm}')
            stage_path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
            receipt_path=OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json'
            stage=json.loads(stage_path.read_text());receipt=json.loads(receipt_path.read_text())
            if stage['trajectory_id']!=index or stage['arm']!=arm or stage['job_id']!=job or stage['protocol_sha256']!=protocol_hash or receipt['job_id']!=job or receipt['stage_sha256']!=sha(stage_path):raise ValueError(f'Stage receipt mismatch: {index}/{arm}')
            if stage['frames']!=protocol['arms'][arm]['frames'] or stage['input_audit']['max_loaded_target_frame']!=max(stage['frames']) or stage['input_audit']['normalized_target_frames']!=max(stage['frames'])+1 or max(stage['zero_edit_parity'].values())>1e-5 or len(stage['conditions'])!=2 or {c['endpoint'] for c in stage['conditions']}!={'sweep5','terminal'} or receipt['total']!=2 or receipt['feasible']!=sum(c['feasible'] for c in stage['conditions']):raise ValueError(f'Stage input/matrix invalid: {index}/{arm}')
            if stage['termination'] not in ('no_accepted_full_sweep','two_small_gain_sweeps','sweep_cap','attempt_cap') or len(stage['sweeps'])>20 or len(stage['node_trace'])>3000:raise ValueError(f'Optimizer trace invalid: {index}/{arm}')
            if original is None:original={key:stage[key] for key in ('trajectory_id','source_network_sha256','source_trajectory_sha256','original_fixed_side_indices','thermal_seed','mean_rest')}
            elif any(stage[key]!=original[key] for key in original):raise ValueError(f'Arm originals differ: {index}')
            for c in stage['conditions']:
                if c['trajectory_id']!=index or c['arm']!=arm or c['kind']!='top' or c['trial']!=-1 or c['q_gain']< -1e-10:raise ValueError(f'Condition metadata invalid: {index}/{arm}')
                if c['feasible']:
                    for field in ('network','script'):
                        if sha(OUT/c[f'{field}_path'])!=c[f'{field}_sha256']:raise ValueError(f'Frozen input changed: {c["condition_id"]}')
                elif not c['infeasible_reason']:raise ValueError(f'Unlabelled infeasibility: {c["condition_id"]}')
            rows.extend(stage['conditions'])
            arms[arm]={'stage_sha256':sha(stage_path),'stage_job_id':job,'stage_receipt_sha256':sha(receipt_path),
                       'frames':stage['frames'],'input_audit':stage['input_audit'],'target_progress':stage['target_progress'],
                       'directions':stage['directions'],'zero_edit_parity':stage['zero_edit_parity'],'q0':stage['q0'],'termination':stage['termination']}
        networks[str(index)]={**original,'arms':arms};receipts[str(index)]={arm:arms[arm]['stage_receipt_sha256'] for arm in ARMS}
    if len(rows)!=48 or len({c['condition_id'] for c in rows})!=48:raise ValueError('Incomplete global matrix')
    counts={'feasible':sum(c['feasible'] for c in rows),'infeasible':sum(not c['feasible'] for c in rows)}
    dump(OUT/'frozen_designs.json',{'study':protocol['study'],'protocol_sha256':protocol_hash,'networks':networks,'stage_receipts':receipts,'conditions':rows,'counts':counts})
    dump(OUT/'global_freeze.json',{'status':'all_48_conditions_frozen_before_lammps','job_id':os.environ['PBS_JOBID'],'finished_at_unix':time.time(),'protocol_sha256':protocol_hash,'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),'networks_total':12,'conditions_total':48,'feasible_total':counts['feasible'],'infeasible_total':counts['infeasible']})
    print(counts,flush=True)

if __name__=='__main__':main()
