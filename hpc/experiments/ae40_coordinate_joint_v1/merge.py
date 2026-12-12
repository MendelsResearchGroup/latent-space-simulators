"""Freeze copied node-only controls and new joint designs before physics."""
from __future__ import annotations
import json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_v1'
PARENT=ROOT/'notebooks/results/ae40_autonomous_improvements_v1'

def copied(row,condition_id,arm):
    directory=OUT/'frozen_inputs'/condition_id;directory.mkdir(parents=True,exist_ok=False)
    result={**row,'condition_id':condition_id,'arm':arm,'parent_condition_id':row['condition_id']}
    for field,name in (('network','network.lmp'),('script','in.compression')):
        source=PARENT/row[f'{field}_path'];target=directory/name
        if base.sha(source)!=row[f'{field}_sha256']:raise ValueError(f'Parent {field} changed')
        shutil.copyfile(source,target)
        result[f'{field}_path']=str(target.relative_to(OUT));result[f'{field}_sha256']=base.sha(target)
    return result

def main():
    if (OUT/'global_freeze.json').exists() or (OUT/'frozen_designs.json').exists():raise FileExistsError('Already frozen')
    protocol=json.loads((CODE/'protocol.json').read_text());ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=base.sha(CODE/'protocol.json') or ledger['jobs']['merge']!=os.environ['PBS_JOBID']:
        raise ValueError('Merge/protocol mismatch')
    hashes_path=OUT/'source_snapshot/hashes.json'
    if base.sha(hashes_path)!=ledger['source_snapshot_hashes_sha256']:raise ValueError('Snapshot mismatch')
    for relative,expected in json.loads(hashes_path.read_text()).items():
        if base.sha(ROOT/relative)!=expected or base.sha(OUT/'source_snapshot'/relative)!=expected:raise ValueError(relative)
    for key,path in (('parent_frozen_designs_sha256',PARENT/'frozen_designs.json'),('parent_global_freeze_sha256',PARENT/'global_freeze.json'),
                     ('parent_physical_completion_sha256',PARENT/'physical_completion.json'),('parent_effects_sha256',PARENT/'physical_effects.csv')):
        if base.sha(path)!=protocol[key]:raise ValueError(f'Pinned parent changed: {key}')
    parent=json.loads((PARENT/'frozen_designs.json').read_text())
    rows=[];networks={};receipts={}
    for index in protocol['ids']:
        stage_path=OUT/'stage'/f'network_{index:05d}.json';receipt_path=OUT/'stage'/f'network_{index:05d}_receipt.json'
        stage=json.loads(stage_path.read_text());receipt=json.loads(receipt_path.read_text());joint=stage['condition']
        if (stage['trajectory_id']!=index or stage['job_id']!=ledger['jobs'][f'stage_{index}'] or
            stage['protocol_sha256']!=ledger['protocol_sha256'] or receipt['stage_sha256']!=base.sha(stage_path) or
            receipt['job_id']!=stage['job_id'] or receipt['total']!=1 or receipt['feasible']!=int(joint['feasible']) or
            stage['input_audit']['normalized_target_frames']!=1 or stage['zero_k_route_parity']>1e-10 or
            stage['parent_baseline_raw_q_parity_abs_error']>1e-10 or joint['attempted_node_slots']>3000 or joint['completed_sweeps']>20):
            raise ValueError(f'Joint stage mismatch: {index}')
        if joint['feasible']:
            for field in ('network','script'):
                if base.sha(OUT/joint[f'{field}_path'])!=joint[f'{field}_sha256']:raise ValueError('Joint input changed')
        elif not joint['infeasible_reason']:raise ValueError('Unlabelled joint infeasibility')
        baseline=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['arm']=='baseline')
        original=next(c for c in parent['conditions'] if c['trajectory_id']==index and c['arm']=='original')
        if not baseline['feasible'] or baseline['q_initial']!=stage['parent_baseline_q_initial']:
            raise ValueError('Parent baseline mismatch')
        if base.sha(PARENT/'stage'/f'network_{index:05d}_baseline.json')!=protocol['parent_baseline_stage_sha256'][str(index)]:
            raise ValueError('Parent baseline stage changed')
        control=copied(baseline,f'node_low_{index:05d}_nodes_only_terminal','nodes_only')
        pristine=copied(original,f'node_low_{index:05d}_original','original')
        for c in (control,joint,pristine):
            if c['trajectory_id']!=index:raise ValueError('Condition network mismatch')
            rows.append(c)
        networks[str(index)]={key:stage[key] for key in ('trajectory_id','source_network_sha256','source_trajectory_sha256','original_fixed_side_indices','thermal_seed','mean_rest')}
        receipts[str(index)]={'stage_sha256':base.sha(stage_path),'receipt_sha256':base.sha(receipt_path),
            'parent_baseline_stage_sha256':protocol['parent_baseline_stage_sha256'][str(index)]}
    if len(rows)!=9 or len({c['condition_id'] for c in rows})!=9:raise ValueError('Incomplete 6+3 matrix')
    base.dump(OUT/'frozen_designs.json',{'study':protocol['study'],'protocol_sha256':ledger['protocol_sha256'],
        'parent_frozen_designs_sha256':protocol['parent_frozen_designs_sha256'],'networks':networks,'stage_receipts':receipts,
        'conditions':rows,'counts':{'edited':6,'original':3,'feasible':sum(c['feasible'] for c in rows)}})
    base.dump(OUT/'global_freeze.json',{'status':'nine_predeclared_conditions_frozen_before_lammps',
        'job_id':os.environ['PBS_JOBID'],'protocol_sha256':ledger['protocol_sha256'],
        'frozen_designs_sha256':base.sha(OUT/'frozen_designs.json'),'conditions_total':9})

if __name__=='__main__':main()
