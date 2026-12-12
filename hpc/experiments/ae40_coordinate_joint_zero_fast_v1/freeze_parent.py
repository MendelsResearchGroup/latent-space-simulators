"""Freeze all three completed raw zero-K terminal states before continuation."""
from __future__ import annotations
import json, os, shutil, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_fast_v1'
PARENT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1.prepare import sha,dump

def main():
    protocol=json.loads((CODE/'protocol.json').read_text())
    ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['jobs']['freeze_parent']!=os.environ['PBS_JOBID'] or ledger['protocol_sha256']!=sha(CODE/'protocol.json'):
        raise ValueError('Parent-freeze job receipt mismatch')
    old_ledger=json.loads((PARENT/'job_ledger.json').read_text())
    if sha(PARENT/'job_ledger.json')!=protocol['parent_job_ledger_sha256']:
        raise ValueError('Parent job ledger changed')
    target=OUT/'input_snapshot'
    target.mkdir(parents=True,exist_ok=False)
    stages={}
    for index in protocol['ids']:
        name=f'network_{index:05d}_node_then_K_zero'
        stage_path=PARENT/'stage'/f'{name}.json'
        receipt_path=PARENT/'stage'/f'{name}_receipt.json'
        receipt=json.loads(receipt_path.read_text())
        stage=json.loads(stage_path.read_text())
        job=old_ledger['jobs'][f'stage_{index}_node_then_K_zero']
        expected=protocol['completed_parent_stage_sha256'].get(str(index))
        if expected is not None and sha(stage_path)!=expected:raise ValueError(f'Pinned parent stage changed: {index}')
        if receipt['stage_sha256']!=sha(stage_path) or receipt['job_id']!=job or receipt['feasible']!=2 or receipt['total']!=2 or \
           stage['job_id']!=job or stage['trajectory_id']!=index:
            raise ValueError(f'Parent terminal receipt mismatch: {index}')
        terminal=next(c for c in stage['conditions'] if c['endpoint']=='sweep240')
        if not terminal['feasible'] or terminal['total_completed_sweeps']>240 or terminal['total_completed_sweeps']<120:
            raise ValueError(f'No feasible terminal parent: {index}')
        copied_stage=target/stage_path.name;copied_receipt=target/receipt_path.name
        shutil.copy2(stage_path,copied_stage);shutil.copy2(receipt_path,copied_receipt)
        if sha(copied_stage)!=sha(stage_path) or sha(copied_receipt)!=sha(receipt_path):raise ValueError('Copy hash mismatch')
        stages[str(index)]={'stage_path':copied_stage.name,'receipt_path':copied_receipt.name,
                            'stage_sha256':sha(copied_stage),'receipt_sha256':sha(copied_receipt),'job_id':job,
                            'condition_id':terminal['condition_id'],'q_final':terminal['q_final'],
                            'parent_completed_sweeps':terminal['total_completed_sweeps'],
                            'parent_carried_early_stop':terminal['carried_early_stop'],
                            'node_ids':len(terminal['node_ids']),'edited_springs':len(terminal['spring_bond_types'])}
    dump(target/'parent_manifest.json',{'study':protocol['study'],'protocol_sha256':sha(CODE/'protocol.json'),
                                        'freeze_job_id':os.environ['PBS_JOBID'],'stages':stages})
    print('frozen parent terminals',stages,flush=True)

if __name__=='__main__':main()
