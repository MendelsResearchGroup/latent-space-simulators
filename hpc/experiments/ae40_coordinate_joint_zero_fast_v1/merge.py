"""Freeze all six continued ML designs and three pristine originals globally."""
from __future__ import annotations
import json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_coordinate_joint_zero_fast_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_matched_inter_direction_v1 import rank

def main():
    if (OUT/'global_freeze.json').exists() or (OUT/'frozen_designs.json').exists():raise FileExistsError('Already frozen')
    protocol=json.loads((CODE/'protocol.json').read_text());ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=base.sha(CODE/'protocol.json') or ledger['jobs']['merge']!=os.environ['PBS_JOBID']:
        raise ValueError('Merge/protocol receipt mismatch')
    hashes_path=OUT/'source_snapshot/hashes.json'
    if ledger['source_snapshot_hashes_sha256']!=base.sha(hashes_path):raise ValueError('Snapshot mismatch')
    for relative,expected in json.loads(hashes_path.read_text()).items():
        if base.sha(ROOT/relative)!=expected or base.sha(OUT/'source_snapshot'/relative)!=expected:raise ValueError(relative)
    parent_manifest_path=OUT/'input_snapshot/parent_manifest.json'
    parent_manifest=json.loads(parent_manifest_path.read_text())
    if parent_manifest['protocol_sha256']!=ledger['protocol_sha256'] or parent_manifest['freeze_job_id']!=ledger['jobs']['freeze_parent']:
        raise ValueError('Parent input freeze mismatch')
    manifest=json.loads(base.MANIFEST.read_text());rows=[];networks={};receipts={}
    for index in protocol['ids']:
        arm=protocol['arms'][0];path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
        receipt_path=OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json'
        stage=json.loads(path.read_text());receipt=json.loads(receipt_path.read_text())
        copied=parent_manifest['stages'][str(index)]
        if (stage['trajectory_id']!=index or stage['arm']!=arm or stage['job_id']!=ledger['jobs'][f'stage_{index}_{arm}'] or
            stage['protocol_sha256']!=ledger['protocol_sha256'] or receipt['stage_sha256']!=base.sha(path) or
            receipt['job_id']!=stage['job_id'] or receipt['total']!=2 or
            receipt['feasible']!=sum(c['feasible'] for c in stage['conditions']) or
            stage['parent_stage_sha256']!=copied['stage_sha256'] or stage['parent_manifest_sha256']!=base.sha(parent_manifest_path) or
            stage['parent_raw_q_error']>1e-10 or stage['input_audit']['normalized_target_frames']!=1 or
            len(stage['sweeps'])>120 or len(stage['trace'])>18000 or len(stage['conditions'])!=2 or
            {c['endpoint'] for c in stage['conditions']}!=set(protocol['endpoints'])):
            raise ValueError(f'Stage mismatch: {index}')
        for c in stage['conditions']:
            if c['arm']!=arm or c['trajectory_id']!=index or c['additional_node_attempts']>18000 or c['additional_completed_sweeps']>120:
                raise ValueError('Condition budget/identity mismatch')
            if c['feasible']:
                for field in ('network','script'):
                    if base.sha(OUT/c[f'{field}_path'])!=c[f'{field}_sha256']:raise ValueError('Edited input changed')
            elif not c['infeasible_reason']:raise ValueError('Unlabelled infeasibility')
            rows.append(c)
        receipts[str(index)]={'stage_sha256':base.sha(path),'receipt_sha256':base.sha(receipt_path)}
        record=manifest['datasets']['node_low']['records'][index]
        if base.sha(Path(record['trajectory_path']))!=stage['source_trajectory_sha256']:raise ValueError('Original trajectory changed')
        info=rank.read_network(index,manifest)
        directory=OUT/'frozen_inputs'/f'node_low_{index:05d}_original';directory.mkdir(parents=True,exist_ok=False)
        network=directory/'network.lmp';script=directory/'in.compression'
        shutil.copyfile(info['network'],network)
        source=info['script'].read_text()
        if source.count('run 299800')!=1:raise ValueError('Original thermal script changed')
        script.write_text(source.replace('run 299800','run 10000'))
        if base.sha(network)!=stage['source_network_sha256']:raise ValueError('Original network changed')
        rows.append({'condition_id':f'node_low_{index:05d}_original','trajectory_id':index,'arm':'original',
            'endpoint':'original','kind':'original','trial':-1,'feasible':True,'infeasible_reason':None,
            'network_path':str(network.relative_to(OUT)),'network_sha256':base.sha(network),
            'script_path':str(script.relative_to(OUT)),'script_sha256':base.sha(script)})
        networks[str(index)]={key:stage[key] for key in ('trajectory_id','source_network_sha256','source_trajectory_sha256',
            'original_fixed_side_indices','thermal_seed','mean_rest','parent_condition_id','parent_stage_sha256')}
    if len(rows)!=9 or len({c['condition_id'] for c in rows})!=9:raise ValueError('Incomplete 6+3 matrix')
    base.dump(OUT/'frozen_designs.json',{'study':protocol['study'],'protocol_sha256':ledger['protocol_sha256'],
        'parent_manifest_sha256':base.sha(parent_manifest_path),'networks':networks,'stage_receipts':receipts,
        'conditions':rows,'counts':{'edited':6,'original':3,'feasible':sum(c['feasible'] for c in rows)}})
    base.dump(OUT/'global_freeze.json',{'status':'nine_predeclared_conditions_frozen_before_lammps',
        'job_id':os.environ['PBS_JOBID'],'protocol_sha256':ledger['protocol_sha256'],
        'frozen_designs_sha256':base.sha(OUT/'frozen_designs.json'),'conditions_total':9})

if __name__=='__main__':main()
