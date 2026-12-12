"""Freeze all twelve ML designs and three pristine controls before verification."""
from __future__ import annotations
import json, os, shutil, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_matched_inter_direction_v1 import rank
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/ae40_autonomous_improvements_v1'

def main():
    if (OUT/'global_freeze.json').exists() or (OUT/'frozen_designs.json').exists():raise FileExistsError('Already frozen')
    protocol=json.loads((CODE/'protocol.json').read_text()); ledger=json.loads((OUT/'job_ledger.json').read_text())
    if ledger['protocol_sha256']!=base.sha(CODE/'protocol.json') or ledger['jobs']['merge']!=os.environ['PBS_JOBID']:
        raise ValueError('Merge receipt mismatch')
    snapshot=OUT/'source_snapshot/hashes.json'
    if base.sha(snapshot)!=ledger['source_snapshot_hashes_sha256']:raise ValueError('Snapshot mismatch')
    for relative,expected in json.loads(snapshot.read_text()).items():
        if base.sha(ROOT/relative)!=expected or base.sha(OUT/'source_snapshot'/relative)!=expected:raise ValueError(relative)
    manifest=json.loads(base.MANIFEST.read_text()); rows=[];networks={};receipts={}
    for index in protocol['ids']:
        stages=[]
        for arm in protocol['arms']:
            path=OUT/'stage'/f'network_{index:05d}_{arm}.json'
            receipt_path=OUT/'stage'/f'network_{index:05d}_{arm}_receipt.json'
            stage=json.loads(path.read_text());receipt=json.loads(receipt_path.read_text());c=stage['condition']
            if (stage['trajectory_id']!=index or stage['arm']!=arm or stage['protocol_sha256']!=ledger['protocol_sha256'] or
                stage['job_id']!=ledger['jobs'][f'stage_{index}_{arm}'] or receipt['stage_sha256']!=base.sha(path) or
                receipt['job_id']!=stage['job_id'] or receipt['total']!=1 or receipt['feasible']!=int(c['feasible']) or
                stage['input_audit']['normalized_target_frames']!=1 or c['attempted_node_slots']>3000 or c['completed_sweeps']>20):
                raise ValueError(f'Stage mismatch: {index} {arm}')
            if c['feasible']:
                for field in ('network','script'):
                    if base.sha(OUT/c[f'{field}_path'])!=c[f'{field}_sha256']:raise ValueError(c['condition_id'])
            elif not c['infeasible_reason']:raise ValueError('Unlabelled infeasibility')
            rows.append(c);stages.append(stage)
            receipts[f'{index}_{arm}']={'stage_sha256':base.sha(path),'receipt_sha256':base.sha(receipt_path)}
        if len({s['source_network_sha256'] for s in stages})!=1 or len({s['original_fixed_side_indices'].__repr__() for s in stages})!=1:
            raise ValueError('Arm source or side mismatch')
        record=manifest['datasets']['node_low']['records'][index]
        if base.sha(Path(record['trajectory_path']))!=stages[0]['source_trajectory_sha256']:raise ValueError('Trajectory changed')
        info=rank.read_network(index,manifest)
        directory=OUT/'frozen_inputs'/f'node_low_{index:05d}_original';directory.mkdir(parents=True,exist_ok=False)
        network=directory/'network.lmp';script=directory/'in.compression'
        shutil.copyfile(info['network'],network)
        source=info['script'].read_text()
        if source.count('run 299800')!=1:raise ValueError('Source script changed')
        script.write_text(source.replace('run 299800','run 10000'))
        if base.sha(network)!=stages[0]['source_network_sha256']:raise ValueError('Original changed')
        rows.append({'condition_id':f'node_low_{index:05d}_original','trajectory_id':index,'arm':'original','endpoint':'original','kind':'original','trial':-1,'feasible':True,'infeasible_reason':None,
            'network_path':str(network.relative_to(OUT)),'network_sha256':base.sha(network),'script_path':str(script.relative_to(OUT)),'script_sha256':base.sha(script),
            'predicted_original':stages[0]['condition']['predicted_original']})
        networks[str(index)]={key:stages[0][key] for key in ('trajectory_id','source_network_sha256','source_trajectory_sha256','original_fixed_side_indices','thermal_seed','mean_rest')}
    if len(rows)!=15 or len({r['condition_id'] for r in rows})!=15:raise ValueError('Incomplete matrix')
    base.dump(OUT/'frozen_designs.json',{'study':protocol['study'],'protocol_sha256':ledger['protocol_sha256'],'networks':networks,'stage_receipts':receipts,'conditions':rows,
        'counts':{'edited':12,'original':3,'feasible':sum(c['feasible'] for c in rows)}})
    base.dump(OUT/'global_freeze.json',{'status':'fifteen_predeclared_conditions_frozen_before_lammps','job_id':os.environ['PBS_JOBID'],
        'protocol_sha256':ledger['protocol_sha256'],'frozen_designs_sha256':base.sha(OUT/'frozen_designs.json'),'conditions_total':15})

if __name__=='__main__':main()
