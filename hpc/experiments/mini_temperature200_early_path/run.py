"""Run the frozen two-network early-path matrix after baseline compatibility gates."""
from __future__ import annotations
import argparse, concurrent.futures, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(os.environ['LSS_PROJECT_ROOT']).resolve();OUT=ROOT/'notebooks/results/mini_temperature200_early_path'
PARENT=ROOT/'notebooks/results/mini_temperature200_weak_restoration';FROZEN_SRC=Path(os.environ['LSS_FROZEN_SRC']).resolve()
sys.path.insert(0,str(FROZEN_SRC))
spec=importlib.util.spec_from_file_location('frozen_weak_physical',PARENT/'code_snapshot/run_physical.py')
physical=importlib.util.module_from_spec(spec);spec.loader.exec_module(physical)
STEPS=np.arange(101,dtype=np.int64)*200

def read_dump(path, frame_count):
    lines=Path(path).read_text().splitlines();positions=[];velocities=[];boxes=[];steps=[];offset=0
    while offset<len(lines):
        if lines[offset]!='ITEM: TIMESTEP' or lines[offset+2]!='ITEM: NUMBER OF ATOMS' or not lines[offset+4].startswith('ITEM: BOX BOUNDS'):
            raise ValueError(f'Unexpected dump record at line {offset+1}')
        step=int(lines[offset+1]);count=int(lines[offset+3])
        box=[float(lines[offset+5].split()[0]),float(lines[offset+5].split()[1]),float(lines[offset+6].split()[0]),float(lines[offset+6].split()[1])]
        columns=lines[offset+8].split()
        if columns[:2]!=['ITEM:','ATOMS']:raise ValueError('Dump atom header changed')
        col={name:j for j,name in enumerate(columns[2:])}
        if not all(name in col for name in ('id','x','y','vx','vy')):raise ValueError('Missing dump fields')
        pos=np.full((count,2),np.nan);vel=np.full((count,2),np.nan);seen=np.zeros(count,dtype=bool)
        for line in lines[offset+9:offset+9+count]:
            fields=line.split();atom=int(fields[col['id']])-1
            if atom<0 or atom>=count or seen[atom]:raise ValueError('Invalid atom ID')
            seen[atom]=True;pos[atom]=[float(fields[col['x']]),float(fields[col['y']])];vel[atom]=[float(fields[col['vx']]),float(fields[col['vy']])]
        if not seen.all() or not np.isfinite(pos).all() or not np.isfinite(vel).all() or not np.isfinite(box).all():raise ValueError('Invalid dump frame')
        positions.append(pos);velocities.append(vel);boxes.append(box);steps.append(step);offset+=9+count
    if len(steps)!=frame_count or not np.array_equal(steps,np.arange(frame_count)*200):raise ValueError('Dump frame count/cadence changed')
    positions=np.stack(positions);velocities=np.stack(velocities);boxes=np.asarray(boxes)
    if positions.shape[2]!=2 or velocities.shape!=positions.shape or boxes.shape!=(frame_count,4):raise ValueError('Dump array shape changed')
    return positions,velocities,boxes,np.asarray(steps,dtype=np.int64)

def preflight(out):
    paths=[out/name for name in ('protocol.json','frozen_designs.json','source_manifest.json')]
    protocol,frozen,manifest=[json.loads(p.read_text()) for p in paths]
    if protocol['status']!='declared_before_design_preparation_or_new_physics' or frozen['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=physical.sha(paths[0]) or frozen['selection_sha256']!=physical.sha(out/'selection.json') or frozen['source_manifest_sha256']!=physical.sha(paths[2]) or manifest['protocol_sha256']!=physical.sha(paths[0]) or FROZEN_SRC!=(out/manifest['snapshot_root']/'src').resolve():raise ValueError('Early protocol/source/design identity changed')
    if len(frozen['designs'])!=170 or len(set(d['design_id'] for d in frozen['designs']))!=170:raise ValueError('Early condition count changed')
    for row in manifest['files']:
        if physical.sha(out/manifest['snapshot_root']/row['path'])!=row['sha256']:raise ValueError(f'Frozen source changed {row["path"]}')
    parent_manifest=json.loads((PARENT/'source_manifest.json').read_text())
    if manifest['parent_source_manifest_sha256']!=physical.sha(PARENT/'source_manifest.json') or physical.sha(PARENT/'code_snapshot/run_physical.py')!=next(v['sha256'] for v in parent_manifest['files'] if v['path']=='run_physical.py') or manifest['lammps_wrapper_sha256']!=physical.sha(physical.LMP) or manifest['lammps_binary_sha256']!=physical.sha(physical.BINARY):raise ValueError('Active frozen physical dependency changed')
    for i in (80,84):
        network=protocol['networks'][str(i)]
        if network['thermal_seed']!=904298+i or network['random_seed']!=20261004+i:raise ValueError('Declared seeds changed')
        for name,entry in network['inputs'].items():
            if physical.sha(entry['path'])!=entry['sha256']:raise ValueError(f'Declared input changed {i}/{name}')
        designs=[d for d in frozen['designs'] if d['trajectory_id']==i]
        if len(designs)!=85 or len([d for d in designs if d['arm']=='baseline'])!=1:raise ValueError(f'ID{i} condition matrix changed')
        for d in designs:
            if d['network_sha256']!=network['inputs']['original_network']['sha256']:raise ValueError('Frozen network differs from original')
            for kind in ('network','script'):
                if physical.sha(out/d[f'{kind}_path'])!=d[f'{kind}_sha256']:raise ValueError(f'Frozen input changed {d["design_id"]}/{kind}')
    if (out/'runs').exists():raise FileExistsError('Physical runs already exist')
    return protocol,frozen,manifest

def run_one(out,design,geometry,reference):
    did=design['design_id'];directory=out/'runs'/did;directory.mkdir()
    result={'design_id':did,'trajectory_id':design['trajectory_id'],'arm':design['arm'],'amplitude':design['amplitude'],'orientation':design['orientation'],'trial':design['trial'],'status':'failed','valid':False,'error':None,'job_id':os.environ.get('PBS_JOBID'),'network_sha256':design['network_sha256'],'script_sha256':design['script_sha256'],'started_at_unix':time.time(),'frames_total':101,'frames_valid':0}
    try:
        for kind,dest in (('network','network.lmp'),('script','in.compression')):
            shutil.copyfile(out/design[f'{kind}_path'],directory/dest)
            if physical.sha(directory/dest)!=design[f'{kind}_sha256']:raise ValueError('Copied frozen input hash changed')
        with (directory/'stdout.log').open('w') as stdout,(directory/'stderr.log').open('w') as stderr:
            completed=subprocess.run([str(physical.LMP),'-screen','none','-in','in.compression'],cwd=directory,stdout=stdout,stderr=stderr,check=False,timeout=900)
        result['lammps_returncode']=completed.returncode
        if completed.returncode:raise RuntimeError(f'LAMMPS exited {completed.returncode}')
        trajectory=directory/'trajectory.lammpstrj';pos,vel,box,steps=read_dump(trajectory,101)
        if pos.shape[1]!=reference[0].shape[1]:raise ValueError('Original node count changed')
        np.savez_compressed(directory/'trajectory.npz',positions=pos,velocities=vel,boxes=box,steps=steps)
        result.update(frames_valid=101,trajectory_sha256=physical.sha(trajectory),trajectory_npz_sha256=physical.sha(directory/'trajectory.npz'),trajectory_path=str((directory/'trajectory.npz').relative_to(out)))
        tol=1e-10 if design['arm']=='baseline' else 1e-12
        errors={'frame0_position_max_abs':float(np.max(np.abs(pos[0]-reference[0][0]))),'frame0_velocity_max_abs':float(np.max(np.abs(vel[0]-reference[1][0]))),'frame0_box_max_abs':float(np.max(np.abs(box[0]-reference[2][0])))}
        result.update(errors,frame0_tolerance=tol,frame0_valid=all(v<=tol for v in errors.values()))
        if design['arm']=='baseline':
            result.update(original_path_position_max_abs=float(np.max(np.abs(pos-reference[0]))),original_path_velocity_max_abs=float(np.max(np.abs(vel-reference[1]))),original_path_box_max_abs=float(np.max(np.abs(box-reference[2]))))
        result.update(physical.audit_geometry(pos,box,*geometry))
        result['geometry_evaluation_frames']=101
        axial=float(np.max(np.abs(box[:,:2]-reference[2][:,:2])))
        result.update(axial_box_max_abs=axial,axial_box_parity_valid=axial<=1e-10)
        result['valid']=bool(result['frame0_valid'] and result['geometry_valid'] and result['axial_box_parity_valid'])
        result['status']='completed' if result['valid'] else 'invalid'
        if not result['valid']:result['error']='Frame0, geometry or axial box parity invalid'
    except Exception as error:
        result['error']=f'{type(error).__name__}: {error}'
        log=directory/'log.lammps';result['log_tail']=log.read_text(errors='replace')[-2400:] if log.exists() else ''
    result['finished_at_unix']=time.time();physical.dump(directory/'result.json',result)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('output_root',type=Path);out=parser.parse_args().output_root.resolve()
    if out!=OUT:raise ValueError('Unexpected output root')
    protocol,frozen,manifest=preflight(out);(out/'runs').mkdir();designs=frozen['designs']
    physical.dump(out/'run_batch.json',{'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time(),'protocol_sha256':physical.sha(out/'protocol.json'),'frozen_designs_sha256':physical.sha(out/'frozen_designs.json'),'source_manifest_sha256':physical.sha(out/'source_manifest.json'),'runner_sha256':physical.sha(Path(__file__)),'parent_physical_runner_sha256':physical.sha(PARENT/'code_snapshot/run_physical.py'),'lammps_wrapper_sha256':physical.sha(physical.LMP),'lammps_binary_sha256':physical.sha(physical.BINARY),'planned_design_ids':[d['design_id'] for d in designs],'planned_design_input_sha256':{d['design_id']:{'network':d['network_sha256'],'script':d['script_sha256']} for d in designs},'max_workers':4})
    rows=[]
    for i in (80,84):
        n=protocol['networks'][str(i)];group=[d for d in designs if d['trajectory_id']==i]
        geometry=physical.original_geometry(Path(n['inputs']['original_network']['path']))
        prior=read_dump(n['inputs']['physical_reference_dump']['path'],500)
        reference=tuple(v[:101].copy() for v in prior)
        baseline=next(d for d in group if d['arm']=='baseline')
        row=run_one(out,baseline,geometry,reference);rows.append(row);pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False);print(row['design_id'],row['status'],flush=True)
        if not row['valid']:
            physical.dump(out/'run_complete.json',{'job_id':os.environ.get('PBS_JOBID'),'status':'baseline_compatibility_failed','designs_run':len(rows),'designs_planned':170,'failure_network':i,'finished_at_unix':time.time()})
            raise RuntimeError(f'Baseline ID{i} compatibility failed: {row["error"]}')
        with np.load(out/'runs'/baseline['design_id']/'trajectory.npz') as replay:
            common=tuple(replay[name].copy() for name in ('positions','velocities','boxes','steps'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(run_one,out,d,geometry,common):d['design_id'] for d in group if d['arm']!='baseline'}
            for future in concurrent.futures.as_completed(futures):
                try:row=future.result()
                except Exception as error:
                    did=futures[future];row={'design_id':did,'trajectory_id':i,'status':'failed','valid':False,'error':f'Uncaught {type(error).__name__}: {error}'}
                    directory=out/'runs'/did;directory.mkdir(exist_ok=True);physical.dump(directory/'result.json',row)
                rows.append(row);pd.DataFrame(rows).to_csv(out/'design_progress.csv',index=False);print(row['design_id'],row['status'],flush=True)
    physical.dump(out/'run_complete.json',{'job_id':os.environ.get('PBS_JOBID'),'status':'completed','designs_run':len(rows),'designs_planned':170,'designs_valid':sum(bool(r['valid']) for r in rows),'designs_invalid':sum(not r['valid'] for r in rows),'finished_at_unix':time.time()})
if __name__=='__main__':main()
