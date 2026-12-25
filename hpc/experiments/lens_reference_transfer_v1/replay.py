"""Consume immutable original and terminal networks. No thermal outcomes enter design."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
import os, time, sys, platform, shutil
import torch
from .design import F,P,OUT,read,save,PARENT
from . import thermal

def replay(t):
    folder=Path(t['folder'])
    network=folder/'network.lmp' if t['arm']=='original' else F.OUT/t['case']/'edited/network.lmp'
    case=OUT/'thermal'/t['uid']
    result=thermal.run(network,folder/'template',case,t['temp'],t['thermal_seed'])
    if result['valid']:
        assert result['n_frames']==result['geometry_metrics']['geometry_checked']==200
    return dict(t,**{k:result[k] for k in ('p_boundary','p_box','valid','reason','n_frames')},
          result_sha256=P.sha(case/'result.json'),network_sha256=result['receipts']['network_sha256'])

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(13)
    plan=read(OUT/'plan.json')
    lock=P.sha(OUT/'plan.json')
    if lock!=read(OUT/'lock.json')['sha256'] or plan['parent']!=PARENT:raise ValueError('Plan seal mismatch')
    for path,digest in plan['hashes'].items():
        if P.sha(path)!=digest:raise ValueError('Input changed: '+path)
    thermal._historical_verifier()
    path=Path(__file__).resolve()
    shutil.copyfile(path,OUT/'snapshot'/path.name)
    save(OUT/'thermal_start.json',dict(lock=lock,pid=os.getpid(),host=platform.node(),python=sys.executable,
         code=P.sha(path),started=time.time(),workers=plan['thermal_workers']))
    todo=plan['thermal']
    running={}
    finished=[]
    workers=plan['thermal_workers']
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        while todo or running:
            available=[]
            if len(running)<workers:
                for t in todo:
                    if t['arm']=='original':
                        available.append(t)
                    else:
                        folder=F.OUT/t['case']
                        if (folder/'seal.json').is_file():available.append(t)
                        elif (folder/'result.json').is_file() or (F.OUT/'completed.json').is_file():
                            available.append(t)
                    if len(available)>=workers-len(running):break
                for t in available:
                    todo.remove(t)
                    if t['arm']!='original' and not (F.OUT/t['case']/'seal.json').exists():
                        finished.append(dict(t,valid=False,p_boundary=None,p_box=None,n_frames=0,
                                             reason='Upstream design failed before sealing'))
                        save(OUT/'thermal_results.json',finished)
                    else:
                        running[pool.submit(replay,t)]=t
            if not running:
                if todo and not available:
                    seq=OUT.parent/'remote_jobs/lens_invariant_fresh_sequence_v1/completed.json'
                    if seq.is_file() and read(seq)['exit_code']:raise RuntimeError('Upstream queue stopped')
                    time.sleep(20)
                continue
            batch,_=wait(running,return_when=FIRST_COMPLETED)
            for fut in batch:
                t=running.pop(fut)
                row=fut.result()
                finished.append(row)
                print(time.ctime(),len(finished),t['uid'],row['valid'],row['reason'],flush=True)
                save(OUT/'thermal_results.json',finished)
    assert len(finished)==len({t['uid'] for t in finished})==1352
    save(OUT/'thermal_done.json',dict(lock=lock,valid=sum(t['valid'] for t in finished),total=len(finished),
         digest=P.sha(OUT/'thermal_results.json'),time=time.time()))
if __name__=='__main__':main()
