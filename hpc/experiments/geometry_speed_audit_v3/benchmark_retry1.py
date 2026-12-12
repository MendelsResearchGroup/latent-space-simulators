"""Exact incremental-geometry parity and contiguous-trace timing."""
from __future__ import annotations
import json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/geometry_speed_audit_v3'
LONG=ROOT/'notebooks/results/ae40_coordinate_joint_long_v1'
PARENT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as baseline
from hpc.experiments.geometry_speed_audit_v2.benchmark import candidate, replay, synthetic, sha, dump
from lss.engineering.fast_geometry import FastGeometryChecker
from lss.engineering.incremental_geometry import IncrementalGeometryChecker, _affected_planar_blocked
from lss.engineering.planarity import PlanarConstraints
IDS=(85,107,115)


def trace_window(info,parent,stage):
    """Replay all accepted edits, retaining complete local trial sequences in two windows."""
    old=next(c for c in parent['conditions'] if c['trajectory_id']==stage['trajectory_id'] and c['endpoint']=='sweep120' and c['kind']=='top')
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    trace=stage['trace'];centers=(len(trace)//4,3*len(trace)//4)
    selected={j for center in centers for j in range(center-20,center+20)}
    cases=[];accepted=0
    for j,row in enumerate(trace):
        node=row['node'];node_id=node['node_id'];gradient=node['gradient_xy']
        if j in selected:
            for route,trials in [('full',node['full_attempts']),('x',node['axis_attempts'].get('x',[])),('y',node['axis_attempts'].get('y',[]))]:
                for trial in trials:
                    proposed=candidate(delta,node_id,gradient,route,trial['halvings'],stage['mean_rest'])
                    cases.append({'previous':delta.copy(),'candidate':proposed,'expected':(True,'valid') if trial['geometry_feasible'] else (False,trial['reason']),
                                  'attempt':j+1,'route':route,'halve':trial['halvings']})
        if node['accepted']:
            accepted+=1;route=node['route'];trials=node['full_attempts'] if route=='full' else node['axis_attempts'][route]
            trial=next(a for a in trials if a['accepted'])
            delta=candidate(delta,node_id,gradient,route,trial['halvings'],stage['mean_rest'])
    terminal=next(c for c in stage['conditions'] if c['endpoint']=='sweep240')
    expected=np.zeros_like(delta);expected[terminal['node_ids']]=np.asarray(terminal['requested_delta_xy'],dtype=float)
    error=float(np.max(np.abs(delta-expected)))
    if error>1e-10:raise ValueError(f'Trace terminal mismatch {error}')
    return cases,{'selected_attempts':len(selected),'selected_proposals':len(cases),'total_accepted_attempts':accepted,'terminal_delta_error':error}


def adversarial_planarity():
    records=[]
    for orientation in ('horizontal','vertical'):
        old=np.array([[0.,0.],[1.,0.],[0.,2.],[1.,2.]])
        new=np.array([[0.,2.],[1.,2.],[0.,0.],[1.,0.]])
        if orientation=='vertical':old=old[:,::-1].copy();new=new[:,::-1].copy()
        planar=PlanarConstraints(old,np.array([[0,2],[1,3]]),np.array([10.,10.]),.1)
        if len(planar.violating_pairs(new)) or not len(planar.swept_pairs(old,new)):
            raise ValueError('Adversarial path did not isolate swept contact')
        if not _affected_planar_blocked(planar,old,new,np.arange(4)):
            raise ValueError('Affected-pair swept contact missed')
        records.append(orientation)
    # One spring was already edited. A later move of another spring must still
    # test the pair against the unchanged edited spring on original-to-current path.
    original=np.array([[0.,0.],[1.,0.],[0.,2.],[1.,2.],[4.,4.],[5.,4.]])
    edges=np.array([[0,2,4],[1,3,5]])
    planar=PlanarConstraints(original,edges,np.array([10.,10.]),.1)
    previous=original.copy();previous[4:,1]+=.4
    candidate=previous.copy();candidate[:2,1]+=.4
    changed=np.flatnonzero(np.any(candidate!=previous,axis=1))
    pair_mask=np.any(np.isin(planar.edges,changed),axis=1)
    pair_mask=pair_mask[planar.i]|pair_mask[planar.j]
    if not np.any(pair_mask & np.any(np.isin(planar.edges[planar.j], [4,5]),axis=1)):
        raise ValueError('Changed/unchanged pair missing')
    for start in (original,previous):
        from lss.engineering.fast_geometry import _planar_blocked
        if _affected_planar_blocked(planar,start,candidate,changed)!=_planar_blocked(planar,start,candidate):
            raise ValueError('Changed/unchanged pair parity mismatch')
    return records+['changed_vs_unchanged_edited_pair']


def cache_cases(info,old_cases):
    zero=np.zeros_like(info['atoms'])
    full=FastGeometryChecker(info)
    valid=[c for c in old_cases if c['expected'][0]]
    if not valid:raise ValueError('No valid proposal for cache cases')
    a=valid[0]['candidate'].copy();p=valid[0]['previous'].copy()
    # Geometry-valid but ML-discarded candidate, rollback and repeated previous.
    cases=[('discarded',a,p),('rollback',p,p),('same_previous',a,p)]
    movable=np.flatnonzero(~full.fixed)
    multi=zero.copy();multi[movable[:2],0]=1e-7
    cases.append(('multi_node',multi,zero))
    invalid_previous=zero.copy();invalid_previous[movable[0],0]=np.nan
    cases.append(('invalid_previous',multi,invalid_previous))
    periodic=zero.copy();periodic[movable[0],0]=float(info['box'][0])
    cases.append(('periodic_winding',periodic,zero))
    return cases


def check_parity(info,inc,cases,label):
    reasons=Counter()
    for name,candidate_delta,previous_delta,expected in cases:
        old=baseline.feasible(info,candidate_delta,previous_delta)
        new=inc.check(candidate_delta,previous_delta)
        if old!=new:raise ValueError(f'{label}/{name}: baseline {old}, incremental {new}')
        if expected is not None and tuple(expected)!=old:raise ValueError(f'{label}/{name}: trace {expected}, baseline {old}')
        reasons[old[1]]+=1
    return reasons


def main():
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol_retry1.json').read_text())
    if protocol['study']!='geometry_speed_audit_v3_retry1' or protocol['ids']!=list(IDS):raise ValueError('Protocol changed')
    for _ in range(30):
        ledger=json.loads((OUT/'job_ledger_retry1.json').read_text())
        if ledger.get('job_id'):break
        time.sleep(1)
    snapshot=OUT/'source_snapshot_retry1/hashes.json'
    if ledger['protocol_sha256']!=sha(CODE/'protocol_retry1.json') or ledger['source_snapshot_sha256']!=sha(snapshot) or ledger['job_id']!=os.environ['PBS_JOBID']:
        raise ValueError('Benchmark receipt mismatch')
    for relative,expected in json.loads(snapshot.read_text()).items():
        if sha(ROOT/relative)!=expected or sha(OUT/'source_snapshot_retry1'/relative)!=expected:raise ValueError(f'Source changed: {relative}')
    for relative,expected in protocol['source_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError(f'Pinned source changed: {relative}')
    if sha(PARENT/'frozen_designs.json')!=protocol['parent_frozen_designs_sha256']:raise ValueError('Frozen starts changed')
    adversarial=adversarial_planarity()
    manifest=json.loads(baseline.MANIFEST.read_text());parent=json.loads((PARENT/'frozen_designs.json').read_text())
    loaded={};timing_cases={};parity=[];setup={}
    for index in IDS:
        info=(baseline.old_rank if index<90 else baseline.new_rank).read_network(index,manifest)
        if sha(info['network'])!=protocol['original_network_sha256'][str(index)]:raise ValueError('Network changed')
        stage_path=LONG/'stage'/f'network_{index:05d}_node_then_K.json'
        if sha(stage_path)!=protocol['stage_sha256'][str(index)]:raise ValueError('Trace changed')
        stage=json.loads(stage_path.read_text())
        t0=time.perf_counter();fast=FastGeometryChecker(info);fast_setup=time.perf_counter()-t0
        t0=time.perf_counter();inc=IncrementalGeometryChecker(info);inc_setup=time.perf_counter()-t0
        selected,rare,error=replay(info,parent,stage)
        extras=synthetic(info,fast,selected,rare)
        cases=[(str(j),c['candidate'],c['previous'],c['expected']) for j,c in enumerate(selected+extras)]
        cases.extend((name,d,p,None) for name,d,p in cache_cases(info,selected))
        reason=check_parity(info,inc,cases,f'id{index}')
        timed,trace_summary=trace_window(info,parent,stage)
        reason.update(check_parity(info,inc,[(f'trace{j}',c['candidate'],c['previous'],c['expected']) for j,c in enumerate(timed)],f'id{index}'))
        timing_cases[index]=timed;loaded[index]=(info,fast,inc)
        parity.append({'id':index,'cases':len(cases)+len(timed),'reasons':dict(reason),'trace':trace_summary,'replay_error':error})
        setup[str(index)]={'fast_seconds':fast_setup,'incremental_seconds':inc_setup}
        print('parity',index,len(cases)+len(timed),'passed',flush=True)
    durations={label:[] for label in ('baseline','fast','incremental')}
    by_id={str(i):{label:[] for label in durations} for i in IDS}
    certifications={str(i):0 for i in IDS}
    for repeat in range(protocol['repeats']):
        order=('baseline','fast','incremental') if repeat%2==0 else ('incremental','fast','baseline')
        for label in order:
            total=0.0
            for index in IDS:
                info,fast,_=loaded[index]
                checker=IncrementalGeometryChecker(info) if label=='incremental' else fast
                cases=timing_cases[index]
                started=time.perf_counter()
                for case in cases:
                    if label=='baseline':baseline.feasible(info,case['candidate'],case['previous'])
                    else:checker.check(case['candidate'],case['previous'])
                elapsed=time.perf_counter()-started
                by_id[str(index)][label].append(elapsed);total+=elapsed
                if label=='incremental' and repeat==0:
                    certifications[str(index)]=checker.certification_count
            durations[label].append(total)
        print('timing repeat',repeat+1,'complete',flush=True)
    medians={label:float(np.median(seconds)) for label,seconds in durations.items()}
    result={'study':protocol['study'],'job_id':os.environ['PBS_JOBID'],'protocol_sha256':sha(CODE/'protocol_retry1.json'),
            'parity_total':sum(r['cases'] for r in parity),'parity_mismatches':0,'per_id':parity,
            'adversarial':adversarial,'timing_seconds':durations,'timing_by_id_seconds':by_id,
            'setup_seconds':setup,'full_certification_calls':certifications,
            'certified_cache_hits':{str(i):len(timing_cases[i])-certifications[str(i)] for i in IDS},
            'median_seconds':medians,
            'speedup_vs_baseline':medians['baseline']/medians['incremental'],
            'speedup_vs_fast_v2':medians['fast']/medians['incremental']}
    dump(OUT/'benchmark_retry1.json',result)
    print(json.dumps({k:result[k] for k in ('parity_total','parity_mismatches','median_seconds','speedup_vs_baseline','speedup_vs_fast_v2')},indent=2),flush=True)

if __name__=='__main__':main()
