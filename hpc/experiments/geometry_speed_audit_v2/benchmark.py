"""Pinned proposal replay, exact-decision parity and warmed geometry timing."""
from __future__ import annotations
import argparse,cProfile,csv,hashlib,json,math,os,pstats,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/geometry_speed_audit_v2'
LONG=ROOT/'notebooks/results/ae40_coordinate_joint_long_v1'
PARENT=ROOT/'notebooks/results/ae40_highp_autonomous_coordinate_120_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT.parent/'MetaForge/src')]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as baseline
from lss.engineering.fast_geometry import FastGeometryChecker,_planar_blocked
from lss.engineering.planarity import PlanarConstraints

IDS=(85,107,115)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def choose(items,count):
    if len(items)<count:raise ValueError(f'Only {len(items)} cases for requested {count}')
    return {items[int(round(j*(len(items)-1)/(count-1)))] for j in range(count)}

def vector(gradient,route):
    result=np.asarray(gradient,dtype=float).copy()
    if route in ('x','y'):
        result[1 if route=='x' else 0]=0
    return result

def candidate(delta,node,gradient,route,halve,rest):
    direction=vector(gradient,route);norm=float(np.linalg.norm(direction))
    if norm<=0 or not math.isfinite(norm):raise ValueError('Recorded proposal has zero gradient')
    unit=-direction/norm
    output=delta.copy();output[node]+=.01*rest*unit/2**halve
    return output

def replay(info,parent,stage):
    old=next(c for c in parent['conditions'] if c['trajectory_id']==stage['trajectory_id'] and c['endpoint']=='sweep120' and c['kind']=='top')
    delta=np.zeros_like(info['atoms']);delta[old['node_ids']]=np.asarray(old['requested_delta_xy'],dtype=float)
    trace=stage['trace'];accepted=[j for j,r in enumerate(trace) if r['node']['accepted']]
    rejected=[j for j,r in enumerate(trace) if not r['node']['accepted'] and r['node']['full_attempts']]
    selected=choose(accepted,16)|choose(rejected,144)
    selected_cases=[];rare={}
    for j,row in enumerate(trace):
        node=row['node'];node_id=node['node_id'];gradient=node['gradient_xy']
        if j in selected:
            route=node['route'] if node['accepted'] else 'full'
            trials=node['full_attempts'] if route=='full' else node['axis_attempts'][route]
            trial=next((a for a in trials if a['accepted']),trials[0])
            proposed=candidate(delta,node_id,gradient,route,trial['halvings'],stage['mean_rest'])
            expected=(True,'valid') if trial['geometry_feasible'] else (False,trial['reason'])
            selected_cases.append({'previous':delta.copy(),'candidate':proposed,'expected':expected,'origin':'replay','attempt':j+1})
        for trial in node['full_attempts']:
            reason=trial['reason']
            if reason in ('model_planarity_or_path','physical_planarity_or_path','physical_length') and reason not in rare:
                proposed=candidate(delta,node_id,gradient,'full',trial['halvings'],stage['mean_rest'])
                rare[reason]={'previous':delta.copy(),'candidate':proposed,'expected':(False,reason),'origin':'rare_'+reason,'attempt':j+1}
        if node['accepted']:
            route=node['route'];trials=node['full_attempts'] if route=='full' else node['axis_attempts'][route]
            selected_trial=next(a for a in trials if a['accepted'])
            delta=candidate(delta,node_id,gradient,route,selected_trial['halvings'],stage['mean_rest'])
    terminal=next(c for c in stage['conditions'] if c['endpoint']=='sweep240')
    expected=np.zeros_like(delta);expected[terminal['node_ids']]=np.asarray(terminal['requested_delta_xy'],dtype=float)
    replay_error=float(np.max(np.abs(delta-expected)))
    if replay_error>1e-10:raise ValueError(f'Trace replay mismatch: {replay_error}')
    if len(selected_cases)!=160:raise ValueError('Incomplete realistic matrix')
    return selected_cases,rare,replay_error

def synthetic(info,checker,real,rare):
    zero=np.zeros_like(info['atoms']);fixed=int(np.flatnonzero(checker.fixed)[0]);movable=int(np.flatnonzero(~checker.fixed)[0])
    cases=[]
    def add(name,delta,previous=zero):cases.append({'previous':previous.copy(),'candidate':delta.copy(),'origin':name,'expected':None})
    x=zero.copy();x[fixed,0]=1e-5;add('fixed_node',x)
    x=zero.copy();x[movable,0]=np.nan;add('nonfinite_nan',x)
    # Collapse one model spring by moving a movable endpoint to its partner.
    edge=next((int(a),int(b)) for a,b in checker.edges.T.tolist() if not checker.fixed[int(b)] and a!=b)
    a,b=edge;x=zero.copy();old=checker.original.numpy()
    desired=old[a]-old[b]
    x[b]=desired*np.asarray(checker.q_scales[b])*float(checker.local_scales[b])**-1
    add('collapsed_model_edge',x)
    # Target a single model edge immediately below/on/above both length bounds.
    for fraction in (.25,1.75):
        for offset in (-2e-6,0,2e-6):
            x=zero.copy();direction=old[b]-old[a]
            box=checker.model_box.numpy();direction-=np.round(direction/box)*box
            target=old[a]+(fraction+offset)*direction
            x[b]=(target-old[b])*np.asarray(checker.q_scales[b])/float(checker.local_scales[b])
            add(f'model_length_{fraction}_{offset:+.0e}',x)
    for name in ('model_planarity_or_path','physical_planarity_or_path'):
        if name in rare:
            cases.append({**rare[name],'origin':'target_'+name})
        else:
            cases.append({**rare['model_planarity_or_path'],'origin':'physical_planarity_unavailable_model_planarity_repeat'})
    cases.append({**next(r for r in real if r['expected'][0]),'origin':'target_valid'})
    if len(cases)!=12:raise ValueError(len(cases))
    return cases

def profile_calls(function,cases):
    profile=cProfile.Profile();profile.enable()
    for case in cases:function(case['candidate'],case['previous'])
    profile.disable();stats=pstats.Stats(profile)
    entries=[]
    for (path,line,name),(primitive_calls,total_calls,self_seconds,cumulative,_) in stats.stats.items():
        if name in ('model_geometry','local_length_scales','blocked_nodes','_planar_blocked','violating_pairs','swept_pairs','periodic_length','_model_position','_model_lengths','_model_separation_bad','_physical_length_bad'):
            entries.append({'function':name,'file':Path(path).name,'calls':total_calls,'self_seconds':self_seconds,'cumulative_seconds':cumulative})
    return sorted(entries,key=lambda r:-r['cumulative_seconds'])

def main():
    torch.set_num_threads(4)
    protocol=json.loads((CODE/'protocol.json').read_text())
    if protocol['ids']!=list(IDS) or protocol['realistic_per_id']!=160 or protocol['repeats']!=5:raise ValueError('Protocol changed')
    for _ in range(30):
        ledger=json.loads((OUT/'job_ledger.json').read_text())
        if ledger.get('job_id'):break
        time.sleep(1)
    snapshot=OUT/'source_snapshot/hashes.json'
    if ledger['protocol_sha256']!=sha(CODE/'protocol.json') or \
       ledger['source_snapshot_sha256']!=sha(snapshot) or ledger['job_id']!=os.environ['PBS_JOBID']:
        raise ValueError('Benchmark source/job receipt mismatch')
    for relative,expected in json.loads(snapshot.read_text()).items():
        if sha(ROOT/relative)!=expected or sha(OUT/'source_snapshot'/relative)!=expected:
            raise ValueError(f'Source snapshot changed: {relative}')
    for relative,expected in protocol['source_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError(f'Pinned source changed: {relative}')
    adversarial=[]
    for orientation in ('horizontal','vertical'):
        old=np.array([[0.,0.],[1.,0.],[0.,2.],[1.,2.]])
        new=np.array([[0.,2.],[1.,2.],[0.,0.],[1.,0.]])
        if orientation=='vertical':old=old[:,::-1].copy();new=new[:,::-1].copy()
        planar=PlanarConstraints(old,np.array([[0,2],[1,3]]),np.array([10.,10.]),.1)
        endpoint=planar.violating_pairs(new);swept=planar.swept_pairs(old,new)
        old_decision=bool(planar.blocked_nodes(old,new).any());new_decision=_planar_blocked(planar,old,new)
        if len(endpoint)!=0 or len(swept)==0 or not old_decision or old_decision!=new_decision:
            raise ValueError(f'Adversarial endpoint-valid swept crossing mismatch: {orientation}')
        adversarial.append({'orientation':orientation,'endpoint_violations':len(endpoint),
            'swept_crossings':len(swept),'baseline_blocked':old_decision,'fast_blocked':new_decision})
    if sha(PARENT/'frozen_designs.json')!=protocol['parent_frozen_designs_sha256']:
        raise ValueError('Parent frozen starts changed')
    manifest=json.loads(baseline.MANIFEST.read_text());parent=json.loads((PARENT/'frozen_designs.json').read_text())
    allcases=[];per_id=[];loaded={}
    for index in IDS:
        info=(baseline.old_rank if index<90 else baseline.new_rank).read_network(index,manifest)
        if sha(info['network'])!=protocol['original_network_sha256'][str(index)]:
            raise ValueError('Original network changed')
        checker=FastGeometryChecker(info)
        loaded[index]=(info,checker)
        stage_path=LONG/'stage'/f'network_{index:05d}_node_then_K.json'
        if sha(stage_path)!=protocol['stage_sha256'][str(index)]:
            raise ValueError('Frozen proposal trace changed')
        stage=json.loads(stage_path.read_text());cases,rare,replay_error=replay(info,parent,stage)
        extras=synthetic(info,checker,cases,rare)
        parity=[]
        for case in cases+extras:
            old=baseline.feasible(info,case['candidate'],case['previous'])
            new=checker.check(case['candidate'],case['previous'])
            if old!=new:raise ValueError(f'Parity mismatch ID{index} {case["origin"]}: {old} vs {new}')
            if case['expected'] is not None and tuple(case['expected'])!=old:
                raise ValueError(f'Archived trace mismatch ID{index}: {case["expected"]} vs {old}')
            parity.append({'origin':case['origin'],'decision':old[0],'reason':old[1]})
        allcases.extend((index,c) for c in cases)
        per_id.append({'id':index,'realistic':len(cases),'edge_cases':len(extras),'replay_error':replay_error,
            'reason_counts':dict(Counter(r['reason'] for r in parity)),
            'source_network_sha256':sha(info['network']),'stage_sha256':sha(stage_path)})
        print('parity',index,len(cases)+len(extras),'passed',flush=True)
    # Construct once per ID; time only repeated decisions on identical warmed cases.
    for index,case in allcases[:12]:
        info,checker=loaded[index]
        baseline.feasible(info,case['candidate'],case['previous']);checker.check(case['candidate'],case['previous'])
    durations={'baseline':[],'fast':[]}
    by_id={str(index):{'baseline':[],'fast':[]} for index in IDS}
    for repeat in range(5):
        for label in (('baseline','fast') if repeat%2==0 else ('fast','baseline')):
            total=0.0
            for index in IDS:
                started=time.perf_counter()
                info,checker=loaded[index]
                for selected_index,case in allcases:
                    if selected_index!=index:continue
                    if label=='baseline':baseline.feasible(info,case['candidate'],case['previous'])
                    else:checker.check(case['candidate'],case['previous'])
                elapsed=time.perf_counter()-started
                by_id[str(index)][label].append(elapsed);total+=elapsed
            durations[label].append(total)
        print('warm repeat',repeat+1,'complete',flush=True)
    sample=allcases[::10]
    baseline_profile=profile_calls(lambda d,p: baseline.feasible(loaded[85][0],d,p),[c for i,c in sample if i==85])
    fast_profile=profile_calls(loaded[85][1].check,[c for i,c in sample if i==85])
    result={'study':protocol['study'],'protocol_sha256':sha(CODE/'protocol.json'),'job_id':os.getenv('PBS_JOBID'),
        'parity_total':sum(row['realistic']+row['edge_cases'] for row in per_id),'parity_mismatches':0,
        'per_id':per_id,'timing_seconds':durations,'timing_by_id_seconds':by_id,
        'median_baseline_seconds':float(np.median(durations['baseline'])),'median_fast_seconds':float(np.median(durations['fast'])),
        'median_speedup':float(np.median(durations['baseline'])/np.median(durations['fast'])),
        'baseline_gate_profile_id85':baseline_profile,'fast_gate_profile_id85':fast_profile,
        'adversarial_swept_crossings':adversarial}
    dump(OUT/'benchmark.json',result)
    print(json.dumps({k:result[k] for k in ('parity_total','parity_mismatches','median_baseline_seconds','median_fast_seconds','median_speedup')},indent=2),flush=True)

if __name__=='__main__':main()
