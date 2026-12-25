"""Prospective independent high-response cohort. No edited outcomes used in sampling."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import struct, zipfile, hashlib, os, sys, platform, time, shutil
import numpy as np
import torch
from hpc.experiments.lens_high_single_v1 import run as single
from hpc.experiments.lens_local_cv_v1 import physical

C,read,dump=single.C,single.read,single.dump
CODE=Path(__file__).resolve().parent
OUT=C.ROOT/'notebooks/results/lens_fresh_holdout_v1'
PARENT=single.OUT/'manifest.json'
SOURCES={'node_low':'node_optimized','stiffness_low':'stiff_optimized'}
SEED=20261223
RULE="""Prospective replication of Fig.6a and both controls. Exclude all 200 source
files per family by manifest. Sort unused filenames by SHA256 of
20261223:source:filename. Exclude exact graph and duplicate indexed bond
topologies against both original sets and previously admitted graphs. Before any baseline simulation: only 31 previously unseen node topologies exist.
Use 31 node and 40 stiffness originals, IDs from 200. Original p from unchanged low-T 1e-7 K physics,
seed 904298+ID, fixed q=.10 sides, boundary OLS 10..50, box sensitivity.
Report baseline failures. Highest original boundary p among valid originals (8 node, 10 stiffness),
tie by smaller new ID. No substitutions after selection. No tuned parameters.
Use parent single-model code and all four frozen seed-specific edge AEs and
calibrated 73-to-70 axes. Copy exact global/clipped/Adam path budgets by family
and rank from parent manifest. All feasible paths start from the original.
Max scaled gain with earliest path/step tie. Joint first, then positions and
springs controls for all models. Hash designs before verification. No outcome
feedback. All 216 designs reported, failure counts and fraction lower (failures
nonwins), mean original minus edited p by family and seed with equal weight per
network for complete cases, paired joint minus positions, target >=.15, p<0.
No ensemble or seed selection."""
def topology(network):
    lines=network.read_text().splitlines()
    _,bonds=C.parse_lammps_data(lines)
    return hashlib.sha256(repr(sorted(bonds)).encode()).hexdigest()

COUNTS={'node_low':31,'stiffness_low':40}
TOP={'node_low':8,'stiffness_low':10}

def raw_topology(p):
    with zipfile.ZipFile(p) as z:
        root=z.namelist()[0].split('/')[0]
        e=sorted(set(tuple(sorted(x)) for x in struct.iter_unpack('qq',z.read(root+'/data/1'))))
        return hashlib.sha256(repr(e).encode()).hexdigest()

def build():
    from .input_graph import write_original
    C.J.checked(PARENT,'80639efe9eb0ac8b0e134a03164bc3297f3438b2176cd012459cbb83784f9e29')
    spec=read(PARENT)
    for rel,h in spec['parent']['code'].items():
        C.J.checked(C.ROOT/rel,h)
    C.J.checked(Path(single.__file__),spec['code']['run.py'])
    C.J.checked(C.LMP,spec['parent']['lammps'])
    seen=set()
    pools={}
    manifests={}
    for src,kind in SOURCES.items():
        directory,=(Path.home()/'lss-data/mini_temperature_200_1500frames_max2K/mixed').glob('mini_'+kind+'_*')
        manifest=directory/'manifest.json'
        records=read(manifest)['records']
        assert len(records)==200
        manifests[str(manifest)]=C.sha(manifest)
        used={r['source_chunk'] for r in records}
        for row in records:
            seen.add(topology(directory/f"runs/network_{row['source_index']:05}/network.lmp"))
        files=(Path.home()/'GNNInverseDesign/data/data_mini'/kind).glob('chunk_*.pt')
        pools[src]=sorted([p for p in files if p.name not in used],
            key=lambda p:hashlib.sha256(f'{SEED}:{src}:{p.name}'.encode()).digest())
    OUT.mkdir(exist_ok=False)
    rows=[]; exclusions=[]
    for src,pool in pools.items():
        index=200
        for j,p in enumerate(pool):
            h=raw_topology(p)
            if h in seen:
                exclusions.append([src,p.name,h])
                continue
            folder=OUT/'originals'/f'{src}_{j:04}'
            folder.mkdir(parents=True)
            prior=OUT.parent/'lens_fresh_v1'/'originals'/folder.name
            if (prior/'template').is_file():
                shutil.copyfile(prior/'network.lmp',folder/'network.lmp')
                shutil.copyfile(prior/'template',folder/'in.compression')
            else:
                write_original(p,folder,index)
            net=folder/'network.lmp'
            assert topology(net)==h
            seen.add(h)
            text=(folder/'in.compression').read_text()
            assert text.count('run 299800')==1 and f'velocity all create 1e-07 {904298+index} ' in text
            script=folder/'template'
            script.write_text(text)
            (folder/'in.compression').write_text(text.replace('run 299800','run 10000'))
            rows.append(dict(source=src,index=index,chunk=str(p),chunk_hash=C.sha(p),folder=str(folder),
                 topology=h,network_sha256=C.sha(net),script_sha256=C.sha(folder/'in.compression'),template=C.sha(script)))
            index+=1
            if index==200+COUNTS[src]: break
        assert index==200+COUNTS[src],(src,index,len(exclusions))
    hashes={}
    for name in ('cohort.py','input_graph.py'):
        hashes[name]=C.sha(CODE/name)
        shutil.copyfile(CODE/name,OUT/name)
    dump(OUT/'protocol.json',dict(rule=RULE,rows=rows,excluded=exclusions,models=spec['parent']['models'],
        code=hashes,manifests=manifests,parent=C.sha(PARENT),lammps=C.sha(C.LMP),pid=os.getpid(),
        host=platform.node(),python=sys.executable,time=time.time()))
    dump(OUT/'lock.json',dict(protocol=C.sha(OUT/'protocol.json')))
    return rows

def original(row):
    folder=Path(row['folder'])
    if (folder/'baseline.json').exists():
        return read(folder/'baseline.json')
    lines=(folder/'network.lmp').read_text().splitlines()
    n=int(next(l.split()[0] for l in lines[:12] if l.strip().endswith('atoms')))
    atoms,_=C.original_atoms(lines,n)
    _,bonds=C.parse_lammps_data(lines)
    x,y=atoms.astype('float32').T
    sides=dict(left=np.flatnonzero(x<=np.quantile(x,.1)),right=np.flatnonzero(x>=np.quantile(x,.9)),
               bottom=np.flatnonzero(y<=np.quantile(y,.1)),top=np.flatnonzero(y>=np.quantile(y,.9)))
    info=dict(row,atoms=atoms,bonds=list(bonds),sides=sides)
    try:
        result=physical.verify(folder,info)
    except (ValueError,RuntimeError,OSError) as e:
        result=dict(valid=False,error=str(e))
    result.update(sides={k:v.tolist() for k,v in sides.items()})
    dump(folder/'baseline.json',result)
    return result

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if (OUT/'lock.json').exists():
        C.J.checked(OUT/'protocol.json',read(OUT/'lock.json')['protocol'])
        rows=read(OUT/'protocol.json')['rows']
    else:
        rows=build()
    print(time.ctime(),'baseline cohort frozen',C.sha(OUT/'protocol.json'),flush=True)
    ranked={s:[] for s in SOURCES}
    with ProcessPoolExecutor(12,mp_context=get_context('fork')) as pool:
        ordered=sorted(rows,key=lambda r:r['index'])
        for i,(r,v) in enumerate(zip(ordered,pool.map(original,ordered)),1):
            if v['valid']:
                ranked[r['source']].append((v['p_boundary_fit_10_50'],r['index']))
            else:
                print('invalid original',r['source'],r['index'],v.get('error'),flush=True)
            if i%10==0: print(time.ctime(),'baseline',i,flush=True)
    chosen={s:[i for p,i in sorted(a,key=lambda t:(-t[0],t[1]))[:TOP[s]]] for s,a in ranked.items()}
    assert all(len(l)==TOP[s] for s,l in chosen.items())
    dump(OUT/'cohort.json',dict(protocol=C.sha(OUT/'protocol.json'),chosen=chosen,
        valid={s:len(v) for s,v in ranked.items()},baseline={r['folder']:C.sha(Path(r['folder'])/'baseline.json') for r in rows}))
    print(time.ctime(),'cohort sealed',C.sha(OUT/'cohort.json'))
if __name__=='__main__':main()
