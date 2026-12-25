"""Track matched complete cases and verify their physical p values independently."""
import json,hashlib,statistics as s
from pathlib import Path
P=Path(__file__).resolve().parents[3]/'notebooks/results/lens_size_v1'
d=P/'raw_pool_matched'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
key=lambda r:(r['source'],r['index'])
jobs={key(r):r for r in read(d/'plan.json')['jobs']}
assert sha(d/'plan.json')=='911b25b6f6635fad4d3914d58c9578d39ec569d1474e4ed3b59d4b26d1a81e96'
def check(a):
    for r in a:
     if not r['valid']:print('FAILED',r['case'],r.get('error'));continue
     method=r['method'];j=jobs[key(r)]
     if method=='ae1':
      parent=P/'one' if r['reused'] else d/'ae1'
      f=parent/f"n1_s{r['seed']}"/r['case']
      if not r['reused']:assert read(f/'trace.json')==read(P/'one'/f.parent.name/f.name/'trace.json')[:40]
      assert r['cycles']<=40 and r['changed_springs']==0
     else:
      parent=P/'raw_pool_low' if method=='mlp10' else d/method
      f=parent/'engineering'/r['case']
      assert r['steps']<=40 and r['max_ratio']==r['min_ratio']==1
      if method!='mlp10':
       t=read(parent/'test.json')[r['source']]
       i=t['indices'].index(r['index'])
       assert abs(s.mean(pred[i] for pred in t['values'])-r['pred_initial'])<1e-7
     assert sha(f/'freeze.json')==r['seal'] and sha(f/'edited/response.json')==r['response_sha256']
     assert read(f/'freeze.json')['verification']['source_network_sha256']==j['network_sha256']
     assert r['box_original']==j['box_original']
     mat=[[float(z) for z in line.split()[2:4]] for line in (f/'edited/compression.dat').read_text().splitlines()[1:]]
     assert len(mat)==51
     x,y=[sum((i-30)*row[col]/mat[0][col] for i,row in enumerate(mat) if i>=10) for col in (0,1)]
     assert abs(-y/x-r['box_edited'])<1e-7
import time
methods=['ae1','mlp2','mlp5','mlp10']
def report(a,final):
    check(a)
    title='Final' if final else 'In progress'
    lines=['# Low-temperature position optimization','',
           f"**{title}** · {len(a)}/60 designs recorded, {sum(r['valid'] for r in a)} valid, including 25 reused designs.",
           '', 'Values are original minus edited Poisson ratio, from the measured box strains over frames 10–50. Positive values mean a reduction. Every method starts from the same unmodified network, keeps all stiffnesses fixed and uses up to 40 position updates.',
           '', 'AE1 uses one training trajectory per family and an auxetic reference selected by its known response. Its column averages three separately optimized designs. Each pooled MLP uses the average prediction of three fits to optimize a single design. The number indicates the training networks per family. Each MLP also uses five validation labels for checkpoint selection. The training sets are nested, with a single choice of training examples per size.','']
    for src,name in [('node_low','Node-position family'),('stiffness_low','Stiffness family')]:
        lines.extend(['## '+name,'','| Network | Initial p | AE1 | MLP2 | MLP5 | MLP10 |','|---|---:|---:|---:|---:|---:|'])
        full=[]
        for k in sorted(k for k in jobs if k[0]==src):
            cells=[str(k[1]),f"{jobs[k]['box_original']:.3f}"]
            values=[jobs[k]['box_original']]
            for method in methods:
                q=[r for r in a if key(r)==k and r['method']==method]
                if any(not r['valid'] for r in q):cells.append('Failed')
                elif len(q)<(3 if method=='ae1' else 1):cells.append('…')
                else:
                    red=s.mean(r['box_reduction'] for r in q)
                    cells.append(f'{red:.3f}')
                    values.append(red)
            if len(values)==5:full.append(values)
            lines.append('| '+' | '.join(cells)+' |')
        if full:lines.append('| **Matched mean ('+str(len(full))+'/5)** | '+' | '.join(f'**{s.mean(col):.3f}**' for col in zip(*full))+' |')
        lines.extend(['','The mean includes only networks with valid results from every method.',''])
    lines+=['[Per-design records](results.json) · [Protocol](plan.json) · [Method summaries](summary.json)']
    temp=d/'comparison.md.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(d/'comparison.md')
if __name__=='__main__':
    prev=0
    while True:
        final=(d/'completed.json').exists()
        a=read(d/'results.json')
        if len(a)!=prev or final:
            report(a,final)
            prev=len(a)
            print(time.ctime(),prev,final,flush=True)
        if final:
            assert len(a)==60
            for f,h in read(d/'completed.json')['hashes'].items():assert sha(d/f)==h
            break
        if (P.parent/'remote_jobs/lens_raw_pool_matched_v1/completed.json').exists() and not (d/'completed.json').exists():
            raise RuntimeError('Experiment stopped without a completion record')
        time.sleep(5)
