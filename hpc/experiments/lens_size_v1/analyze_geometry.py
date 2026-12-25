"""Read-only post-design comparison. No inputs returned to the optimization."""
import numpy as np
import json,hashlib,sys,platform,time
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from functools import lru_cache
root=Path('notebooks/results/lens_size_v1/one')
def read(p):return json.loads(p.read_text())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readnet(p):
    lines=p.read_text().splitlines()
    def table(key):
        i=next(i for i,l in enumerate(lines) if l.startswith(key+' #'))+2
        j=lines.index('',i)
        a=np.array([list(map(float,l.split())) for l in lines[i:j]])
        return a[np.argsort(a[:,0])]
    pos=table('Atoms')[:,4:6]
    box=np.array([float(l.split()[1])-float(l.split()[0]) for l in lines if 'xlo xhi' in l or 'ylo yhi' in l])
    ij=table('Bonds')[:,2:4].astype(int)-1
    coeff=table('Bond Coeffs')[:,1:][table('Bonds')[:,1].astype(int)-1]
    assert np.max(np.abs(table('Angle Coeffs')[:,1]))==0
    v=pos[ij[:,1]]-pos[ij[:,0]]
    v-=box*np.round(v/box)
    return pos,box,ij,coeff[:,0],v
def tangent(n,ij,k,v):
    # Athermal, relaxed linear elasticity of unstressed central springs.
    # Each extension = longitudinal projection of local relaxation plus homogeneous strain.
    L=np.linalg.norm(v,axis=1)
    t=v/L[:,None]
    w=np.sqrt(k[:,None])
    b=np.arange(len(v))
    G=coo_matrix((np.concatenate((-w*t,w*t),axis=1).ravel(),(np.repeat(b,4),(ij[:,:,None]*2+np.arange(2)).ravel())),shape=(len(v),2*n)).tocsc()[:,2:]
    aff=w*t*v
    d=splu((G.T@G).tocsc()).solve(G.T@aff)
    rel=aff-G@d
    C=rel.T@rel
    B=aff.T@aff
    p=C[0,1]/C[1,1]
    # For ex=-1, ey=p, displacement relaxing that strain is d[:,0]-p*d[:,1].
    u=np.vstack((np.zeros(2),(d[:,0]-p*d[:,1]).reshape(-1,2)))
    u-=u.mean(axis=0)
    return dict(affine_p=B[0,1]/B[1,1],relaxed_p=p,xy_aff=B[0,1],xy_rel=C[0,1],yy_rel=C[1,1],rms_relax=np.sqrt(np.mean(np.sum(u*u,axis=1)))/L.mean())
def describe(path):
    pos,box,ij,k,v=readnet(path/'network.lmp')
    L=np.linalg.norm(v,axis=1)
    ang=np.arctan2(v[:,1],v[:,0])
    adj=[[] for _ in pos]
    for (i,j),a in zip(ij,ang):
        adj[i].append(a);adj[j].append(a+np.pi)
    gaps=[np.diff(np.sort(np.asarray(a)%(2*np.pi)),append=np.min(np.asarray(a)%(2*np.pi))+2*np.pi) for a in adj]
    wide=np.degrees([g.max() for g in gaps])
    q=np.loadtxt(path/'compression.dat',skiprows=1)[:,2:4]
    assert q.shape==(51,2)
    x,y=(q/q[0]-1).T
    fit= -((np.arange(-20,21)@y[10:])/(np.arange(-20,21)@x[10:]))
    return (pos,box,ij,k,v,dict(n=len(pos),bonds=len(k),k_mean=k.mean(),k_std=k.std(),length_mean=L.mean(),length_std=L.std(),
       length_cv=L.std()/L.mean(),length_q10=np.quantile(L,.1),length_q90=np.quantile(L,.9),kl_std=np.std(k*L),
       kl_corr=np.corrcoef(k,L)[0,1] if np.std(k)>1e-10 else 0.,reflex=int(sum(wide>180)),wide_mean=wide.mean(),
       x50=x[-1],y50=y[-1],y10=y[10],peak=int(np.argmax(y)),p_fit=fit,p_endpoint=-y[-1]/x[-1],**tangent(len(pos),ij,k,v)))
@lru_cache(None)
def base(p):return describe(p)
def one(row,orig):
    folder=root/f"n1_s{row['seed']}"/row['case']
    assert h(folder/'freeze.json')==row['seal'] and h(orig/'network.lmp')==row['network_sha256']
    freeze=read(folder/'freeze.json')
    assert h(folder/'edited/network.lmp')==freeze['verification']['network_sha256']
    a,b,c,k,v,t=base(orig)
    a1,b1,c1,k1,v1,t1=describe(folder/'edited')
    assert np.array_equal(c,c1) and np.array_equal(k,k1) and np.array_equal(b,b1)
    assert abs(row['box_edited']-t1['p_fit'])<1e-7 and abs(row['box_original']-t['p_fit'])<1e-7
    delta=np.array(freeze['continuous_move'])
    disp=np.linalg.norm(delta,axis=1)/t['length_mean']
    A=np.degrees(np.abs(np.arctan2(v[:,0]*v1[:,1]-v[:,1]*v1[:,0],(v*v1).sum(axis=1))))
    ratio=np.linalg.norm(v1,axis=1)/np.linalg.norm(v,axis=1)
    return dict(case=row['case'],source=row['source'],seed=row['seed'],idx=row['index'],seal=row['seal'],before=t,after=t1,
        mean_move=disp.mean(),median_move=np.median(disp),max_move=disp.max(),moved=int(sum(disp>1e-6)),mean_rotation=A.mean(),
        median_rotation=np.median(A),large_rotation=int(sum(A>20)),length_change_abs=np.abs(ratio-1).mean(),longer=int(sum(ratio>1)),
        shortened_20=int(sum(ratio<.8)),elongated_20=int(sum(ratio>1.2)))
def main():
    originals={j['case']:Path(j['original']['folder']) for s in (123,456,1024) for j in read(root/f'n1_s{s}/plan.json')['jobs']}
    selected=[r for r in read(root/'results.json') if r['valid'] and r['high']]
    out=[]
    for r in sorted(selected,key=lambda r:r['case']):
        z=one(r,originals[r['case']])
        out.append(z)
        if r['index']==228 and r['seed']==123:print(json.dumps(z,indent=1),flush=True)
    for src in ('node_low','stiffness_low'):
        a=[r for r in out if r['source']==src]
        print(src,len(a))
        for k in ['p_fit','p_endpoint','relaxed_p','affine_p','xy_aff','xy_rel','rms_relax','reflex','wide_mean','length_mean','length_cv','kl_std','kl_corr']:
            x,y=np.array([[r['before'][k],r['after'][k]] for r in a]).T
            print(k,'means',round(x.mean(),5),round(y.mean(),5),'decreased',sum(y<x),'negative final',sum(y<0))
    dest=root/f'geometry_high_{len(out)}.json'
    dest.write_text(json.dumps(dict(host=platform.node(),python=sys.executable,script=h(Path(__file__)),time=time.time(),records=out),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
