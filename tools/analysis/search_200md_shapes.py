"""Explore shape identities on fit IDs, report untouched selection on eval IDs.

No AE training. Endpoint normalization removes amplitude only. Straight-line
agreement alone is not treated as identification of a transient.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'notebooks/results/mini_temperature200_frames500/joint_low/test'
OUT=ROOT/'notebooks/results/mini_temperature200_shape_search'


def normalize(x):
    valid=np.abs(x[:,-1]) > np.maximum(1e-10,.05*np.max(np.abs(x),axis=1))
    return np.divide(x,x[:,-1,None],out=np.full_like(x,np.nan),where=valid[:,None]),valid


def compare(z,p):
    zn,zvalid=normalize(z);pn,pvalid=normalize(p)
    valid=zvalid&pvalid
    if not valid.any():
        raise ValueError('No valid shape pairs.')
    delta=zn[valid]-pn[valid]
    bend=pn[valid]-np.linspace(0,1,p.shape[1])
    return dict(valid=int(valid.sum()),total=len(valid),
        shape_rmse=float(np.sqrt(np.mean(delta**2))),
        median_max_error=float(np.median(np.max(abs(delta),axis=1))),
        p90_max_error=float(np.quantile(np.max(abs(delta),axis=1),.9)),
        physical_bend_rms=float(np.sqrt(np.mean(bend**2))),
        bend_relative_error=float(np.sqrt(np.mean(delta**2)/np.mean(bend**2))),
        median_step_error=float(np.median(np.sqrt(np.mean(np.diff(delta,axis=1)**2,axis=1)))))


def main():
    lat=pd.read_csv(BASE/'low_temperature_latents.csv')
    physical=pd.read_csv(BASE/'per_network.csv',usecols=['mode','source','trajectory_id','frame','true_boundary_strain_x','true_boundary_strain_y'])
    physical=physical[physical['mode'].eq('ae_reconstruction')].drop(columns='mode')
    data=lat.merge(physical,on=['source','trajectory_id','frame'],validate='one_to_one')
    rows=[];selections=[]
    for source,g in data.groupby('source'):
        for stop in [5,20,199]:
            paths=[v.sort_values('frame') for _,v in g[g.frame.le(stop)].groupby('trajectory_id')]
            ids=np.array([int(v.trajectory_id.iloc[0]) for v in paths]);fit=ids<80;test=~fit
            z=np.stack([v[['z0','z1']].to_numpy() for v in paths]);z=z-z[:,:1]
            xy=np.stack([v[['true_boundary_strain_x','true_boundary_strain_y']].to_numpy() for v in paths]);xy=xy-xy[:,:1]
            x,y=xy[:,:,0],xy[:,:,1]
            targets={'y':y,'y-x':y-x,'y+x':y+x,
                     'aspect ratio':(1+y)/(1+x)-1,'area':(1+x)*(1+y)-1}
            for axis in [0,1]:
                for name,p in targets.items():
                    for split,mask in [('fit',fit),('evaluation',test)]:
                        rows.append(dict(source=source,stop=stop,kind='raw',axis=axis,
                            physical=name,split=split,**compare(z[mask,:,axis],p[mask])))
            # Scan physical combinations and rotated latent axes; penalize
            # mismatch relative to the physical bend, not relative to a line.
            angles=np.linspace(0,np.pi,361,endpoint=False)
            directions=np.c_[np.cos(angles),np.sin(angles)]
            zz=np.einsum('ntd,ad->ant',z[fit],directions)
            pp=np.einsum('ntd,ad->ant',xy[fit],directions)
            normz=[];normp=[];zok=[];pok=[];bend=[]
            for v in zz:
                n,ok=normalize(v);normz.append(n);zok.append(ok.all())
            for v in pp:
                n,ok=normalize(v);normp.append(n);pok.append(ok.all())
                bend.append(np.mean((n-np.linspace(0,1,stop+1))**2))
            zi=np.flatnonzero(zok);pi=np.flatnonzero(np.array(pok)&(np.array(bend)>.03**2))
            if not len(zi) or not len(pi):
                raise ValueError('No stable curved candidate across all fit networks.')
            nz=np.asarray(normz)[zi].reshape(len(zi),-1);np_=np.asarray(normp)[pi].reshape(len(pi),-1)
            error=(np.mean(nz*nz,1)[:,None]+np.mean(np_*np_,1)[None,:]-2*nz@np_.T/nz.shape[1])
            loss=error/np.array(bend)[pi][None,:]
            iz,ip=np.unravel_index(np.argmin(loss),loss.shape);dz,dp=directions[zi[iz]],directions[pi[ip]]
            selections.append(dict(source=source,stop=stop,latent_direction=dz.tolist(),physical_direction=dp.tolist(),fit_bend_relative_error=float(np.sqrt(max(0,loss[iz,ip])))))
            for split,mask in [('fit',fit),('evaluation',test)]:
                rows.append(dict(source=source,stop=stop,kind='rotated',axis='fit selected',
                    physical='fit selected',split=split,**compare(z[mask]@dz,xy[mask]@dp)))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'shape_metrics.csv',index=False)
    (OUT/'directions.json').write_text(json.dumps(selections,indent=2)+'\n')
    print(pd.DataFrame(rows).query("split=='evaluation' and (kind=='rotated' or (physical=='y-x' and axis==0) or (physical=='y+x' and axis==1))").to_string(index=False))


if __name__=='__main__':
    main()
