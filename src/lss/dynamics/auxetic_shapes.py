"""Exploratory reference-AE shape comparisons; never trains/selects an AE."""
import numpy as np
import pandas as pd


def normalized(values):
    valid=abs(values[:,-1])>np.maximum(1e-10,.05*np.max(abs(values),axis=1))
    out=np.full_like(values,np.nan)
    np.divide(values,values[:,-1,None],out=out,where=valid[:,None])
    return out,valid


def score(z,p):
    a,va=normalized(z);b,vb=normalized(p);valid=va&vb
    if not valid.any():
        raise ValueError('No stable endpoint-normalized curves.')
    error=a[valid]-b[valid]
    bend=b[valid]-np.linspace(0,1,p.shape[1])
    return dict(shape_rmse=float(np.sqrt(np.mean(error**2))),
                bend_error=float(np.linalg.norm(error)/np.linalg.norm(bend)),
                max_error_p90=float(np.quantile(np.max(abs(error),axis=1),.9)),
                valid=int(valid.sum()),total=len(valid))


def search(z,xy,fit,objective):
    angles=np.linspace(0,np.pi,721,endpoint=False)
    directions=np.c_[np.cos(angles),np.sin(angles)]
    z_norm=[];p_norm=[];z_ids=[];p_ids=[]
    for i,d in enumerate(directions):
        a,ok=normalized(z[fit]@d)
        if ok.all():z_norm.append(a);z_ids.append(i)
        b,ok=normalized(xy[fit]@d)
        if ok.all() and np.sqrt(np.mean((b-np.linspace(0,1,b.shape[1]))**2))>.02:
            p_norm.append(b);p_ids.append(i)
    a=np.asarray(z_norm).reshape(len(z_norm),-1)
    b=np.asarray(p_norm).reshape(len(p_norm),-1)
    if not len(a) or not len(b):raise ValueError('No stable nonlinear direction.')
    error=np.mean(a*a,axis=1)[:,None]+np.mean(b*b,axis=1)[None,:]-2*a@b.T/a.shape[1]
    bend=np.asarray(p_norm)-np.linspace(0,1,z.shape[1])
    if objective=='bend':
        denominator=np.mean(bend*bend,axis=(1,2))
    elif objective=='network_variation':
        denominator=np.mean(np.var(np.asarray(p_norm),axis=1),axis=1)
    else:
        raise ValueError(objective)
    loss=error/np.maximum(denominator,1e-20)[None,:]
    i,j=np.unravel_index(np.argmin(loss),loss.shape)
    return directions[z_ids[i]],directions[p_ids[j]]


def analyze(frames,stop=20):
    """Upper horizons remain available; auxetic threshold fitted from IDs40–79."""
    results=[];cohorts={};chosen={}
    for source in ['node_low','stiffness_low']:
        g=frames.loc[frames.source.eq(source)]
        end=g.loc[g.frame.eq(199)].set_index('trajectory_id').true_p_ratio
        threshold=float(end.loc[end.index<80].quantile(.25))
        assert threshold<0
        ids=np.array(sorted(end.index[end.le(threshold)]))
        paths=[g.loc[g.trajectory_id.eq(i)&g.frame.le(stop)].sort_values('frame') for i in ids]
        assert all(len(v)==stop+1 for v in paths)
        z=np.stack([v[['z0','z1']].to_numpy() for v in paths]);z-=z[:,:1]
        xy=np.stack([v[['ex','ey']].to_numpy() for v in paths]);xy-=xy[:,:1]
        fit=ids<80;test=~fit
        assert fit.sum()>=3 and test.sum()>=3
        dz,dp=search(z,xy,fit,'bend')
        nz,np_=search(z,xy,fit,'network_variation')
        candidates={'raw z0 / y−x':(np.array([1.,0.]),np.array([-1.,1.])),
                    'raw z1 / y+x':(np.array([0.,1.]),np.array([1.,1.])),
                    'rotated mixture':(dz,dp),
                    'network-specific mixture':(nz,np_)}
        # Candidate directions fixed using calibration only; all evaluated.
        for name,(a,b) in candidates.items():
            train_physical,train_valid=normalized(xy[fit]@b)
            template=np.mean(train_physical[train_valid],axis=0)
            for split,mask in [('fit',fit),('evaluation',test)]:
                values=score(z[mask]@a,xy[mask]@b)
                physical,valid=normalized(xy[mask]@b)
                values['time_template_rmse']=float(np.sqrt(np.mean((physical[valid]-template)**2)))
                results.append(dict(source=source,candidate=name,split=split,**values))
        cohorts[source]=dict(ids=ids,z=z,xy=xy,fit=fit,test=test,threshold=threshold)
        chosen[source]=dict(latent=dz,physical=dp,network_latent=nz,network_physical=np_)
    return pd.DataFrame(results),cohorts,chosen
