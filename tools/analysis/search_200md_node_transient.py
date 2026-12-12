"""Small, post-fit node p-transient search; no AE training or per-network fits."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'notebooks/results/mini_temperature200_frames500/joint_low'
OUT=ROOT/'notebooks/results/mini_temperature200_shape_search/node_pratio_search'


def bend(values):
    w=np.linspace(0,1,values.shape[1])
    return values-values[:,0,None]*(1-w)-values[:,-1,None]*w


def design(values):
    return np.concatenate([np.ones((*values.shape[:2],1)),values],axis=2)


def metrics(truth,pred):
    error=pred-truth
    temporal=truth-truth.mean(axis=1,keepdims=True)
    b=bend(truth)
    return {
        'rmse':np.sqrt(np.mean(error**2,axis=1)),
        'temporal_error':np.linalg.norm(error-error.mean(axis=1,keepdims=True),axis=1)/np.linalg.norm(temporal,axis=1),
        'bend_error':np.linalg.norm(bend(pred)-b,axis=1)/np.linalg.norm(b,axis=1),
    }


def main():
    lp=BASE/'test/low_temperature_latents.csv';pp=BASE/'test/per_network.csv'
    latent=pd.read_csv(lp);p=pd.read_csv(pp)
    p=p.loc[p['mode'].eq('ae_reconstruction'),['source','trajectory_id','frame','true_p_ratio','true_boundary_strain_x']]
    df=latent.merge(p,on=['source','trajectory_id','frame'],validate='one_to_one')
    g=df.loc[df.source.eq('node_low')]
    ids=np.arange(40,120);Z=[];Y=[];EX=[];final=[]
    for network in ids:
        v=g.loc[g.trajectory_id.eq(network)].sort_values('frame').set_index('frame')
        Z.append(v.loc[1:20,['z0','z1']].to_numpy(float)-v.loc[0,['z0','z1']].to_numpy(float))
        Y.append(v.loc[1:20,'true_p_ratio'].to_numpy())
        EX.append(v.loc[1:20,'true_boundary_strain_x'].to_numpy())
        final.append(v.loc[199,'true_p_ratio'])
    Z=np.array(Z);Y=np.array(Y);EX=np.array(EX);final=np.array(final)
    assert Z.shape==(80,20,2) and np.isfinite(Z).all() and np.isfinite(Y).all()
    fit=ids<80;test=~fit;t=np.arange(1,21)
    threshold=np.quantile(final[fit],.25)
    candidates={'dz0':Z[:,:,[0]],'dz1':Z[:,:,[1]],'both_dz':Z,
                'dz0_per_frame':Z[:,:,[0]]/t[None,:,None],
                'dz1_per_frame':Z[:,:,[1]]/t[None,:,None],
                'both_per_frame':Z/t[None,:,None]}
    models={};predictions={};search=[]
    for name,values in candidates.items():
        X=design(values)
        coef=np.linalg.lstsq(X[fit].reshape(-1,X.shape[-1]),Y[fit].ravel(),rcond=None)[0]
        models[name]={'coefficients':coef.tolist()}
        predictions[name]=X@coef
    # A ratio in rotated latent axes, with a stable denominator on every fit network.
    # Angle chosen using fit-only full-curve MSE + 10*bend MSE; report the whole scan.
    best=None
    for angle in np.linspace(0,np.pi,721,endpoint=False):
        den=Z@np.array([np.cos(angle),np.sin(angle)])
        safe=(abs(den)>np.maximum(1e-10,.01*np.max(abs(den),axis=1))[:,None]).all(axis=1)
        safe &= (den>0).all(axis=1)|(den<0).all(axis=1)
        if not safe[fit].all():continue
        ratio=(Z@np.array([-np.sin(angle),np.cos(angle)]))/den
        X=design(ratio[:,:,None])
        coef=np.linalg.lstsq(X[fit].reshape(-1,2),Y[fit].ravel(),rcond=None)[0]
        pred=X@coef
        loss=float(np.mean((pred[fit]-Y[fit])**2)+10*np.mean((bend(pred[fit])-bend(Y[fit]))**2))
        search.append({'angle':angle,'fit_loss':loss})
        if best is None or loss<best[0]: best=(loss,angle,coef,pred,safe)
    loss,angle,coef,pred,safe=best
    pred[~safe]=np.nan
    models['rotated_ratio']={'angle':angle,'coefficients':coef.tolist(),'fit_loss':loss}
    predictions['rotated_ratio']=pred
    predictions['time_template']=np.broadcast_to(Y[fit].mean(axis=0),Y.shape)
    rows=[];curves=[]
    for name,pred in predictions.items():
        valid=np.isfinite(pred).all(axis=1)
        values=metrics(Y[valid],pred[valid]);lookup={i:j for j,i in enumerate(np.flatnonzero(valid))}
        for i,network in enumerate(ids):
            row=dict(candidate=name,trajectory_id=int(network),split='fit' if fit[i] else 'evaluation',
                     auxetic=bool(final[i]<=threshold),valid=bool(valid[i]))
            if valid[i]: row.update({k:float(v[lookup[i]]) for k,v in values.items()})
            rows.append(row)
            if test[i] and valid[i]:
                for j,frame in enumerate(t):
                    curves.append(dict(candidate=name,trajectory_id=int(network),frame=int(frame),
                                       true_p_ratio=Y[i,j],readout_p_ratio=pred[i,j],
                                       true_bend=bend(Y[i:i+1])[0,j],readout_bend=bend(pred[i:i+1])[0,j]))
    result=pd.DataFrame(rows);summary=[]
    for (name,split),v in result.groupby(['candidate','split']):
        for cohort,subset in [('all',v),('auxetic',v.loc[v.auxetic])]:
            good=subset.loc[subset.valid]
            summary.append(dict(candidate=name,split=split,cohort=cohort,valid=len(good),total=len(subset),
                                **{k:float(good[k].median()) for k in ['rmse','temporal_error','bend_error']}))
    OUT.mkdir(parents=True,exist_ok=True)
    result.to_csv(OUT/'per_network.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'curves.csv',index=False)
    pd.DataFrame(search).to_csv(OUT/'ratio_search.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    (OUT/'models.json').write_text(json.dumps(models,indent=2)+'\n')
    provenance={'model':str(BASE),'seed':123,'source':'node_low','frames':[1,20],
        'fit_ids':[40,79],'evaluation_ids':[80,119],'final_test':False,
        'estimator':'GT boundary endpoint p=-epsilon_y/epsilon_x',
        'selection':'all candidates reported; rational angle fit-only; no model/checkpoint selection',
        'auxetic_threshold':float(threshold),'no_per_network_scaling':True,
        'extra_input':'per_frame candidates divide cumulative delta-z by frame index, not a latent-only observable',
        'hashes':{str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [lp,pp,Path(__file__)]},
        'median_relative_x_rate_variation':float(np.median(np.std(EX/t,axis=1)/abs(np.mean(EX/t,axis=1))))}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(pd.DataFrame(summary).query("split=='evaluation'").round(4).to_string(index=False))
    print('both_per_frame',models['both_per_frame'])
    print('x rate relative variation',provenance['median_relative_x_rate_variation'])


if __name__=='__main__':main()
