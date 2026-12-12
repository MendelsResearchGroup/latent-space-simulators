"""Shared frozen-model diagnostics for the two cadence-specific notebook 03s.

Readouts are post-fit, response-calibrated diagnostics, never position rollouts.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lss.plotting import style_axes

LABELS={'node_low':'Node optimized','stiffness_low':'Stiffness optimized'}
COLORS={'node_low':'#2166ac','stiffness_low':'#b2182b'}
KEY=['source','trajectory_id']


def r2(y,p):
    return float(1-np.square(y-p).sum()/np.square(y-y.mean()).sum())


def bend(y):
    w=np.linspace(0,1,y.shape[-1])
    return y-y[...,0,None]*(1-w)-y[...,-1,None]*w


def load_tables(root,config,end):
    tables={}
    for name,spec in config['tables'].items():
        df=pd.read_csv(root/spec['path'])
        if spec['query']: df=df.query(spec['query']).copy()
        df=df.rename(columns=spec['rename'])[spec['columns']]
        df=df.loc[df.source.isin(LABELS)].copy()
        keys=KEY+(['frame'] if 'frame' in spec['columns'] else [])
        assert not df.duplicated(keys).any(),name
        tables[name]=df
    physical=tables['physical']
    if config['physical_units']=='length_change':
        widths=pd.read_csv(root/config['initial_widths'])
        physical=physical.merge(widths,on=KEY,validate='many_to_one')
        assert physical[['initial_Lx','initial_Ly']].gt(0).all().all()
        physical['ex']/=physical.initial_Lx
        physical['ey']/=physical.initial_Ly
        tables['physical']=physical
    else:
        assert config['physical_units']=='strain'
    check=physical.loc[physical.frame.between(1,end)]
    # Saved p uses graph_utils' raw-boundary-length reciprocal convention,
    # not the ratio of normalized engineering strains. Never relabel the latter.
    assert np.isfinite(check[['ex','ey','p']]).all().all()
    assert check.p.abs().le(1+1e-8).all()
    response=physical.loc[physical.frame.eq(end),KEY+['p']]
    assert response.groupby('source').size().eq(80).all()
    for model in ['one','twenty']:
        initial=tables[model+'_initial'].merge(response,on=KEY,validate='one_to_one')
        assert initial.groupby('source').size().eq(80).all()
        tables[model+'_initial']=initial
    tables['response']=response
    frames=tables['twenty_paths'].merge(physical,on=KEY+['frame'],validate='one_to_one')
    assert frames.loc[frames.frame.between(0,end)].groupby(KEY).size().eq(end+1).all()
    tables['frames']=frames
    return tables


def initial_plot(tables,end):
    rows=[];redundancy=[]
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.8),constrained_layout=True)
    for row,(model,label) in enumerate([('one','1 per source'),('twenty','20 per source')]):
        for col,z in enumerate(['z0','z1']):
            ax=axes[row,col]
            for source,g in tables[model+'_initial'].groupby('source'):
                assert np.isfinite(g[[z,'p']]).all().all()
                r=abs(g[z].corr(g.p))
                ax.scatter(g[z],g.p,s=19,alpha=.65,color=COLORS[source],
                           marker='o' if source=='node_low' else '^',label=f'{LABELS[source]} |r|={r:.2f}')
                rows.append(dict(model=model,source=source,coordinate=z,abs_r=r,valid=len(g),total=len(g)))
            ax.set_title(f'{label}: initial {z}')
            style_axes(ax,xlabel=f'{z}(0)',ylabel='final p-ratio',legend=True)
        paths=tables[model+'_paths']
        for source,g in paths.loc[paths.frame.between(0,end)&paths.trajectory_id.between(40,59)].groupby('source'):
            correlations=[abs(v.z0.corr(v.z1)) for _,v in g.groupby('trajectory_id')]
            assert len(correlations)==20 and np.isfinite(correlations).all()
            redundancy.append(dict(model=model,source=source,median_abs_r=float(np.median(correlations)),valid=20,total=20))
    plt.show()
    return pd.DataFrame(rows),pd.DataFrame(redundancy)


def slope_transfer(tables,end,fit_ids,test_ids):
    scores=[];predictions=[];slopes=[]
    for model in ['one','twenty']:
        rows=[]
        for (source,network),g in tables[model+'_paths'].loc[lambda x:x.frame.between(0,end)].groupby(KEY):
            assert len(g)==end+1
            slope=np.polyfit(g.frame,g[['z0','z1']],1)[0]
            rows.append(dict(source=source,trajectory_id=network,s0=slope[0],s1=slope[1]))
        d=pd.DataFrame(rows).merge(tables['response'],on=KEY,validate='one_to_one')
        slopes.append(d.assign(model=model))
        for src,dst in [('node_low','stiffness_low'),('stiffness_low','node_low')]:
            fit=d.loc[d.source.eq(src)&d.trajectory_id.isin(fit_ids)]
            test=d.loc[d.source.eq(dst)&d.trajectory_id.isin(test_ids)].copy()
            assert len(fit)==len(fit_ids) and len(test)==len(test_ids)
            x=fit[['s0','s1']].to_numpy();mu=x.mean(0);sd=x.std(0)
            assert (sd>0).all()
            a=np.c_[np.ones(len(x)),(x-mu)/sd]
            coef=np.linalg.lstsq(a,fit.p,rcond=None)[0]
            pred=np.c_[np.ones(len(test)),(test[['s0','s1']]-mu)/sd]@coef
            scores.append(dict(model=model,fit_source=src,test_source=dst,r2=r2(test.p.to_numpy(),pred),
                               condition=np.linalg.cond(a),fit_valid=len(fit),valid=len(test),total=len(test_ids)))
            predictions.append(test.assign(model=model,fit_source=src,readout=pred))
    scores=pd.DataFrame(scores);predictions=pd.concat(predictions)
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.8),constrained_layout=True)
    for row,(model,label) in enumerate([('one','1/source'),('twenty','20/source')]):
        for ax,(src,dst) in zip(axes[row],[('node_low','stiffness_low'),('stiffness_low','node_low')]):
            v=predictions.loc[predictions.model.eq(model)&predictions.fit_source.eq(src)]
            ax.scatter(v.p,v.readout,color=COLORS[dst],s=28)
            lo=min(v.p.min(),v.readout.min());hi=max(v.p.max(),v.readout.max())
            ax.plot([lo,hi],[lo,hi],color='#444444',ls='--',lw=1)
            score=scores.loc[scores.model.eq(model)&scores.fit_source.eq(src)].iloc[0]
            ax.set_title(f'{label}: {src.split("_")[0]} → {dst.split("_")[0]} · R²={score.r2:.2f}')
            style_axes(ax,xlabel='true final p-ratio',ylabel='calibrated slope readout',legend=False)
    plt.show()
    return scores,predictions,pd.concat(slopes)


def auxetic_selection(frames,end,fit_ids,eval_ids,count):
    selected={};rows=[]
    for source,g in frames.loc[frames.frame.eq(end)].groupby('source'):
        threshold=float(g.loc[g.trajectory_id.isin(fit_ids),'p'].quantile(.25))
        assert threshold<0
        eligible=g.loc[g.trajectory_id.isin(eval_ids)&g.p.le(threshold)].sort_values('trajectory_id')
        assert len(eligible)>=count,f'{source}: only {len(eligible)} auxetic evaluation networks'
        chosen=eligible.iloc[np.linspace(0,len(eligible)-1,count,dtype=int)]
        selected[source]=chosen.trajectory_id.astype(int).tolist()
        for v in chosen.itertuples():
            rows.append(dict(source=source,trajectory_id=v.trajectory_id,final_p=v.p,threshold=threshold))
    return selected,pd.DataFrame(rows)


def deformation_plot(frames,source,ids,stop,physical_labels):
    assert len(physical_labels)==2
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.5),constrained_layout=True)
    for rank,network in enumerate(ids):
        g=frames.loc[frames.source.eq(source)&frames.trajectory_id.eq(network)&frames.frame.between(0,stop)].sort_values('frame')
        assert len(g)==stop+1
        dz=g[['z0','z1']].to_numpy();dz=dz-dz[0]
        xy=g[['ex','ey']].to_numpy();xy=xy-xy[0]
        for col,(v,p) in enumerate([(dz[:,0],xy[:,1]-xy[:,0]),(dz[:,1],xy[:,1]+xy[:,0])]):
            stable=abs(v[-1])>max(1e-10,.05*abs(v).max()) and abs(p[-1])>max(1e-10,.05*abs(p).max())
            if not stable: raise ValueError(f'Unstable shape endpoint: {source} {network} coordinate{col}')
            v=v/v[-1];p=p/p[-1];color=plt.get_cmap('tab10')(rank)
            rows.append(dict(source=source,trajectory_id=network,coordinate=f'z{col}',
                             shape_rmse=float(np.sqrt(np.mean((v-p)**2))),
                             bend_error=float(np.linalg.norm(v-p)/np.linalg.norm(bend(p[None,:])))))
            for row,remove in enumerate([False,True]):
                line=np.linspace(0,1,len(v)) if remove else 0
                axes[row,col].plot(g.frame,v-line,color=color,label=f'ID {network}',lw=1.6)
                axes[row,col].plot(g.frame,p-line,color=color,ls='--',lw=1.6)
    for row in range(2):
        for col,title in enumerate([f'Δz0 compared with {physical_labels[0]}',
                                    f'Δz1 compared with {physical_labels[1]}']):
            ax=axes[row,col];ax.set_title(title if not row else f'Δz{col}: the bend after removing the straight trend')
            ax.plot([],[],color='#333333',label=f'latent change Δz{col}')
            ax.plot([],[],color='#333333',ls='--',label='ground-truth '+physical_labels[col])
            style_axes(ax,xlabel='frame',ylabel='departure from straight trend' if row else 'change scaled to 1 at frame 20',legend=True)
    plt.show()
    return pd.DataFrame(rows)


def transient_readouts(frames,stop,fit_ids,eval_ids,end):
    rows=[];curves=[];models=[]
    for source,g in frames.groupby('source'):
        ids=np.array(sorted(set(fit_ids)|set(eval_ids)));z=[];y=[];final=[]
        for network in ids:
            v=g.loc[g.trajectory_id.eq(network)].sort_values('frame').set_index('frame')
            z.append(v.loc[1:stop,['z0','z1']].to_numpy(float)-v.loc[0,['z0','z1']].to_numpy(float))
            y.append(v.loc[1:stop,'p'].to_numpy());final.append(v.loc[end,'p'])
        z=np.asarray(z);y=np.asarray(y);fit=np.isin(ids,fit_ids);test=~fit
        assert np.isfinite(y).all()
        auxetic=np.asarray(final)<=np.quantile(np.asarray(final)[fit],.25)
        den=z[:,:,0]
        safe=(abs(den)>np.maximum(1e-10,.01*abs(den).max(axis=1))[:,None]).all(axis=1)
        safe&=(den>0).all(axis=1)|(den<0).all(axis=1)
        ratio=np.divide(z[:,:,1],den,out=np.full_like(den,np.nan),where=abs(den)>1e-10)
        candidates={'dz0':z[:,:,[0]],'dz1':z[:,:,[1]],
                    'ratio':ratio[:,:,None],'rate_pair':z/np.arange(1,stop+1)[None,:,None]}
        template=y[fit].mean(axis=0)
        for name in [*candidates,'time_template']:
            valid=safe.copy() if name=='ratio' else np.ones(len(ids),dtype=bool)
            if name=='time_template':pred=np.broadcast_to(template,y.shape)
            else:
                x=candidates[name];a=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=2)
                coef=np.linalg.lstsq(a[fit&valid].reshape(-1,a.shape[-1]),y[fit&valid].ravel(),rcond=None)[0]
                pred=a@coef
                models.append(dict(source=source,candidate=name,coefficients=coef.tolist(),fit_valid=int((fit&valid).sum()),fit_total=int(fit.sum())))
            for i in np.flatnonzero(test):
                row=dict(source=source,trajectory_id=int(ids[i]),candidate=name,auxetic=bool(auxetic[i]),valid=bool(valid[i]))
                if valid[i]:
                    error=pred[i]-y[i];center=y[i]-y[i].mean();b=bend(y[i:i+1])[0]
                    row.update(rmse=float(np.sqrt(np.mean(error**2))),
                        temporal_error=float(np.linalg.norm(error-error.mean())/np.linalg.norm(center)),
                        bend_error=float(np.linalg.norm(bend(pred[i:i+1])[0]-b)/np.linalg.norm(b)))
                    for frame,truth,value in zip(range(1,stop+1),y[i],pred[i]):
                        curves.append(dict(source=source,trajectory_id=int(ids[i]),candidate=name,frame=frame,p=truth,readout=value))
                rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(curves),models


def transient_plot(curves,source,candidate,ids):
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.7),constrained_layout=True)
    missing=[]
    for rank,network in enumerate(ids):
        g=curves.loc[curves.source.eq(source)&curves.candidate.eq(candidate)&curves.trajectory_id.eq(network)].sort_values('frame')
        if g.empty:
            missing.append(network);continue
        for ax,remove in zip(axes,[False,True]):
            for col,ls in [('p','-'),('readout','--')]:
                v=g[col].to_numpy();v=bend(v[None,:])[0] if remove else v
                ax.plot(g.frame,v,color=plt.get_cmap('tab10')(rank),ls=ls,lw=1.6,label=f'ID {network}' if col=='p' else None)
    if missing: print(f'Excluded unstable denominator, no replacement IDs: {missing}')
    for ax,title in zip(axes,[LABELS[source]+' · p-ratio','Small bend · no rescaling']):
        ax.plot([],[],color='#333333',label='ground truth');ax.plot([],[],color='#333333',ls='--',label='latent readout')
        ax.set_title(title);style_axes(ax,xlabel='frame',ylabel='p-ratio' if ax is axes[0] else 'nonlinear part',legend=True)
    plt.show()


def summary_metrics(metrics,selection):
    rows=[]
    for (source,candidate),g in metrics.groupby(['source','candidate']):
        for cohort,v in [('all',g),('auxetic',g.loc[g.auxetic]),('shown five',g.loc[g.trajectory_id.isin(selection[source])])]:
            valid=v.loc[v.valid]
            rows.append(dict(source=source,candidate=candidate,cohort=cohort,valid=len(valid),total=len(v),
                temporal_error=float(valid.temporal_error.median()),bend_error=float(valid.bend_error.median())))
    return pd.DataFrame(rows)


def evidence_text(initial,redundancy,transfer,summary):
    lines=[]
    for source in LABELS:
        pieces=[]
        for model in ['one','twenty']:
            g=initial.loc[initial.source.eq(source)&initial.model.eq(model)].set_index('coordinate')
            r=redundancy.loc[redundancy.source.eq(source)&redundancy.model.eq(model)].iloc[0]
            pieces.append(f"{model}: initial |r| z0={g.loc['z0','abs_r']:.2f}, z1={g.loc['z1','abs_r']:.2f}; motion redundancy={r.median_abs_r:.3f}")
        lines.append(LABELS[source]+': '+'; '.join(pieces)+'.')
    for src in LABELS:
        v=transfer.loc[transfer.fit_source.eq(src)].set_index('model')
        lines.append(f"Transfer from {LABELS[src]}: R² {v.loc['one','r2']:.3f} → {v.loc['twenty','r2']:.3f} (one → twenty).")
    for source,candidate in [('node_low','rate_pair'),('stiffness_low','ratio')]:
        g=summary.loc[summary.source.eq(source)&summary.cohort.eq('all')].set_index('candidate')
        v=g.loc[candidate];base=g.loc['time_template']
        lines.append(f"{LABELS[source]} transient: bend error {100*v.bend_error:.0f}% versus time-only {100*base.bend_error:.0f}%, {int(v.valid)}/{int(v.total)} valid. "+
                     ('Improves the median bend match; not exact.' if v.bend_error<base.bend_error else 'Does not beat the time-only bend baseline.'))
    return '\n\n'.join(lines)


def guarded_ratio(numerator,denominator):
    """Break near-zero denominators and sign-crossing segments; never clip."""
    denominator=np.asarray(denominator)
    valid=np.isfinite(denominator)&(abs(denominator)>max(1e-10,.01*np.max(abs(denominator))))
    crossing=np.flatnonzero(denominator[1:]*denominator[:-1]<0)
    valid[crossing]=False;valid[crossing+1]=False
    return np.divide(numerator,denominator,out=np.full_like(denominator,np.nan,dtype=float),where=valid)


def compression_residual(values,dx):
    """Subtract the endpoint-defined response proportional to imposed compression."""
    values=np.asarray(values,dtype=float);dx=np.asarray(dx,dtype=float)
    assert values.shape==dx.shape and abs(dx[-1]-dx[0])>1e-12
    return values-values[0]-(values[-1]-values[0])*(dx-dx[0])/(dx[-1]-dx[0])


def fit_latent_residualizers(tables,stop,fit_ids):
    """Fit cross-coordinate motion regressions without any physical target."""
    rows=[]
    for model,key in [('one','one_paths'),('twenty','twenty_paths')]:
        paths=tables[key]
        for source in LABELS:
            values=[]
            for network in fit_ids:
                g=paths.loc[paths.source.eq(source)&paths.trajectory_id.eq(network)&paths.frame.between(0,stop)].sort_values('frame')
                assert g.frame.tolist()==list(range(stop+1)),f'Missing residual fit path: {model} {source} {network}'
                z=g[['z0','z1']].to_numpy();values.append((z-z[0])[1:])
            values=np.concatenate(values)
            for target,predictor in [(0,1),(1,0)]:
                x=values[:,predictor];y=values[:,target]
                design=np.c_[np.ones(len(x)),x]
                coefficient=np.linalg.lstsq(design,y,rcond=None)[0]
                prediction=design@coefficient
                sst=np.square(y-y.mean()).sum()
                rows.append(dict(model=model,source=source,target=f'dz{target}',predictor=f'dz{predictor}',
                                 intercept=float(coefficient[0]),slope=float(coefficient[1]),
                                 fit_r2=float(1-np.square(y-prediction).sum()/sst),
                                 fit_networks=len(fit_ids),fit_frames_per_network=stop))
    result=pd.DataFrame(rows)
    assert len(result)==8 and np.isfinite(result.select_dtypes('number')).all().all()
    return result


def raw_comparison(tables,source,ids,stop,*,box_lengths=None,residualizers=None):
    """Five matched systems: raw encoders beside their shared physical history."""
    from matplotlib.lines import Line2D
    nrows=6 if residualizers is not None else (5 if box_lengths is not None else 4)
    fig,axes=plt.subplots(nrows,3,figsize=(13,2.7*nrows),constrained_layout=True)
    titles=[['Raw z0','Raw z1','Y length / initial Y length'],
            ['Δz0 = z0(t) − z0(0)','Δz1 = z1(t) − z1(0)','X length / initial X length'],
            ['Raw ratio z1 / z0','Change ratio Δz1 / Δz0','Measured boundary p-ratio'],
            ['Single-step change in z0','Single-step change in z1','Y-strain − X-strain']]
    # The active 1000-MD notebook retains relative boundary lengths; the
    # 200-MD notebook explicitly supplies actual box lengths for cumulative changes.
    if box_lengths is not None:
        titles[0][2]='Cumulative ΔLy = Ly(t) − Ly(0)'
        titles[1][2]='Cumulative ΔLx = Lx(t) − Lx(0)'
        titles[3][2]='Aspect-ratio change'
        titles.append(['z0: after removing linear compression response',
                       'z1: after removing linear compression response',
                       'ΔLy: after removing linear compression response'])
    if residualizers is not None:
        assert box_lengths is not None
        titles.append(['Δz0 not linearly predicted by Δz1',
                       'Δz1 not linearly predicted by Δz0','Area change'])
    omitted=[]
    for rank,network in enumerate(ids):
        color=plt.get_cmap('tab10')(rank)
        if box_lengths is not None:
            box=box_lengths.loc[lambda x:x.source.eq(source)&x.trajectory_id.eq(network)&x.frame.between(0,stop)].sort_values('frame')
            assert box.frame.tolist()==list(range(stop+1))
            assert np.isfinite(box[['Lx','Ly']]).all().all()
            y_length=box.Ly.to_numpy()-box.Ly.iloc[0]
            x_length=box.Lx.to_numpy()-box.Lx.iloc[0]
        for model,key,ls in [('one','one_auxetic',':'),('twenty','twenty_paths','-')]:
            g=tables[key].loc[lambda x:x.source.eq(source)&x.trajectory_id.eq(network)&x.frame.between(0,stop)].sort_values('frame')
            assert g.frame.tolist()==list(range(stop+1)),f'Missing matched path: {model} {source} {network}'
            z=g[['z0','z1']].to_numpy();dz=z-z[0]
            ratios=[guarded_ratio(z[:,1],z[:,0]),guarded_ratio(dz[:,1],dz[:,0])]
            rows=[[z[:,0],z[:,1]],[dz[:,0],dz[:,1]],ratios,
                  [np.r_[np.nan,np.diff(z[:,0])],np.r_[np.nan,np.diff(z[:,1])]]]
            if box_lengths is not None:
                rows.append([compression_residual(dz[:,0],x_length),compression_residual(dz[:,1],x_length)])
            if residualizers is not None:
                coefficients=residualizers.loc[residualizers.model.eq(model)&residualizers.source.eq(source)].set_index('target')
                assert set(coefficients.index)=={'dz0','dz1'}
                unique=[]
                for target,predictor in [(0,1),(1,0)]:
                    fit=coefficients.loc[f'dz{target}']
                    residual=dz[:,target]-(fit.intercept+fit.slope*dz[:,predictor])
                    unique.append(residual-residual[0])
                rows.append(unique)
            for row,values in enumerate(rows):
                for col,values_ in enumerate(values):
                    axes[row,col].plot(g.frame,values_,color=color,ls=ls,lw=1.65 if model=='twenty' else 1.25,alpha=.85)
            for name,values in zip(['z1/z0','Δz1/Δz0'],ratios):
                # Frame0 change-ratio is expected to be undefined; count separately.
                omitted.append(dict(source=source,trajectory_id=network,model=model,quantity=name,
                                    omitted_frames=int(np.isnan(values).sum()),total_frames=len(values)))
        physical=tables['physical'].loc[lambda x:x.source.eq(source)&x.trajectory_id.eq(network)&x.frame.between(0,stop)].sort_values('frame')
        assert physical.frame.tolist()==list(range(stop+1))
        if box_lengths is None:
            y_length,x_length=1+physical.ey,1+physical.ex
        physical_rows=[y_length,x_length,physical.p,physical.ey-physical.ex]
        if box_lengths is not None:
            physical_rows.append(compression_residual(y_length,x_length))
        for row,values in enumerate(physical_rows):
            axes[row,2].plot(physical.frame,values,color=color,lw=1.6)
        if box_lengths is not None:
            log_aspect=np.log(box.Ly.to_numpy()/box.Ly.iloc[0])-np.log(box.Lx.to_numpy()/box.Lx.iloc[0])
            axes[3,2].plot(physical.frame,log_aspect,color=color,lw=1.35,ls='--',alpha=.9)
        if residualizers is not None:
            log_area=np.log(box.Ly.to_numpy()/box.Ly.iloc[0])+np.log(box.Lx.to_numpy()/box.Lx.iloc[0])
            axes[5,2].plot(physical.frame,physical.ey+physical.ex,color=color,lw=1.6)
            axes[5,2].plot(physical.frame,log_area,color=color,lw=1.35,ls='--',alpha=.9)
    for row in range(nrows):
        for col in range(3):
            ax=axes[row,col];ax.set_title(titles[row][col],fontsize=10)
            style_axes(ax,xlabel='frame',ylabel='',legend=False)
            if box_lengths is not None and col==2 and row<2:
                ax.set_ylabel('length change · simulation units')
            if box_lengths is not None and row==3 and col==2:
                ax.legend(handles=[Line2D([0],[0],color='#333333',lw=1.6,label='εy − εx'),
                                   Line2D([0],[0],color='#333333',lw=1.35,ls='--',label='Δ log(Ly/Lx)')],
                          fontsize=8,frameon=False,loc='upper left')
            if residualizers is not None and row==5 and col==2:
                ax.legend(handles=[Line2D([0],[0],color='#333333',lw=1.6,label='εy + εx'),
                                   Line2D([0],[0],color='#333333',lw=1.35,ls='--',label='Δ log(LxLy)')],
                          fontsize=8,frameon=False,loc='upper left')
            if row>=4:
                ax.axhline(0,color='#999999',lw=.6)
    handles=[Line2D([0],[0],color=plt.get_cmap('tab10')(i),label=f'ID {network}') for i,network in enumerate(ids)]
    handles.extend([Line2D([0],[0],color='#333333',ls=':',label='trained on 1'),
                    Line2D([0],[0],color='#333333',ls='-',label='trained on 20')])
    fig.legend(handles=handles,loc='outside upper center',ncol=7,frameon=False)
    plt.show()
    return pd.DataFrame(omitted)
