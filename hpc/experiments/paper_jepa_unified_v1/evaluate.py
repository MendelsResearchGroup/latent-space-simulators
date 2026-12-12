"""Frozen representation tests; all physical coefficients fit before held-out reads."""
from __future__ import annotations
import gc,json,time
import numpy as np
import pandas as pd
import torch
from . import core as C
from lss.dynamics.jepa_representation import fit_strain_mixtures, score_strain_mixtures, correlation_summary
from lss.dynamics.response_metrics import scalar_prediction_metrics


def main_models():
    models={};ledger={}
    for seed in C.P['main_seeds']:
        folder=C.ROOT/f'notebooks/results/paper_spatial_jepa_2d_v3/spatial_jepa_s{seed}'
        receipt=json.loads((folder/'ae_completed.json').read_text())
        if C.sha(folder/'selected_ae.pt')!=receipt['selected_ae_sha256']:
            raise ValueError('Frozen JEPA checkpoint changed')
        C.J.DEVICE=torch.device('cuda')
        ae,norm=C.J.warm_model();C.S.S.widen_node_input(ae)
        state=torch.load(folder/'selected_ae.pt',map_location='cuda',weights_only=False)
        ae.load_state_dict(state['ae_state_dict'],strict=True)
        ae.eval().requires_grad_(False)
        label=f'main_s{seed}';models[label]=(ae,norm)
        ledger[label]={'selected_epoch':receipt['selected_epoch'],'checkpoint_sha256':receipt['selected_ae_sha256'],'path':str(folder/'selected_ae.pt')}
    return models,ledger


def sparse_models():
    models={};ledger={}
    for seed in C.P['sparse_seeds']:
        folder=C.OUT/f'one_s{seed}'
        completed=json.loads((folder/'completed.json').read_text())
        for stage in ('random','warm','jepa'):
            path=folder/f'{stage}.pt'
            if C.sha(path)!=completed['checkpoints'][stage]:raise ValueError('Sparse checkpoint changed')
            bundle=torch.load(path,map_location='cuda',weights_only=False)
            norm=bundle['normalizers'];ae=C.make_ae(norm,'cuda')
            ae.load_state_dict(bundle['ae_state_dict'],strict=True);ae.eval().requires_grad_(False)
            label=f'one_{stage}_s{seed}';models[label]=(ae,norm)
            ledger[label]={'checkpoint_sha256':C.sha(path),'path':str(path),'selected_epoch':bundle['epoch']}
    return models,ledger


@torch.no_grad()
def curves_for_case(models,sim,source,ident):
    sizes=np.asarray([[g.box.x2-g.box.x1,g.box.y2-g.box.y1] for g in sim[:21]])
    strain=sizes/sizes[0]-1
    rows=[]
    for label,(ae,norm) in models.items():
        h0,edges=C.S.prepared(ae,norm,[sim])
        z=C.S.unmasked_latents_many(ae,norm,[sim],h0,[(0,t) for t in range(21)]).cpu().numpy()
        for t in range(21):
            rows.append({'label':label,'source':source,'trajectory_id':ident,'frame':t,
                'temperature_K':float(sim[0].temperature_K),'z0':float(z[t,0]),'z1':float(z[t,1]),
                'ex':strain[t,0],'ey':strain[t,1]})
    return rows


@torch.no_grad()
def reconstructed_response(ae,norm,sim):
    h0,_=C.S.prepared(ae,norm,[sim]);pieces=[]
    for start in range(0,201,32):
        rows=[(0,t) for t in range(start,min(start+32,201))]
        _,pred,b,_=C.encode_decode(ae,norm,[sim],rows,h0)
        decoded=(pred*norm['target_std']+norm['target_mean']).reshape(len(rows),len(sim[0].x),2)
        base=sim[0].x[:,:2].to(decoded);scale=(base.amax(0)-base.amin(0)).clamp_min(1e-6)
        xy=(base+decoded*scale)*sim[0].reference_box_half_extent.to(decoded)+sim[0].reference_box_center.to(decoded)
        pieces.append(xy.cpu().double())
    xy=torch.cat(pieces).numpy()
    ref=C.physical(sim[0],sim[0]);ref.x[:,:2]=sim[0].reference_context_positions[:,:2].double()
    sides=C.directional_side_indices_from_box(ref,quantile=.1)
    return float(C.frame_time_ols_p_ratio(xy,sides)['p_ratio'])


def aggregate(folder):
    initial=pd.read_csv(folder/'initial.csv');corr=correlation_summary(initial)
    corr.to_csv(folder/'correlations.csv',index=False)
    shapes=pd.read_csv(folder/'shape_per_network.csv')
    summary=shapes.groupby(['label','source','axis','method']).agg(valid=('valid','sum'),total=('valid','size'),
        median_shape_rmse=('shape_rmse','median'),median_bend_error=('bend_error','median'),bend_valid=('bend_error','count')).reset_index()
    summary.to_csv(folder/'shape_summary.csv',index=False)
    pair=shapes.pivot(index=['label','source','axis','trajectory_id'],columns='method',values='bend_error').dropna()
    pair['delta_bend']=pair.strain_mixture-pair.time_template
    pair['mixture_wins']=pair.delta_bend<0
    paired=pair.groupby(['label','source','axis']).agg(paired_valid=('delta_bend','size'),median_delta_bend=('delta_bend','median'),mixture_wins=('mixture_wins','sum')).reset_index()
    paired['planned_total']=100;paired.to_csv(folder/'shape_paired_summary.csv',index=False)
    corr['seed']=corr.label.str.extract(r'_s(\d+)$').astype(int)
    corr['arm']=corr.label.str.replace(r'_s\d+$','',regex=True)
    corr['abs_pearson']=corr.pearson.abs()
    corr.groupby(['arm','source','estimator','axis']).agg(mean_abs_r=('abs_pearson','mean'),sd_abs_r=('abs_pearson','std'),
        mean_signed_r=('pearson','mean'),sd_signed_r=('pearson','std'),seed_count=('pearson','count'),valid_min=('valid','min'),valid_max=('valid','max'),total_per_seed=('total','first')).reset_index().to_csv(folder/'correlation_seed_summary.csv',index=False)
    paired['arm']=paired.label.str.replace(r'_s\d+$','',regex=True)
    paired.groupby(['arm','source','axis']).agg(mean_median_delta=('median_delta_bend','mean'),sd_median_delta=('median_delta_bend','std'),seed_count=('median_delta_bend','count'),valid_min=('paired_valid','min'),valid_max=('paired_valid','max'),wins=('mixture_wins','sum')).reset_index().to_csv(folder/'shape_seed_summary.csv',index=False)
    print('SHAPE',summary.to_string(index=False),flush=True)


@torch.no_grad()
def evaluate(kind):
    torch.set_num_threads(6);started=time.time()
    folder=C.OUT/f'{kind}_evaluation';folder.mkdir(parents=True,exist_ok=False)
    models,ledger=main_models() if kind=='main' else sparse_models()
    C.dump(folder/'frozen_models.json',{'models':ledger,**C.provenance()})
    calibration=[];raw_hashes={}
    for source in C.SOURCES:
        for ident in range(60,80):
            sim,identity=C.load_case(source,ident);raw_hashes[f'{source}/{ident}']=identity
            calibration.extend(curves_for_case(models,sim,source,ident))
            del sim
    calibration=pd.DataFrame(calibration);calibration.to_csv(folder/'calibration_curves.csv',index=False)
    coefficients=fit_strain_mixtures(calibration)
    C.dump(folder/'coefficients_frozen.json',{'rows':coefficients,'models_sha256':C.sha(folder/'frozen_models.json'),
        'calibration_sha256':C.sha(folder/'calibration_curves.csv'),'evaluation_not_loaded':True})
    coef_sha=C.sha(folder/'coefficients_frozen.json')
    curves=[];initial=[];recon=[]
    for source in C.SOURCES:
        for ident in range(100,200):
            sim,identity=C.load_case(source,ident);raw_hashes[f'{source}/{ident}']=identity
            case=curves_for_case(models,sim,source,ident);curves.extend(case)
            response=C.response(sim,C.physical_path(sim))
            for row in case:
                if row['frame']==0:initial.append({**row,**response})
            if kind=='sparse':
                for label,(ae,norm) in models.items():
                    if label.startswith('one_jepa_'):
                        recon.append({'label':label,'source':source,'trajectory_id':ident,'true_p':response['p200_ols'],
                            'pred_p':reconstructed_response(ae,norm,sim)})
            print(kind,'EVAL',source,ident,flush=True)
            del sim;gc.collect()
    if C.sha(folder/'coefficients_frozen.json')!=coef_sha:raise ValueError('Physical coefficients changed after held-out read')
    evaluation=pd.DataFrame(curves);evaluation.to_csv(folder/'curves.csv',index=False)
    pd.DataFrame(initial).to_csv(folder/'initial.csv',index=False)
    score_strain_mixtures(evaluation,coefficients).to_csv(folder/'shape_per_network.csv',index=False)
    if recon:
        rf=pd.DataFrame(recon);rf.to_csv(folder/'ae_reconstruction_per_network.csv',index=False)
        results=[{'label':label,'source':source,**scalar_prediction_metrics(g.true_p,g.pred_p)} for (label,source),g in rf.groupby(['label','source'])]
        pd.DataFrame(results).to_csv(folder/'ae_reconstruction_summary.csv',index=False)
    else:
        # Existing physical reconstruction is an independently frozen completed evaluation.
        p=C.ROOT/'notebooks/results/paper_spatial_jepa_evidence_v2/heldout_ae_source_horizon.csv'
        C.dump(folder/'existing_reconstruction.json',{'path':str(p),'sha256':C.sha(p)})
    C.dump(folder/'raw_inputs.json',raw_hashes)
    aggregate(folder)
    C.dump(folder/'completed.json',{'status':'completed','kind':kind,'seconds':time.time()-started,
        'coefficient_sha256':coef_sha,'raw_inputs_sha256':C.sha(folder/'raw_inputs.json'),
        'results_sha256':{p.name:C.sha(p) for p in folder.glob('*.csv')},**C.provenance()})
    print('COMPLETED',kind,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=['main','sparse']);args=parser.parse_args()
    evaluate(args.kind)
