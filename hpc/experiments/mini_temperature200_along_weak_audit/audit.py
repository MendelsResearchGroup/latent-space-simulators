"""Read-only AE40 within-trajectory spring-gradient audit on held-out stiffness networks."""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'src'),str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'tools/analysis'),str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.training import encode_frame_latent
from run_200md_rc_edge_sensitivity import grouped_springs,latent_at,load_one
from prepare_rc_physical import dump,parse_lammps_data,sha

OUT = ROOT/'notebooks/results/mini_temperature200_along_weak_audit'
MODEL = ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST = ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
SOURCE = 'stiffness_low'
IDS = tuple(range(80,120))
EXPECTED_WEAK_IDS = (80,84,86,90,92,94,95,96,97,98,99,100,101,104,106,107,108,109,115,119)
FRAMES = (1,5,10,20,50)
PRIOR = ROOT/'notebooks/results/mini_temperature200_rc40_early/selection.json'
ORIGINALS = ROOT.parent/'MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs'


def code(bundle,sim,frame):
    return encode_frame_latent(bundle['ae'],sim,frame,pos_dim=2,
        node_feature_mode=bundle['params']['node_feature_mode'],
        normalizers=bundle['normalizers'],device='cpu').detach().reshape(-1)


def network(bundle,manifest,index):
    record = manifest['datasets'][SOURCE]['records'][index]
    trajectory = Path(record['trajectory_path'])
    if int(record['source_index'])!=index or sha(trajectory)!=record['trajectory_sha256']:
        raise ValueError(f'Trajectory identity/hash changed for {index}')
    physical_path = ORIGINALS/f'network_{index:05d}'/'network.lmp'
    coeff,bonds = parse_lammps_data(physical_path.read_text().splitlines(keepends=True))
    sim = load_one(bundle,manifest,SOURCE,index)
    pairs,group_index,k = grouped_springs(sim)
    if set(pairs)!=set(bonds) or len(pairs)!=len(coeff):
        raise ValueError(f'Physical/model topology mismatch {index}')
    physical_k = np.array([coeff[bonds[p]][1] for p in pairs],float)
    rest = np.array([coeff[bonds[p]][2] for p in pairs],float)
    graph_k = k.detach().numpy().astype(float)
    if np.max(np.abs(physical_k-graph_k))>5.1e-7 or np.any(physical_k<=0) or np.any(rest<=0):
        raise ValueError(f'Invalid physical/model stiffness or rest length {index}')
    z0_standard = code(bundle,sim,0)
    theta = torch.zeros(len(pairs),requires_grad=True)
    z0 = latent_at(bundle,sim,0,theta,group_index,k)
    parity = float((z0.detach()-z0_standard).abs().max())
    if parity>1e-5:
        raise ValueError(f'Zero-edit AE parity {index}: {parity}')
    tangents = {}
    for frame in FRAMES:
        delta = code(bundle,sim,frame)-code(bundle,sim,frame-1)
        norm = torch.linalg.vector_norm(delta)
        if not bool(torch.isfinite(norm)) or float(norm)<=1e-10:
            raise ValueError(f'Undefined local tangent {index}/{frame}')
        tangents[frame] = delta/norm
    signed = []
    for frame in FRAMES:
        z = latent_at(bundle,sim,frame,theta,group_index,k)
        gradient = torch.autograd.grad((z-z0).dot(tangents[frame]),theta,
            retain_graph=True)[0].detach().numpy().astype(float)
        signed.append(gradient/graph_k)
    signed = np.stack(signed)
    if not np.isfinite(signed).all():
        raise ValueError(f'Nonfinite raw-K spring gradient {index}')
    w = physical_k*rest
    score_k = np.mean(np.abs(signed),axis=0)
    score_w = score_k/rest
    order_k = sorted(range(len(pairs)),key=lambda i:(-score_k[i],pairs[i]))
    order_w = sorted(range(len(pairs)),key=lambda i:(-score_w[i],pairs[i]))
    rank_k,rank_w = np.empty(len(pairs),int),np.empty(len(pairs),int)
    rank_k[order_k] = np.arange(1,len(pairs)+1)
    rank_w[order_w] = np.arange(1,len(pairs)+1)
    if index==119:
        prior = json.loads(PRIOR.read_text())
        if prior['model_sha256']!=sha(MODEL/'ae.pt'):
            raise ValueError('Historical AE hash changed')
        old_top = [tuple(row['pair']) for row in prior['top']['intra']]
        new_top = [pairs[i] for i in order_k[:4]]
        if new_top!=old_top:
            raise ValueError(f'119 historical raw-K top-four mismatch: {new_top} vs {old_top}')
    rows = []
    for i,pair in enumerate(pairs):
        row = {'source':SOURCE,'trajectory_id':index,'node_i':pair[0],'node_j':pair[1],
            'graph_k':graph_k[i],'physical_k':physical_k[i],'rest_length':rest[i],
            'w':w[i],'weak':bool(w[i]<=.01),'active':bool(w[i]>=.99),
            'mean_abs_dscalar_dK':score_k[i],'mean_abs_dscalar_dw':score_w[i],
            'rank_dK':int(rank_k[i]),'rank_dw':int(rank_w[i])}
        row.update({f'signed_dscalar_dK_frame{frame}':signed[j,i] for j,frame in enumerate(FRAMES)})
        rows.append(row)
    table = pd.DataFrame(rows)
    path = OUT/'gradients'/f'network_{index:05d}.csv'
    table.to_csv(path,index=False)
    meta = {'source':SOURCE,'trajectory_id':index,'trajectory_path':str(trajectory),
        'trajectory_sha256':sha(trajectory),'original_network_path':str(physical_path),
        'original_network_sha256':sha(physical_path),'gradient_csv_sha256':sha(path),
        'spring_count':len(pairs),'weak_count':int(np.count_nonzero(w<=.01)),
        'active_count':int(np.count_nonzero(w>=.99)),'encoder_zero_edit_parity':parity,
        'historical_119_top4_checked':index==119}
    dump(OUT/'gradients'/f'network_{index:05d}.json',meta)
    del sim,z0,theta
    gc.collect()
    return table,meta


def summarize(tables):
    rows = []
    for table in tables:
        index = int(table.trajectory_id.iloc[0])
        total = len(table)
        weak_total = int(table.weak.sum())
        baseline = weak_total/total
        for parameter,rank in [('dK','rank_dK'),('dw','rank_dw')]:
            for label,count in [('top4',min(4,total)),('top1pct',math.ceil(.01*total)),
                                ('top5pct',math.ceil(.05*total)),('top10pct',math.ceil(.10*total))]:
                weak_top = int(table.loc[table[rank]<=count,'weak'].sum())
                fraction = weak_top/count
                rows.append({'source':SOURCE,'trajectory_id':index,'parameterization':parameter,
                    'cutoff':label,'top_count':count,'weak_top_count':weak_top,
                    'weak_top_fraction':fraction,'weak_pool_count':weak_total,
                    'spring_count':total,'baseline_weak_fraction':baseline,
                    'weak_pool_present':weak_total>0,
                    'enrichment':fraction/baseline if weak_total else float('nan'),
                    'above_baseline':bool(fraction>baseline) if weak_total else None})
    return pd.DataFrame(rows)


def structural_inventory():
    rows = []
    for index in IDS:
        path = ORIGINALS/f'network_{index:05d}'/'network.lmp'
        coeff,bonds = parse_lammps_data(path.read_text().splitlines(keepends=True))
        w = np.array([value[1]*value[2] for value in coeff.values()],float)
        rows.append({'source':SOURCE,'trajectory_id':index,'spring_count':len(bonds),
            'weak_count':int(np.count_nonzero(w<=.01)),
            'active_count':int(np.count_nonzero(w>=.99)),
            'baseline_weak_fraction':float(np.mean(w<=.01)),
            'network_sha256':sha(path)})
    inventory = pd.DataFrame(rows)
    weak_ids = tuple(inventory.loc[inventory.weak_count.gt(0),'trajectory_id'])
    if weak_ids!=EXPECTED_WEAK_IDS:
        raise ValueError(f'Weak-spring structural cohort changed: {weak_ids}')
    return inventory


def main():
    if (OUT/'protocol.json').exists() or (OUT/'gradients').exists():
        raise FileExistsError(f'Audit already started: {OUT}')
    torch.set_num_threads(8)
    recipe = json.loads((MODEL/'recipe.json').read_text())
    manifest = json.loads(MANIFEST.read_text())
    bundle = _load_ae_cache(MODEL/'ae.pt',recipe['config'],device='cpu')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters():
        parameter.requires_grad_(False)
    if bundle['params']['edge_mode']!='compact_stored':
        raise ValueError('Expected compact_stored AE reference edges')
    inventory = structural_inventory()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'gradients').mkdir()
    inventory.to_csv(OUT/'structural_inventory.csv',index=False)
    dump(OUT/'protocol.json',{'question':'weak-spring prevalence in unrestricted within-trajectory AE40 rankings',
        'source':SOURCE,'held_out_ids':list(IDS),
        'gradient_ids':[119,*[i for i in EXPECTED_WEAK_IDS if i!=119]],
        'gradient_subset_rule':'original network has at least one w<=0.01 spring; no outcome selection',
        'structural_inventory_sha256':sha(OUT/'structural_inventory.csv'),
        'frames':list(FRAMES),
        'ranking_dK':'mean over frames of absolute d[(z(t)-z0) dot original local tangent(t)]/dK, all physical springs, pair tie break',
        'secondary_d_w':'d/dw=(d/dK)/L0, where w=K*L0; same absolute-then-mean score',
        'weak_threshold_w':.01,'active_threshold_w':.99,
        'cutoffs':['top4','ceil(1%)','ceil(5%)','ceil(10%)'],
        'ae_sha256':sha(MODEL/'ae.pt'),'ae_recipe_sha256':sha(MODEL/'recipe.json'),
        'manifest_sha256':sha(MANIFEST),'script_sha256':sha(Path(__file__)),
        'job_id':os.environ.get('PBS_JOBID'),'started_at_unix':time.time(),
        'historical_119_selection_sha256':sha(PRIOR)})
    tables,metas = [],[]
    for index in [119,*[i for i in EXPECTED_WEAK_IDS if i!=119]]:
        table,meta = network(bundle,manifest,index)
        tables.append(table)
        metas.append(meta)
        dump(OUT/'progress.json',{'completed_ids':[m['trajectory_id'] for m in metas],
            'network_meta_sha256':{str(m['trajectory_id']):sha(OUT/'gradients'/f"network_{m['trajectory_id']:05d}.json") for m in metas}})
        print(index,'springs',meta['spring_count'],'weak',meta['weak_count'],
            'active',meta['active_count'],flush=True)
    all_gradients = pd.concat(tables,ignore_index=True)
    all_gradients.to_csv(OUT/'all_gradients.csv',index=False)
    summary = summarize(tables)
    summary.to_csv(OUT/'network_summary.csv',index=False)
    cohort = []
    for (parameter,cutoff),group in summary.groupby(['parameterization','cutoff'],sort=False):
        present = group[group.weak_pool_present]
        cohort.append({'parameterization':parameter,'cutoff':cutoff,
            'networks_total':len(IDS),'networks_with_weak_pool':len(present),
            'networks_without_weak_pool':len(IDS)-len(present),
            'median_within_network_enrichment':float(present.enrichment.median()) if len(present) else None,
            'networks_above_baseline':int(present.above_baseline.sum()),
            'networks_above_baseline_denominator':len(present),
            'median_top_weak_fraction':float(present.weak_top_fraction.median()) if len(present) else None,
            'median_baseline_weak_fraction':float(present.baseline_weak_fraction.median()) if len(present) else None})
    dump(OUT/'cohort_summary.json',{'job_id':os.environ.get('PBS_JOBID'),
        'networks_total':len(IDS),'networks_with_weak_pool':len(metas),
        'networks_without_weak_pool':len(IDS)-len(metas),
        'comparisons':cohort,'per_network_summary_sha256':sha(OUT/'network_summary.csv'),
        'all_gradients_sha256':sha(OUT/'all_gradients.csv'),'protocol_sha256':sha(OUT/'protocol.json'),
        'finished_at_unix':time.time()})


if __name__=='__main__':
    main()
