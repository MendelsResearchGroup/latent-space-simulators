"""Freeze active-spring weakening designs before any physical simulation."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'src'), str(ROOT.parent/'MetaForge/src'),
                str(ROOT/'tools/analysis'), str(ROOT/'hpc/experiments/mini_temperature200_frames500')]
from lss.dynamics.experiment import _load_ae_cache
from lss.dynamics.training import encode_frame_latent
from run_200md_rc_edge_sensitivity import grouped_springs, latent_at, load_one
from prepare_rc_physical import dump, parse_lammps_data, sha

OUT = ROOT/'notebooks/results/mini_temperature200_active_pruning'
MODEL = ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123'
MANIFEST = ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
ORIGINAL = ROOT.parent/'MetaForge/results/mini_temperature_200_1500frames/low/mini_stiff_optimized_200_1500/runs/network_00119'
PRIOR = ROOT/'notebooks/results/mini_temperature200_rc40_early/selection.json'
FRAMES = (1,5,10,20,50)
ENDPOINTS = (5,10,20,30,40,50)


def code(bundle, sim, frame):
    return encode_frame_latent(bundle['ae'], sim, frame, pos_dim=2,
        node_feature_mode=bundle['params']['node_feature_mode'],
        normalizers=bundle['normalizers'], device='cpu').detach().reshape(-1)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(8)
    manifest = json.loads(MANIFEST.read_text())
    recipe = json.loads((MODEL/'recipe.json').read_text())
    bundle = _load_ae_cache(MODEL/'ae.pt', recipe['config'], device='cpu')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters():
        parameter.requires_grad_(False)
    if bundle['params']['edge_mode'] != 'compact_stored':
        raise ValueError('Expected compact_stored AE reference edges')
    sim = load_one(bundle, manifest, 'stiffness_low', 119)
    pairs, group_index, graph_k = grouped_springs(sim)
    network, script = ORIGINAL/'network.lmp', ORIGINAL/'in.compression'
    lines = network.read_text().splitlines(keepends=True)
    coeff,bonds = parse_lammps_data(lines)
    if set(pairs) != set(bonds):
        raise ValueError('Physical and AE spring topology differ')
    physical = {pair:coeff[bonds[pair]][1] for pair in pairs}
    rest = {pair:coeff[bonds[pair]][2] for pair in pairs}
    if max(abs(float(graph_k[i])-physical[p]) for i,p in enumerate(pairs)) > 5.1e-7:
        raise ValueError('AE and physical stiffness disagree')
    w = {pair:physical[pair]*rest[pair] for pair in pairs}
    active = [i for i,p in enumerate(pairs) if w[p]>=.99]
    weak = [w[p] for p in pairs if w[p]<=.01]
    if len(active)!=243 or len(weak)!=91:
        raise ValueError(f'Active/weak pool changed: {len(active)}/{len(weak)}')
    weak_level = float(np.median(weak))
    prior = json.loads(PRIOR.read_text())
    if prior['partner_id']!=61 or prior['model_sha256']!=sha(MODEL/'ae.pt'):
        raise ValueError('Prior AE/partner changed')
    source_record = manifest['datasets']['stiffness_low']['records'][119]
    if sha(Path(source_record['trajectory_path']))!=source_record['trajectory_sha256']:
        raise ValueError('Source trajectory changed')
    partner_record = manifest['datasets']['stiffness_low']['records'][61]
    if sha(Path(partner_record['trajectory_path']))!=partner_record['trajectory_sha256']:
        raise ValueError('Nearest calibration partner changed')
    partner = load_one(bundle,manifest,'stiffness_low',61)
    z0 = code(bundle,sim,0)
    direction = z0-code(bundle,partner,0)
    direction /= torch.linalg.vector_norm(direction)
    tangent = {}
    for frame in FRAMES:
        delta = code(bundle,sim,frame)-code(bundle,sim,frame-1)
        norm = torch.linalg.vector_norm(delta)
        if float(norm)<=1e-10:
            raise ValueError(f'Undefined tangent {frame}')
        tangent[frame] = delta/norm
    theta = torch.zeros(len(pairs),requires_grad=True)
    zero = latent_at(bundle,sim,0,theta,group_index,graph_k)
    parity = float((zero-z0).abs().max())
    if parity>1e-5:
        raise ValueError(f'AE encoder parity {parity}')
    inter = torch.autograd.grad(zero.dot(direction),theta,retain_graph=True)[0].detach()
    intra = torch.stack([torch.autograd.grad(
        (latent_at(bundle,sim,frame,theta,group_index,graph_k)-zero).dot(tangent[frame]),
        theta,retain_graph=True)[0].detach() for frame in FRAMES])
    scores = {'intra':intra.abs().mean(0),'inter':inter.abs()}
    top = {}
    for objective in ('intra','inter'):
        order = sorted(active,key=lambda i:(-float(scores[objective][i])/w[pairs[i]],pairs[i]))
        top[objective] = [{'pair':list(pairs[i]),'w':w[pairs[i]],'rest_length':rest[pairs[i]],
            'old_k':physical[pairs[i]],'d_scalar_dw_abs':float(scores[objective][i])/w[pairs[i]]}
            for i in order[:4]]
    forbidden = {tuple(row['pair']) for rows in top.values() for row in rows}
    pool = [pairs[i] for i in active if pairs[i] not in forbidden]
    rng = random.Random(123)
    controls = {}
    for objective in ('intra','inter'):
        target = top[objective]
        nearest = []
        for row in target:
            candidates = sorted(pool,key=lambda p:(
                abs(math.log(w[p]/row['w']))+abs(math.log(rest[p]/row['rest_length'])),p))
            nearest.append(candidates[:30])
        draws,seen = [],set()
        for trial in range(10):
            for attempt in range(10000):
                group = tuple(rng.choice(options) for options in nearest)
                signature = tuple(sorted(group))
                if len(set(group))==4 and signature not in seen:
                    break
            else:
                raise ValueError('Cannot draw unique four-spring controls')
            seen.add(signature)
            draws.append([list(p) for p in group])
        controls[objective] = draws
    original_script = script.read_text()
    if original_script.count('run 299800')!=1 or 'velocity all create 1e-07 904417' not in original_script:
        raise ValueError('Original thermal script changed')
    short_script = original_script.replace('run 299800','run 10000')
    OUT.mkdir(parents=True)
    inputs = OUT/'frozen_inputs'
    inputs.mkdir()
    designs,conditions,by_signature = [],[],{}
    for objective in ('intra','inter'):
        groups = [('baseline',-1,[]),('top',-1,[row['pair'] for row in top[objective]])]
        groups += [('random',trial,group) for trial,group in enumerate(controls[objective])]
        for kind,trial,group in groups:
            selected = tuple(sorted(tuple(p) for p in group))
            if selected not in by_signature:
                design_id = f'stiffness_low_{len(designs):03d}'
                directory = inputs/design_id
                directory.mkdir()
                edited = list(lines)
                changes = []
                for pair in selected:
                    bond_type = bonds[pair]
                    line,old_k,l0 = coeff[bond_type]
                    new_k = round(weak_level/l0,10)
                    if not (0<new_k<old_k):
                        raise ValueError(f'Invalid weakening {pair}')
                    edited[line] = f'{bond_type:7d}{new_k:14.10f}{l0:11.6f}\n'
                    changes.append({'pair':list(pair),'bond_type':bond_type,'old_k':old_k,
                        'new_k':new_k,'old_w':old_k*l0,'new_w':new_k*l0,'rest_length':l0})
                data_path,script_path = directory/'network.lmp',directory/'in.compression'
                data_path.write_text(''.join(edited))
                script_path.write_text(short_script)
                designs.append({'design_id':design_id,'network_path':str(data_path.relative_to(OUT)),
                    'network_sha256':sha(data_path),'script_path':str(script_path.relative_to(OUT)),
                    'script_sha256':sha(script_path),'changes':changes})
                by_signature[selected]=design_id
            conditions.append({'objective':objective,'kind':kind,'trial':trial,
                'pairs':[list(p) for p in selected],'design_id':by_signature[selected]})
    if len(conditions)!=24 or len(designs)!=23:
        raise ValueError(f'Wrong matrix: {len(conditions)} conditions/{len(designs)} physical designs')
    selection = {'model':'count40_seed123 AE','ae_sha256':sha(MODEL/'ae.pt'),
        'ae_recipe_sha256':sha(MODEL/'recipe.json'),'manifest_sha256':sha(MANIFEST),
        'source':'stiffness_low','trajectory_id':119,'partner_id':61,
        'partner_trajectory_sha256':sha(Path(partner_record['trajectory_path'])),
        'frames':list(FRAMES),'calibration_ids':list(range(60,80)),
        'active_rule':'original physical k*L0 >= 0.99','active_count':len(active),
        'weak_rule':'original physical k*L0 <= 0.01','weak_count':len(weak),
        'weak_level':weak_level,'ranking':'mean absolute d projected latent scalar/dw; w=k*L0; pair tie break',
        'encoder_zero_edit_parity':parity,'top':top,'controls':controls,
        'random_matching':'30 nearest active non-target edges per target slot by |log(w/w_target)|+|log(L0/L0_target)|; seed123 draws, distinct within each group',
        'random_seed':123}
    dump(OUT/'selection.json',selection)
    protocol = {'status':'frozen_before_lammps','source':'stiffness_low','trajectory_id':119,
        'model_sha256':selection['ae_sha256'],'selection_sha256':sha(OUT/'selection.json'),
        'original_network_sha256':sha(network),'original_script_sha256':sha(script),
        'original_trajectory_sha256':sha(Path(source_record['trajectory_path'])),
        'lammps_wrapper_sha256':sha(ROOT.parent/'DL-course-project/.runtime/lammps/bin/lmp'),
        'lammps_binary_sha256':sha(ROOT.parent/'DL-course-project/.runtime/lammps-2023/lammps/lmp'),
        'thermal_seed':904417,'md_cadence':200,'saved_frames':51,'fit_frames':[10,50],
        'endpoints':list(ENDPOINTS),'primary_metrics':['abs_delta_p_boundary_fit_10_50','effect_delta_ly_rms_0_50'],
        'selection_boundary':'23 unique graphs frozen before physics; no physical outcome selects or revises an intervention',
        'interpretation':'adaptive single-network pilot, not independent confirmation'}
    dump(OUT/'physical_protocol.json',protocol)
    dump(OUT/'frozen_designs.json',{'protocol_sha256':sha(OUT/'physical_protocol.json'),
        'designs':designs,'conditions':conditions})
    print(json.dumps({'active_count':len(active),'weak_count':len(weak),'weak_level':weak_level,
        'top':top,'designs':len(designs),'conditions':len(conditions),
        'frozen_designs_sha256':sha(OUT/'frozen_designs.json')},indent=2))


if __name__=='__main__':
    main()
