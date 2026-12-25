"""Independent, original-start gradient paths for the frozen stiffness cohort."""
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
from hpc.experiments.lens_axis_v1 import design as fits
import numpy as np
import torch

from hpc.experiments.lens_roll40_k_v1 import pipeline as prior
from hpc.experiments.lens_spring_v1.pipeline import C, physical, read, spring_steps
from . import geometry

CODE = Path(__file__).resolve().parent
P = read(CODE/'protocol.json')
OUT = C.ROOT/'notebooks/results'/P['job']
MOTION = OUT.parent/'lens_motion_k_v1/s123'
SPRING = OUT.parent/'lens_spring_v1'
NETWORKS = {}
CAL = {}


def initialize():
    global D0, D50, MLP, STATS, AE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bundle,receipt = C.model_bundle()
    AE = bundle['ae']
    if receipt['selected_ae_sha256']!=P['ae']:
        raise ValueError('Wrong AE')
    C.J.checked(MOTION/'freeze.json','c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    C.J.checked(SPRING/'freeze.json','d92d3914fbd2252263551a9f00c813f0fde9216f442da39fc97537a94e6deaf1')
    C.J.checked(prior.FREEZE,'c0fb2d44869e505346a2ee75ddf39fc40a68dc3f24911258f6f57330158288d8')
    motion, spring = read(MOTION/'freeze.json'), read(SPRING/'freeze.json')
    D50 = torch.tensor(motion['calibration']['stiffness_low']['axes']['50'],dtype=torch.float64)
    D0 = torch.tensor(spring['direction'],dtype=torch.float64)
    checkpoint = prior.PROP/'selected_propagator.pt'
    C.J.checked(checkpoint,P['propagator'])
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['epoch']!=20 or state['ae']!=P['ae']:
        raise ValueError('Mismatched propagator')
    MLP = prior.R.DeltaLatentDynamicsMLP(2,64,context_dim=16,graph_context_dim=16,
        context_include_temperature=False,context_pool_mode='mean')
    MLP.load_state_dict(state['model_state_dict'])
    MLP.double().eval().requires_grad_(False)
    STATS = {key:t.double() for key,t in state['stats'].items()}
    nets = {}
    for i in range(80,120):
        name=f'stiffness_low_{i:05d}'
        net=motion['networks'][name]
        info=physical.read_network('stiffness_low',i)
        if (physical.verification_info(info)!=net['verification'] or
                net['original']!=info['source_network_sha256'] or
                not np.array_equal(info['k'],net['k']) or
                not np.array_equal(np.flatnonzero(~info['fixed']),net['free'])):
            raise ValueError(name)
        info['sim']=[info['sim'][0],info['sim'][50]]
        NETWORKS[name]=info
        nets[name]=net
    # Only calibration examples, never target labels, determine the two native axes.
    axis = motion['calibration']['stiffness_low']
    CAL['groups'] = axis['low']+axis['high']
    for sim in C.J.load_split('forty','calibration'):
        idx = int(sim[0].source_sim_id)
        if sim[0].source_dataset.startswith('mini_node') and idx in (70,73):
            CAL['node',idx]=[sim[0]]
        if sim[0].source_dataset.startswith('mini_stiff') and idx in CAL['groups']:
            CAL['stiffness',idx]=[sim[0],sim[50]]
    C.J.load_split.cache_clear()
    return nets


def objective(info,mode,x,k):
    dk = k-info['sim'][0].reference_context_edge_attr[:,3].double()
    if mode=='initial':
        return -C.conditional_latent(info,x,0,dk).dot(D0)
    if mode=='observed':
        return (C.conditional_latent(info,x,1,dk)-C.conditional_latent(info,x,0,dk)).dot(D50)
    if mode!='rollout':
        raise ValueError(mode)
    # Same reference features as conditional_latent, keeping derivatives of the
    # static context with respect to positions AND spring constants.
    ref = info['sim'][0]
    base = ref.reference_context_positions[:,:2].double()
    index = ref.edge_index.long()
    box = 2*ref.reference_box_half_extent.double()
    def geometry_features(pos):
        v = pos[index[1]]-pos[index[0]]
        v = v-torch.round(v/box)*box
        return torch.cat([v,v.norm(dim=1,keepdim=True)],dim=1)
    attrs = ref.reference_context_edge_attr[:,:3].double() + (geometry_features(base+x)-geometry_features(base))
    norm=C.model_bundle()[0]['normalizers']
    edge=(torch.cat([attrs,k[:,None]],1)-norm['ref_edge_mean'])/norm['ref_edge_std']
    h=AE.encode_reference_graph(base+x,edge,index)
    context=(h.mean(0,keepdim=True)-STATS['context_mean'])/STATS['context_std']
    node=(-norm['node_feature_mean']/norm['node_feature_std']).reshape(1,-1).expand(len(base),-1)
    delta=(-norm['edge_mean']/norm['edge_std']).reshape(1,-1).expand(len(k),-1)
    features=torch.cat((node,node.new_zeros((len(base),1))),-1)
    states=C.J.SPATIAL.S.encode_nodes(AE,features,h,delta,index)
    z0=AE.pool(states).reshape(1,2)
    z=z0
    for _ in range(50):
        dz=MLP((z-STATS['z_mean'])/STATS['z_std'],context)
        z=z+dz*STATS['dz_std']+STATS['dz_mean']
    return (z-z0).flatten().dot(D50)


def export(folder,info,x,k):
    if not x.any():
        lines=spring_steps.spring_lines(info,k)
    else:
        # Use the established periodic atom/rest-length writer. Replace only
        # the K column afterwards because the old log-K writer disallows zero.
        physical.export(info,folder,x,np.zeros(len(k)))
        lines=(folder/'network.lmp').read_text().splitlines(keepends=True)
        for pair,value,old in zip(info['pairs'],k,info['k']):
            if value!=old:
                b=info['bonds'][pair]
                line=info['coeff'][b][0]
                fields=lines[line].split()
                if len(fields)!=3 or int(fields[0])!=b:
                    raise ValueError('Invalid bond text')
                lines[line]=f'{b} {value:.17g} {fields[2]}\n'
    coeff,bonds=C.parse_lammps_data(lines)
    if bonds!=info['bonds']:
        raise ValueError('Connectivity changed')
    atoms,_=C.original_atoms(lines,len(x))
    np.testing.assert_allclose(atoms,info['atoms']+x,rtol=0,atol=5.1e-11)
    np.testing.assert_array_equal(k,[coeff[bonds[p]][1] for p in info['pairs']])
    pairs=np.asarray(info['pairs'])
    moved=np.any(x[pairs]!=0,axis=(1,2))
    v=atoms[pairs[:,1]]-atoms[pairs[:,0]]
    length=np.linalg.norm(v-info['box']*np.round(v/info['box']),axis=1)
    expected=np.where(moved,length,[info['coeff'][bonds[p]][2] for p in info['pairs']])
    np.testing.assert_allclose(expected,[coeff[bonds[p]][2] for p in info['pairs']],rtol=0,atol=5.1e-11)
    folder.mkdir(parents=True,exist_ok=True)
    graph,script=folder/'network.lmp',folder/'in.compression'
    graph.write_text(''.join(lines))
    text=info['script'].read_text()
    if text.count('run 299800')!=1:
        raise ValueError('Unexpected script')
    script.write_text(text.replace('run 299800','run 10000'))
    return dict(graph=C.sha(graph),script=C.sha(script))


def select(ids,importance,percent):
    return ids[np.argsort(-importance[ids],kind='stable')[:(len(ids)*percent+99)//100]]


def _path(spec,name):
    info=NETWORKS[name]
    out=OUT/spec['id']
    moves=spec['edit']!='k'
    springs=spec['edit']!='x'
    free=np.flatnonzero(~info['fixed'])
    x=np.zeros_like(info['atoms'])
    k=torch.tensor(info['k'],dtype=torch.float64)
    xstep=info['mean_rest']*spec['rate']
    kstep=float(k.mean())*spec['rate']
    attempts,rows,scores=[],[],[]
    failed=False
    for n in range(1,max(P['steps'])+1):
        if not failed:
            xt=torch.from_numpy(x).requires_grad_()
            kt=k.detach().requires_grad_()
            score=objective(info,spec['mode'],xt,kt)
            gx,gk=torch.autograd.grad(score,(xt,kt))
            if not all(torch.isfinite(v).all() for v in (score,gx,gk)):
                raise ValueError(f'Nonfinite gradient {name}/{n}')
            scores.append(float(score.detach()))
            grad=-gx.numpy()
            if n==1:
                nodes=select(free,np.linalg.norm(grad,axis=1),spec['percent']) if moves else np.array([],int)
                edges=select(np.arange(len(k)),gk.abs().numpy(),spec['percent']) if springs else np.array([],int)
            if moves:
                dx=np.zeros_like(x)
                norm=np.linalg.norm(grad[nodes],axis=1).max()
                if norm>0:
                    dx[nodes]=grad[nodes]*(xstep/norm)
                    new,log=geometry.advance(info,x,dx,spec['constraint'])
                    attempts.append(log)
                    if log['success']:
                        if np.linalg.norm(new-x,axis=1).max()>xstep*(1+1e-9):
                            raise ValueError('Position budget exceeded')
                        x=new
                    elif not springs:
                        failed=True
            if springs:
                dk=torch.zeros_like(k)
                dk[edges]=-gk[edges]
                k=spring_steps.projected_step(k,dk,kstep)
        if n not in P['steps']:
            continue
        label=f'{name}_step{n}'
        row=dict(name=name,arm=f'step{n}',label=label,steps=n,
                 sites=nodes.tolist(),edges=edges.tolist(),attempts=attempts.copy(),
                 delta=x.tolist(),k=k.tolist(),scores=scores.copy(),zero_count=int((k==0).sum()))
        if failed:
            row.update(status='geometry_failed',failure=f'blocked at step {len(scores)}')
        else:
            if np.any(x[info['fixed']]) or np.any(k.numpy()<0):
                raise ValueError('Fixed boundary or K violated')
            row.update(status='frozen',**export(out/'physics'/label,info,x,k.numpy()))
        rows.append(row)
    return rows


@lru_cache(maxsize=4)
def load_fit(seed):
    if seed==123:
        return C.model_bundle(), MLP, STATS, D0, D50
    pair=fits.load(seed)
    prop=OUT/'fits'/f's{seed}'/'propagator'
    receipt=read(prop/'selection.json')
    checkpoint=prop/'selected_propagator.pt'
    C.J.checked(checkpoint,receipt['selected_propagator_sha256'])
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['ae']!=pair[1]['selected_ae_sha256'] or state['epoch']!=receipt['selected_epoch']:
        raise ValueError('Unmatched model')
    model=prior.R.DeltaLatentDynamicsMLP(2,64,context_dim=16,graph_context_dim=16,
        context_include_temperature=False,context_pool_mode='mean')
    model.load_state_dict(state['model_state_dict'])
    model.double().eval().requires_grad_(False)
    stats={k:v.double() for k,v in state['stats'].items()}
    def point(family,i,t):
        info=prior.motion.G.info_for(family+'_low',i,{i:CAL[family,i]})
        return C.conditional_latent(info, torch.zeros(info['atoms'].shape,dtype=torch.float64),t)
    with patch.object(C,'model_bundle',lambda:pair),torch.no_grad():
        initial=point('node',70,0)-point('node',73,0)
        late=torch.stack([point('stiffness',i,1) for i in CAL['groups']])
        diff=late[5:].mean(0)-late[:5].mean(0)
    return pair,model,stats,initial/initial.norm(),diff/diff.norm()


def path(seed,spec,name):
    pair,mlp,stats,d0,d50 = load_fit(seed)
    import sys
    with patch.object(C,'model_bundle',lambda:pair),patch.multiple(sys.modules[__name__],
          OUT=OUT/f's{seed}',AE=pair[0]['ae'],MLP=mlp,STATS=stats,D0=d0,D50=d50):
        return _path(spec,name)
