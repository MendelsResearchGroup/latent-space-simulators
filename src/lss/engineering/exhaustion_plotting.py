"""Read-only figures for the frozen adaptive-group engineering study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from graph_utils import draw_graph

from lss.plotting import PAPER_COLORS


def guided_table(effects: pd.DataFrame) -> pd.DataFrame:
    """One original, 40-attempt and terminal physical p per development ID."""
    guided = effects.loc[effects.kind.eq('top') & effects.valid.eq(True)].copy()
    if len(guided) != 80 or guided.trajectory_id.nunique() != 40:
        raise ValueError('Expected 80 valid guided endpoints on 40 originals')
    p = guided.pivot(index='trajectory_id', columns='endpoint', values='p_boundary_fit_10_50')
    base = guided.groupby('trajectory_id').baseline_p_boundary_fit_10_50.agg(['min', 'max'])
    if not np.allclose(base['min'], base['max'], atol=1e-12):
        raise ValueError('Original physical baselines differ by endpoint')
    table = pd.DataFrame({'original':base['min'], 'step40':p['step40'], 'terminal':p['terminal']})
    if table.index.tolist() != list(range(80,120)) or table.isna().any().any():
        raise ValueError('Incomplete development cohort')
    table['delta_step40'] = table.step40-table.original
    table['delta_terminal'] = table.terminal-table.original
    return table


def plot_physical_path(table: pd.DataFrame):
    """Every original's physical response across the predeclared edit endpoints."""
    fig, axes = plt.subplots(1,2,figsize=(12.6,4.7),layout='constrained',width_ratios=(.9,1.1))
    ax, change = axes
    x=np.arange(3)
    for network_id,row in table.iterrows():
        color=PAPER_COLORS['red'] if network_id==103 else PAPER_COLORS['slate']
        alpha=.95 if network_id==103 else .30
        lw=1.75 if network_id==103 else .8
        ax.plot(x,row[['original','step40','terminal']].to_numpy(float),'-o',color=color,lw=lw,
                ms=3 if network_id==103 else 2,alpha=alpha,zorder=3 if network_id==103 else 1)
    ax.plot([],[],color=PAPER_COLORS['slate'],lw=1.1,label='All 40 originals')
    ax.plot([],[],color=PAPER_COLORS['red'],lw=1.8,label='ID 103: p increases')
    ax.set(xticks=x,xticklabels=['Original','40 update attempts','Terminal'],ylabel='Physical p-ratio',
           title='Original → frozen edit → terminal edit')
    ax.grid(axis='y',alpha=.25);ax.legend(frameon=False,fontsize=8,loc='lower left')
    for col,offset,color,label in [('delta_step40',-.13,PAPER_COLORS['sky'],'40 attempts'),
                                   ('delta_terminal',.13,PAPER_COLORS['blue'],'Terminal')]:
        change.scatter(table.index.to_numpy()+offset,table[col],s=19,color=color,alpha=.82,
                       edgecolor='white',linewidth=.35,label=label,zorder=3)
    change.scatter([103-.13,103+.13],[table.loc[103,'delta_step40'],table.loc[103,'delta_terminal']],
                   s=45,facecolor='white',edgecolor=PAPER_COLORS['red'],linewidth=1.35,zorder=5)
    change.annotate('ID 103',xy=(103+.13,table.loc[103,'delta_terminal']),xytext=(107,.012),
                    arrowprops={'arrowstyle':'-','color':PAPER_COLORS['red'],'lw':.8},
                    fontsize=8,color=PAPER_COLORS['red'])
    change.axhline(0,color=PAPER_COLORS['ink'],lw=.8)
    change.set(xlim=(79,120),xlabel='Original network ID',ylabel='Physical Δp versus original',
               title='All 40 paired physical changes')
    change.grid(axis='y',alpha=.25)
    change.legend(frameon=False,fontsize=8,ncol=2,loc='lower left')
    return fig


def plot_high_p_dumbbell(cohort: pd.DataFrame):
    """Original and terminal physical p for every original above the declared cutoff."""
    ordered=cohort.sort_values('original',ascending=False)
    fig,ax=plt.subplots(figsize=(9.3,5.6),layout='constrained')
    for row_index,(network_id,row) in enumerate(ordered.iterrows()):
        y=len(ordered)-1-row_index
        ax.plot([row.terminal,row.original],[y,y],color=PAPER_COLORS['light'],lw=1.25,zorder=1)
        ax.scatter(row.original,y,color=PAPER_COLORS['slate'],s=44,edgecolor='white',linewidth=.45,zorder=3)
        ax.scatter(row.terminal,y,color=PAPER_COLORS['blue'],s=44,edgecolor='white',linewidth=.45,zorder=3)
        ax.annotate(f'{row.original:.3f}',(row.original,y),xytext=(5,0),textcoords='offset points',
                    ha='left',va='center',fontsize=7,color=PAPER_COLORS['slate'])
        ax.annotate(f'{row.terminal:.3f}',(row.terminal,y),xytext=(-5,0),textcoords='offset points',
                    ha='right',va='center',fontsize=7,color=PAPER_COLORS['blue'])
    ax.axvline(0,color=PAPER_COLORS['ink'],lw=.85,alpha=.75)
    ax.set(yticks=range(len(ordered)),yticklabels=list(reversed(ordered.index.tolist())),
           ylim=(-.7,len(ordered)-.3),xlabel='Physical p-ratio (boundary strain fit, MD frames 10–50)',
           ylabel='Original network ID',title=f'Original p > 0.1 · all {len(ordered)} networks')
    ax.grid(axis='x',alpha=.2)
    ax.plot([],[],marker='o',linestyle='',color=PAPER_COLORS['slate'],label='Original reference')
    ax.plot([],[],marker='o',linestyle='',color=PAPER_COLORS['blue'],label='Terminal edited reference')
    ax.legend(frameon=False,loc='lower left',fontsize=8,ncol=2)
    return fig


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _section(lines: list[str], heading: str) -> list[list[str]]:
    start=next(i for i,line in enumerate(lines) if line.startswith(heading))+1
    rows=[]
    for line in lines[start:]:
        if not line.strip():
            if rows:break
            continue
        rows.append(line.split())
    return rows


def _reference_graph(path: Path) -> nx.Graph:
    lines=path.read_text().splitlines()
    atoms=_section(lines,'Atoms #')
    bonds=_section(lines,'Bonds #')
    box={}
    for line in lines:
        words=line.split()
        if len(words)>=4 and words[-2:]==['xlo','xhi']:
            box.update(x1=float(words[0]),x2=float(words[1]))
        if len(words)>=4 and words[-2:]==['ylo','yhi']:
            box.update(y1=float(words[0]),y2=float(words[1]))
    if set(box)!={'x1','x2','y1','y2'}:raise ValueError(f'Missing LAMMPS box: {path}')
    graph=nx.Graph(box=box)
    for row in atoms:
        graph.add_node(int(row[0])-1,pos=(float(row[4]),float(row[5])))
    for row in bonds:
        graph.add_edge(int(row[2])-1,int(row[3])-1)
    if set(graph.nodes)!=set(range(len(atoms))):raise ValueError(f'Noncontiguous atom IDs: {path}')
    return graph


def reference_pair(run: Path, manifest: dict, frozen: dict, network_id: int):
    """Load verified pristine and terminal reference graphs; exclude MD-frame positions."""
    row=next(c for c in frozen['conditions'] if c['trajectory_id']==network_id and
             c['endpoint']=='terminal' and c['kind']=='top')
    record=manifest['datasets']['node_low']['records'][network_id]
    original=Path(record['trajectory_path']).parent.parent/'runs'/f'network_{network_id:05d}'/'network.lmp'
    edited=run/row['network_path']
    if _sha(original)!=frozen['networks'][str(network_id)]['source_network_sha256'] or _sha(edited)!=row['network_sha256']:
        raise ValueError(f'Reference graph hash mismatch: {network_id}')
    before=_reference_graph(original);after=_reference_graph(edited)
    if set(before.edges)!=set(after.edges) or set(before.nodes)!=set(after.nodes):
        raise ValueError(f'Topology mismatch: {network_id}')
    changes={int(c['node_id']):np.asarray(c['actual_delta_xy'],float) for c in row['node_changes']}
    for node in before.nodes:
        shift=np.asarray(after.nodes[node]['pos'])-np.asarray(before.nodes[node]['pos'])
        if not np.allclose(shift,changes.get(node,np.zeros(2)),atol=2e-8,rtol=0):
            raise ValueError(f'Saved node move mismatch: {network_id}/{node}')
    return before,after,changes


def _draw_reference(ax,graph,color,linestyle,node_size,alpha):
    previous=len(ax.collections)
    draw_graph(graph,periodic_edges=False,node_color=color,node_size=node_size,
               show_labels=False,ax=ax,show=False)
    for artist in ax.collections[previous:]:
        artist.set_alpha(alpha)
        if isinstance(artist,LineCollection):
            artist.set_color(color);artist.set_linewidth(.65);artist.set_linestyle(linestyle)
        elif isinstance(artist,PathCollection):
            artist.set_edgecolor('none')


def plot_terminal_reference_overlays(run: Path, manifest: dict, frozen: dict,
                                     table: pd.DataFrame, ids: tuple[int,...]):
    """Original and edited *reference* networks in the same physical coordinates."""
    fig,axes=plt.subplots(2,2,figsize=(12.2,10.8),layout='constrained')
    for ax,network_id in zip(axes.flat,ids,strict=True):
        original,edited,changes=reference_pair(run,manifest,frozen,network_id)
        _draw_reference(ax,original,PAPER_COLORS['slate'],'--',4,.42)
        _draw_reference(ax,edited,PAPER_COLORS['blue'],'-',4,.72)
        moved=sorted(n for n,v in changes.items() if np.any(v!=0))
        start=np.asarray([original.nodes[n]['pos'] for n in moved],float)
        vectors=np.asarray([changes[n] for n in moved],float)
        ax.quiver(start[:,0],start[:,1],vectors[:,0],vectors[:,1],angles='xy',scale_units='xy',scale=1,
                  color=PAPER_COLORS['orange'],width=.0023,alpha=.75,zorder=5)
        row=table.loc[network_id]
        ax.set(title=f'ID {network_id} · p {row.original:+.4f} → {row.terminal:+.4f}',
               xlabel='Reference x',ylabel='Reference y',aspect='equal')
        ax.grid(False)
        ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([],[],color=PAPER_COLORS['slate'],ls='--',lw=1.2,label='Original reference'),
                        Line2D([],[],color=PAPER_COLORS['blue'],lw=1.2,label='Terminal edited reference'),
                        Line2D([],[],color=PAPER_COLORS['orange'],marker='>',lw=1,label='Actual node moves')],
               loc='outside upper center',ncol=3,frameon=False,fontsize=9)
    return fig
