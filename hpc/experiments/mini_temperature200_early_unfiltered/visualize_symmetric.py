"""Plot frozen top-four and top-eight symmetric edit motions for all eight originals."""
from __future__ import annotations
import hashlib,importlib.util,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'notebooks/results/mini_temperature200_early_unfiltered'
FIGURES=OUT/'visualizations'
VISUAL_SOURCE=ROOT/'hpc/experiments/mini_temperature200_early_direction_cohort/visualize_directions.py'
spec=importlib.util.spec_from_file_location('early_direction_visuals',VISUAL_SOURCE)
visual=importlib.util.module_from_spec(spec);sys.modules[spec.name]=visual;spec.loader.exec_module(visual)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
read=lambda path:json.loads(Path(path).read_text())
def require(ok,msg):
 if not ok:raise ValueError(msg)
def arrays(path):
 with np.load(path,allow_pickle=False) as source:return {name:source[name].copy() for name in source.files}
def p_fit(pos,sides):
 width=pos[:,sides['right'],0].mean(1)-pos[:,sides['left'],0].mean(1)
 height=pos[:,sides['top'],1].mean(1)-pos[:,sides['bottom'],1].mean(1)
 t=np.arange(80,101,dtype=float);t-=t.mean();den=float(t@t)
 sx=float(t@((width-width[0])/width[0])[80:101]/den)
 sy=float(t@((height-height[0])/height[0])[80:101]/den)
 require(abs(sx)>1e-12,'Undefined axial p fit')
 return -sy/sx

def design_trajectory(design):
 reused=design['reused_prior']
 if reused:
  path=Path(reused['artifacts']['trajectory.npz']['path']);result_path=Path(reused['artifacts']['result.json']['path']);expected=reused['artifacts']['trajectory.npz']['sha256']
 else:
  path=OUT/'runs'/design['design_id']/'trajectory.npz';result_path=OUT/'runs'/design['design_id']/'result.json';result=read(result_path);expected=result['trajectory_npz_sha256']
 result=read(result_path)
 require(result['valid'] and sha(path)==expected,'Frozen physical trajectory invalid/changed')
 a=arrays(path);require(np.array_equal(a['steps'],np.arange(101)*200),'Physical frame cadence changed')
 return a,{'design_id':design['design_id'],'prior_design_id':reused['prior_design_id'] if reused else None,'result_sha256':sha(result_path),'trajectory_npz_sha256':sha(path)}

def network_info(i,count,protocol,frozen):
 n=protocol['networks'][str(i)];ref=arrays(Path(n['prior_reference']['path']))
 sides={name:ref['side_'+name] for name in ('left','right','top','bottom')}
 selected={}
 for orientation in ('forward','reverse'):
  conditions=[row for row in frozen['logical_conditions'] if (row['trajectory_id'],row['arm'],row['top_count'],row['amplitude'],row['orientation'])==(i,'B_symmetric',count,'large',orientation)]
  require(len(conditions)==1,'Expected one B symmetric logical condition')
  selected[orientation]=next(d for d in frozen['designs'] if d['design_id']==conditions[0]['design_id'])
 base_item=n['baseline'];base_path=Path(base_item['artifacts']['trajectory.npz']['path']);require(sha(base_path)==base_item['artifacts']['trajectory.npz']['sha256'],'Reused baseline trajectory changed')
 baseline=arrays(base_path);require(np.array_equal(baseline['steps'],np.arange(101)*200),'Reused baseline cadence changed')
 data={};identities={}
 for orientation,design in selected.items():data[orientation],identities[orientation]=design_trajectory(design)
 for orientation in ('forward','reverse'):
  require(np.max(np.abs(data[orientation]['positions'][0]-baseline['positions'][0]))<=1e-12,'Common frame0 geometry changed')
  require(np.max(np.abs(data[orientation]['boxes'][:,:2]-baseline['boxes'][:,:2]))<=1e-10,'Imposed axial box changed')
 original=visual.nonaffine(ref['positions'],ref['boxes'],ref['positions'][0])
 base_u=visual.nonaffine(baseline['positions'],baseline['boxes'],ref['positions'][0])
 R=original[1:];den=float(np.sum(R*R));require(den>1e-20,'Original path norm undefined')
 extra={};q={};cos={};p={'baseline':p_fit(baseline['positions'],sides)}
 for orientation in ('forward','reverse'):
  u=visual.nonaffine(data[orientation]['positions'],data[orientation]['boxes'],ref['positions'][0]);d=u-base_u
  extra[orientation]=d[100]
  q[orientation]=float(np.sum(R*d[1:])/den)
  cos[orientation]=float(np.sum(R*d[1:])/(np.linalg.norm(R)*np.linalg.norm(d[1:])))
  p[orientation]=p_fit(data[orientation]['positions'],sides)
 chosen={tuple(sorted(change['pair'])) for change in selected['forward']['changes']}
 require(len(chosen)==count and chosen=={tuple(sorted(change['pair'])) for change in selected['reverse']['changes']},'Selected spring set changed')
 pairs=visual.bonds(Path(n['inputs']['original_network']['path']))
 info={'network_id':i,'positions':baseline['positions'][100],'box':baseline['boxes'][100],'pairs':pairs,'selected':chosen,'original':original[100],'extra':extra,'q':q,'cosine':cos,'p':p}
 return info,{'trajectory_id':i,'original_reference_sha256':n['prior_reference']['sha256'],'baseline_design_id':base_item['design_id'],'baseline_trajectory_sha256':sha(base_path),'designs':identities,'selected_pairs':[list(pair) for pair in sorted(chosen)],'p_boundary_fit_80_100':p,'delta_p_edited_minus_original':{name:p[name]-p['baseline'] for name in ('forward','reverse')},'q_1_100':q,'cosine_1_100':cos}

def response_label(info,name,scale):
 original=info['p']['baseline']
 if name=='baseline':return f'Original p = {original:+.6f}\narrows ×{scale:.2g}'
 edited=info['p'][name];delta=edited-original
 delta_label=f'{delta:+.2e}' if abs(delta)<5e-6 else f'{delta:+.6f}'
 return f'Original p = {original:+.6f}\nEdited p = {edited:+.6f}\nΔp = {delta_label}\narrows ×{scale:.2g}'

def main():
 protocol=read(OUT/'protocol.json');frozen=read(OUT/'frozen_designs.json');complete=read(OUT/'run_complete.json')
 require(frozen['status']=='frozen_before_lammps' and frozen['protocol_sha256']==sha(OUT/'protocol.json') and complete['status']=='completed','Frozen completed unfiltered study required')
 visual.apply_editorial_style();FIGURES.mkdir(exist_ok=True)
 ids=(80,81,82,84,90,94,95,96);manifest={'script_sha256':sha(__file__),'visual_dependency_sha256':sha(VISUAL_SOURCE),'protocol_sha256':sha(OUT/'protocol.json'),'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),'run_complete_sha256':sha(OUT/'run_complete.json'),'amplitude':'large','arm':'B_symmetric','frame':100,'p_fit_window':[80,100],'path_window':[1,100],'network_ids':list(ids),'figures':{}}
 for count in (4,8):
  rows=[network_info(i,count,protocol,frozen) for i in ids]
  infos=[row[0] for row in rows];records=[row[1] for row in rows]
  fig,axes=plt.subplots(8,3,figsize=(14.5,29),constrained_layout=False)
  for index,info in enumerate(infos):
   original_scale,edit_scale=visual.magnifications(info)
   visual.draw_network(axes[index,0],info,info['original'],visual.PAPER_COLORS['blue'],original_scale,f"ID {info['network_id']} · original motion",response_label(info,'baseline',original_scale))
   for column,name,color in ((1,'forward',visual.PAPER_COLORS['red']),(2,'reverse',visual.PAPER_COLORS['purple'])):
    visual.draw_network(axes[index,column],info,info['extra'][name],color,edit_scale,f'{name.capitalize()} · extra motion',response_label(info,name,edit_scale))
   records[index]['original_arrow_magnification']=original_scale;records[index]['shared_forward_reverse_arrow_magnification']=edit_scale
  fig.suptitle(f'Unrestricted top-{count} symmetric edits · eight original networks',x=.035,y=.995,ha='left',fontsize=18)
  fig.text(.035,.982,'Actual frame-100 node motion · p from fitted boundary strains, frames 80–100. Blue = original nonaffine motion; red/purple = edit minus same-network baseline. Gold = edited springs.',fontsize=10)
  fig.subplots_adjust(left=.035,right=.985,top=.969,bottom=.055,wspace=.08,hspace=.43)
  fig.text(.035,.025,'Both large signed edits use matched per-edge magnitudes min(0.10 × median original K, 0.5 × each original K). Forward and reverse share one arrow scale per network; original arrows use the separate printed scale.',fontsize=9)
  path=FIGURES/f'unfiltered_top{count}_symmetric_large_all8.png';fig.savefig(path,dpi=160);plt.close(fig)
  manifest['figures'][f'top{count}']={'path':str(path.relative_to(ROOT)),'sha256':sha(path),'records':records}
 (FIGURES/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps({'top4':manifest['figures']['top4']['sha256'],'top8':manifest['figures']['top8']['sha256']},indent=2))
if __name__=='__main__':main()
