"""Rebuild the original engineering plot layouts from frozen JEPA artifacts."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = OUT = E = D = Z = None

def configure(root, output):
    global ROOT, OUT, E, D, Z
    ROOT, OUT = Path(root).resolve(), Path(output).resolve()
    E = ROOT / "notebooks/results/paper_jepa_lowt_engineering_v1"
    D = ROOT / "notebooks/results/paper_jepa_lowt_engineering_dose_v1"
    Z = ROOT / "notebooks/results/paper_jepa_lowt_v1/two_evaluation/plot_curves.csv"
    OUT.mkdir(parents=True, exist_ok=True)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def savefig(fig, stem):
    for ext, kw in (("pdf", {}), ("png", {"dpi":300})):
        fig.savefig(OUT/f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)

def read_dump(path):
    lines=path.read_text().splitlines(); frames=[]; i=0
    while i<len(lines):
        if lines[i]=="ITEM: TIMESTEP":
            n=int(lines[i+3]); hdr=lines[i+8].split()[2:]
            a=np.array([[float(v) for v in lines[i+9+j].split()] for j in range(n)])
            c={v:j for j,v in enumerate(hdr)}; a=a[np.argsort(a[:,c["id"]])]
            frames.append(a[:,[c["x"],c["y"]]]); i += 9+n
        else: i += 1
    return np.stack(frames)

def slopes(path, reference_path):
    p=read_dump(path); ref,_=lammps_graph(reference_path); x,y=ref[:,0],ref[:,1]
    s={"l":np.flatnonzero(x<=np.quantile(x,.1)),"r":np.flatnonzero(x>=np.quantile(x,.9)),
       "b":np.flatnonzero(y<=np.quantile(y,.1)),"t":np.flatnonzero(y>=np.quantile(y,.9))}
    w=p[:,s["r"],0].mean(1)-p[:,s["l"],0].mean(1)
    h=p[:,s["t"],1].mean(1)-p[:,s["b"],1].mean(1)
    ex=(w-w[0])/w[0]; ey=(h-h[0])/h[0]; fit=np.arange(10,51)
    bx=float(np.polyfit(fit,ex[fit],1)[0]); by=float(np.polyfit(fit,ey[fit],1)[0])
    return bx,by,-by/bx

def lammps_graph(path):
    lines=path.read_text().splitlines(); n=int(next(x.split()[0] for x in lines if x.strip().endswith("atoms")))
    ia=next(i for i,x in enumerate(lines) if x.startswith("Atoms"))+2
    pos=np.zeros((n,2))
    for x in lines[ia:ia+n]:
        q=x.split(); pos[int(q[0])-1]=[float(q[4]),float(q[5])]
    ib=next(i for i,x in enumerate(lines) if x.startswith("Bonds"))+2; edges=[]
    while ib<len(lines) and lines[ib].strip():
        q=lines[ib].split(); edges.append((int(q[2])-1,int(q[3])-1)); ib+=1
    return pos,edges

def jitter(ids, seed, width=.085):
    rng=np.random.default_rng(seed); order=np.argsort(ids); out=np.empty(len(ids)); out[order]=rng.uniform(-width,width,len(ids)); return out

def lower_p_between_vectors(ranking):
    return -np.asarray(ranking["vectors"]["between"], dtype=float)

def edit_directions():
    cal=load(E/"calibration.json"); cp=np.load(E/"calibration_paths.npz")
    curves=pd.read_csv(Z); sub=curves[(curves.arm=="spatial_jepa")&(curves.source=="node_low")&(curves.trajectory_id==90)]
    pivot=sub.pivot(index="frame",columns="axis",values="latent").sort_index(); path=pivot[["dz0","dz1"]].to_numpy()[:21]
    low=[np.where(cp["ids"]==i)[0][0] for i in cal["low_ids"]]; high=[np.where(cp["ids"]==i)[0][0] for i in cal["high_ids"]]
    target=1e-4
    def interp(j): return np.array([np.interp(target,cp["progress"][j],cp["z"][j,:,k]) for k in range(2)])
    lo=np.stack([interp(j) for j in low]); hi=np.stack([interp(j) for j in high])
    pos,edges=lammps_graph(E/"frozen_inputs/node_low_00090_000/network.lmp")
    ranking=load(E/"rankings/network_00090.json")
    between_lower_p_vectors=lower_p_between_vectors(ranking)
    fig,ax=plt.subplots(2,2,figsize=(10.2,8.1),layout="constrained")
    a=ax[0,0]; a.plot(path[:,0],path[:,1],"o-",ms=3,lw=1.4,color="#356A9A"); a.annotate("",path[5],path[4],arrowprops=dict(arrowstyle="->",lw=2,color="#7B3FA1")); a.set(title="a  Within-trajectory direction",xlabel="$z_1$",ylabel="$z_2$")
    a=ax[0,1]; a.scatter(lo[:,0],lo[:,1],s=35,color="#D2772E",label="Lower-$p$ calibration"); a.scatter(hi[:,0],hi[:,1],s=35,color="#356A9A",label="Higher-$p$ calibration"); m0,m1=lo.mean(0),hi.mean(0); a.annotate("",m0,m1,arrowprops=dict(arrowstyle="->",lw=2,color="#D2772E")); a.legend(frameon=False,fontsize=8); a.set(title="b  Between-network direction",xlabel="$z_1$",ylabel="$z_2$")
    for a,obj,title,color in ((ax[1,0],"within","c  Within-path node edit","#7B3FA1"),(ax[1,1],"between","d  Between-network lower-$p$ edit","#D2772E")):
        for i,j in edges: a.plot(pos[[i,j],0],pos[[i,j],1],color="#B7BEC7",lw=.42,zorder=0)
        a.scatter(pos[:,0],pos[:,1],s=5,color="#59636E",zorder=1)
        ids=np.array(ranking["selected"][obj]); vec=between_lower_p_vectors if obj=="between" else np.array(ranking["vectors"][obj]); scale=.75
        a.scatter(pos[ids,0],pos[ids,1],s=23,color=color,zorder=3)
        a.quiver(pos[ids,0],pos[ids,1],scale*vec[:,0],scale*vec[:,1],angles="xy",scale_units="xy",scale=1,color=color,width=.006,zorder=4)
        a.set(title=title,aspect="equal"); a.axis("off")
    for a in ax.flat:
        if a.axison: a.spines[["top","right"]].set_visible(False)
    savefig(fig,"jepa_edit_directions_and_nodes")
    source = {
        "trajectory_id": 90,
        "budget_fraction_mean_rest_length": 0.05,
        "within_latent_path_frames_0_20": path.tolist(),
        "within_arrow_frames": [4, 5],
        "calibration_compression": target,
        "lower_p_calibration_ids": cal["low_ids"],
        "lower_p_calibration_latents": lo.tolist(),
        "higher_p_calibration_ids": cal["high_ids"],
        "higher_p_calibration_latents": hi.tolist(),
        "network_node_xy": pos.tolist(),
        "network_edges_zero_based": [list(edge) for edge in edges],
        "within_selected_node_ids_zero_based": ranking["selected"]["within"],
        "within_unit_vectors": ranking["vectors"]["within"],
        "between_selected_node_ids_zero_based": ranking["selected"]["between"],
        "between_lower_p_unit_vectors": between_lower_p_vectors.tolist(),
        "display_arrow_scale": 0.75,
    }
    source_path = OUT / "jepa_edit_directions_and_nodes_source_data.json"
    source_path.write_text(json.dumps(source, separators=(",", ":")) + "\n")
    prov={"protocol":"Frozen spatial-JEPA seed 123; node_low ID 90; original four-panel layout; 5% node-edit budget",
          "panel_a":"Saved JEPA latent path, frames 0–20; arrow frames 4 to 5", "panel_b":"Five lowest- and five highest-p calibration paths interpolated at compression 1e-4",
          "panels_c_d":"Frozen selected nodes and normalized JEPA vectors on the original ID90 network; between lower-p arrows use polarity -1; arrows are display-scaled",
          "sources_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [E/"calibration.json",E/"calibration_paths.npz",E/"rankings/network_00090.json",E/"frozen_inputs/node_low_00090_000/network.lmp",Z]},
          "portable_source_data":{"path":source_path.name,"sha256":sha(source_path)}}
    (OUT/"jepa_edit_directions_and_nodes_provenance.json").write_text(json.dumps(prov,indent=2)+"\n")

def within_between():
    rows=load(E/"physical_results.json"); top=pd.DataFrame([r for r in rows if r["kind"]=="top"])
    assert len(top)==160 and top.valid.all()
    parts=[]
    for tid in range(80,120):
        ref=E/f"frozen_inputs/node_low_{tid:05d}_000/network.lmp"
        base_path=E/f"physics/node_low_{tid:05d}_000/trajectory.lammpstrj"
        base_row=next(r for r in rows if r["trajectory_id"]==tid and r["kind"]=="baseline")
        assert sha(base_path)==base_row["trajectory_sha256"]
        bx0,by0,p0=slopes(base_path,ref)
        for pol in (-1,1):
            r=top[(top.trajectory_id==tid)&(top.objective=="within")&(top.polarity==pol)].iloc[0]
            edit_path=E/"physics"/r.design_id/"trajectory.lammpstrj"
            assert sha(edit_path)==r.trajectory_sha256
            bxe,bye,pe=slopes(edit_path,ref)
            yterm=-(bye-by0)/bx0; xterm=bye*(1/bx0-1/bxe)
            if not (abs((yterm+xterm)-r.delta_p)<2e-11 and abs(pe-r.p_boundary_fit_10_50)<2e-11):
                raise AssertionError((tid,pol,(yterm+xterm)-r.delta_p,pe-r.p_boundary_fit_10_50))
            parts.append(dict(trajectory_id=tid,polarity=pol,delta_p=r.delta_p,y_response=yterm,x_compression=xterm))
    parts=pd.DataFrame(parts); colors={"within":"#356A9A","between":"#D2772E"}; fig,(a,b)=plt.subplots(1,2,figsize=(10.6,4.5),layout="constrained")
    cats=[]
    for obj,pol,label in (("within",-1,"Within\n−"),("within",1,"Within\n+"),("between",-1,"Between\nlower-$p$"),("between",1,"Between\nhigher-$p$")):
        g=top[(top.objective==obj)&(top.polarity==pol)].sort_values("trajectory_id"); cats.append((g,label,obj))
    for k,(g,label,obj) in enumerate(cats):
        v=g.delta_p.to_numpy()*1000; ids=g.trajectory_id.to_numpy(); expanded=ids>=90
        a.scatter(k+jitter(ids,20261102+k)[~expanded],v[~expanded],s=22,facecolors="none",edgecolors=colors[obj],lw=.8)
        a.scatter(k+jitter(ids,20261102+k)[expanded],v[expanded],s=22,color=colors[obj],alpha=.55)
        a.plot([k-.21,k+.21],[v.mean()]*2,color="#222831",lw=2.2)
    a.axhline(0,color="#69737D",lw=.9); a.set(xticks=range(4),xticklabels=[x[1] for x in cats],ylabel="Physical $\\Delta p$ ($\\times 10^{-3}$)",title="a  Signed physical response")
    a.legend(handles=[Line2D([],[],marker="o",ls="none",mfc="none",mec="#69737D",label="First 10 networks"),Line2D([],[],marker="o",ls="none",color="#69737D",label="Expansion 30"),Line2D([],[],color="#222831",lw=2.2,label="Group mean")],frameon=False,fontsize=7.5,loc="upper left")
    dominates=0
    for k,pol in enumerate((-1,1)):
        g=parts[parts.polarity==pol].sort_values("trajectory_id")
        dominates += int((g.y_response.abs()>g.x_compression.abs()).sum())
        for off,field,color,label in ((-.14,"y_response","#7B3FA1","y-response contribution"),(.14,"x_compression","#D2772E","x-compression contribution")):
            v=g[field].to_numpy()*1000; x=k+off+jitter(g.trajectory_id.to_numpy(),20261200+k+(off>0),.045)
            b.scatter(x,v,s=18,color=color,alpha=.32); b.plot([k+off-.105,k+off+.105],[v.mean()]*2,color=color,lw=3)
    b.axhline(0,color="#69737D",lw=.9); b.set(xticks=[0,1],xticklabels=["Within −","Within +"],ylabel="Contribution to $\\Delta p$ ($\\times 10^{-3}$)",title="b  Response decomposition")
    b.legend(handles=[Line2D([],[],marker="o",ls="none",color="#7B3FA1",label="y-response contribution"),Line2D([],[],marker="o",ls="none",color="#D2772E",label="x-compression contribution")],frameon=False,fontsize=8,loc="upper left")
    b.text(.98,.03,f"|y term| larger in {dominates}/80 edits",transform=b.transAxes,ha="right",fontsize=7.7,color="#69737D")
    for q in (a,b): q.spines[["top","right"]].set_visible(False)
    savefig(fig,"jepa_within_between_response")
    source=OUT/"jepa_within_between_response_source_data.csv"; parts.to_csv(source,index=False)
    prov={"protocol":"Frozen spatial-JEPA seed 123; node_low IDs 80–119; 5% node-edit budget; all 160 guided outcomes valid",
          "panel_a":"All frozen guided physical delta-p values; hollow IDs 80–89, filled IDs 90–119; horizontal arithmetic means",
          "panel_b":"Exact algebraic decomposition using fitted boundary-strain slopes over frames 10–50: y=-(by_edit-by_base)/bx_base; x=by_edit*(1/bx_base-1/bx_edit); terms sum to delta-p",
          "trajectory_integrity":"All 40 baseline and 80 within-edit dump SHA-256 values match physical_results.json before recomputation",
          "y_absolute_term_larger":[dominates,80],"sources_sha256":{str((E/"physical_results.json").relative_to(ROOT)):sha(E/"physical_results.json")},"derived_source_sha256":sha(source)}
    (OUT/"jepa_within_between_response_provenance.json").write_text(json.dumps(prov,indent=2)+"\n")

def ten_percent():
    rows=pd.DataFrame(load(D/"physical_results.json")); g=rows[(rows.dose==2)&(rows.kind=="top")].sort_values("delta_p"); c=rows[(rows.dose==2)&(rows.kind=="random")]
    assert len(g)==40 and g.valid.all() and len(c)==400 and c.valid.sum()==395
    stats=c[c.valid].groupby("trajectory_id").delta_p.agg(["min","max","median",lambda x:np.quantile(x,.25),lambda x:np.quantile(x,.75),"count"]); stats.columns=["min","max","median","q1","q3","count"]
    order=g.trajectory_id.to_numpy(); x=np.arange(40); fig,(a,b)=plt.subplots(1,2,figsize=(10.6,4.4),layout="constrained")
    for k,tid in enumerate(order):
        s=stats.loc[tid]; a.plot([k,k],[s["min"]*1000,s["max"]*1000],color="#AAB2BA",lw=1); a.plot([k,k],[s.q1*1000,s.q3*1000],color="#69737D",lw=4); a.scatter(k,s["median"]*1000,s=13,color="#222831"); a.scatter(k,g.iloc[k].delta_p*1000,s=22,color="#D2772E",zorder=3)
        if s["count"]<10: a.scatter(k,g.iloc[k].delta_p*1000,s=55,facecolors="none",edgecolors="#D2772E")
    a.axhline(0,color="#69737D",lw=.8); a.set(xlabel="Networks sorted by guided response",ylabel="Physical $\\Delta p$ ($\\times 10^{-3}$)",title="a  Guided edit against 10 random controls")
    complete=stats[stats["count"]==10].index; gg=g[g.trajectory_id.isin(complete)].set_index("trajectory_id").loc[complete]
    b.scatter(np.zeros(len(gg))-.08,gg.delta_p*1000,s=24,color="#D2772E",alpha=.7,label="JEPA-guided"); b.scatter(np.ones(len(complete))+.08,stats.loc[complete,"median"]*1000,s=24,color="#69737D",alpha=.7,label="Random-control median")
    b.axhline(0,color="#69737D",lw=.8); b.set(xticks=[-.08,1.08],xticklabels=["Guided","Control median"],ylabel="Physical $\\Delta p$ ($\\times 10^{-3}$)",title="b  Complete control sets (35/40)"); b.legend(frameon=False,fontsize=8)
    for q in (a,b): q.spines[["top","right"]].set_visible(False)
    savefig(fig,"story04_jepa_10percent")
    prov={"protocol":"Frozen spatial-JEPA between-network lower-p edits at nominal 10% maximum node displacement; distinct from the 5% within/between figures",
          "guided_lowered_p":[38,40],"guided_valid":[40,40],"random_controls_valid":[395,400],"complete_control_sets":[35,40],"guided_lower_than_control_median_complete":[34,35],
          "sources_sha256":{str((D/"physical_results.json").relative_to(ROOT)):sha(D/"physical_results.json")}}
    (OUT/"story04_jepa_10percent_provenance.json").write_text(json.dumps(prov,indent=2)+"\n")

def main(root, output):
    configure(root, output)
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"axes.labelsize":9,"figure.dpi":120})
    edit_directions(); within_between(); ten_percent()
    print("Built original layouts from frozen JEPA artifacts: 5% edit directions; 5% within/between response; 10% lower-p outcomes.")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.output)
