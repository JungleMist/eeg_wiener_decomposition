"""Subject-clustered contrasts for refitted and fixed paired models."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scripts.icunet_pair.protocol import require,as_json,sha,CH
from scripts.icunet_pair.design import PRIMARY,DETAILED,TASKS,parts
from scripts.icunet_pair.attribution import OCC,POST,GROUPS,positive_prob,signed_units,contrast_stats
from scripts.icunet_pair.temporal_alignment import rank_estimate
from scripts.icunet_pair.alignment import samples
from scripts.icunet_pair.statistics import est,safe_corr
from scripts.icunet_pair.study import Population,write_tables
from .inventory import parser
from .paired import DURATIONS,ARMS,checked
from . import paired_fit
from .paired_fit import trained,CONTRASTS
from . import importance


def measure(pop,z,a,arm,t,c):
    p=positive_prob(pop,z,t)
    met,loss,dist=pop.boot.metrics(p)
    target=np.tile([1,0],pop.n) if t=="state" else pop.y
    require(abs(roc_auc_score(target,p.ravel())-met["auc"])<1e-10,"AUROC verification")
    phi,m=signed_units(pop,z,t)
    n=len(parts(c))
    occ=phi[:,np.tile(OCC,n)].sum(1)
    post=phi[:,np.tile(POST,n)].sum(1)
    activity=phi[:,np.tile(GROUPS["activity"],n)].sum(1)
    act_mass=m[:,np.tile(GROUPS["activity"],n)].sum(1)
    den=m.sum(1)
    require(den.sum()>0,"No attribution")
    denboot=pop.boot.w@den
    share=act_mass.sum()/den.sum()
    bs=(pop.boot.w@act_mass)/denboot
    row=dict(**pop.metadata,subset=arm,task=t,condition=c,**met,
        **contrast_stats(pop,t,occ,"signed_occ"),**contrast_stats(pop,t,post,"signed_post"),
        **contrast_stats(pop,t,activity,"signed_activity"),**est("share_activity",share,bs),
        share_first=m[:,:333].sum()/den.sum(),share_occ=m[:,np.tile(OCC,n)].sum()/den.sum(),
        share_fp=m[:,np.tile(GROUPS["fp_all"],n)].sum()/den.sum(),mean_l1=den.mean())
    stat=dict(p=p,loss=loss,auc=met["auc"],aucs=dist,occ=occ,share=share,shares=bs,
              act=activity,margin=phi.sum(1))
    if t=="state":
        if c in PRIMARY:
            d=pop.alpha(a[arm+"_occ"][:,PRIMARY.index(c)].mean(-1))
            row.update(pop.boot.mean("db",d))
            stat["db"]=d
        for name,ref in [("matched",a[arm+"_oz"]),("interior",a["baseline_oz"][:,5:25])]:
            anchor=pop.alpha(ref.mean(-1))
            v=safe_corr(occ,anchor)
            b=samples(pop.boot.w,occ,anchor)
            row.update(rank_estimate(name+"_rho",v,b))
            row[name+"_oz"]=anchor.mean()
            stat[name]=(v,b)
            if c in PRIMARY:
                row[name+"_signal_rho"]=safe_corr(stat["db"],anchor)
    else:
        row["cross_auc"]=pop.boot.auc(pop.avg(z["px"]))[0]
    summary,_=importance.masses(m,parts(c))
    return row,stat,summary


def diff(pop,a,b):
    row={**est("delta_auc",a["auc"]-b["auc"],a["aucs"]-b["aucs"]),
         **pop.boot.mean("delta_loss",a["loss"]-b["loss"]),
         **est("delta_activity",a["share"]-b["share"],a["shares"]-b["shares"]),
         "mean_abs_dp":float(np.mean(abs(a["p"]-b["p"]))),
         "flip05":float(np.mean((a["p"]>=.5)!=(b["p"]>=.5)))}
    if "matched" in a:
        row.update(pop.boot.mean("delta_signed_occ",a["occ"]-b["occ"]))
        for k in ("matched","interior"):
            row.update(rank_estimate("delta_"+k+"_rho",a[k][0]-b[k][0],a[k][1]-b[k][1]))
    if "db" in a and "db" in b:
        row.update(pop.boot.mean("delta_db",a["db"]-b["db"]))
    return row


def same_observer(pop,index,original,perturbed):
    """How much of a frozen diagnostic margin shifts, on average?"""
    y=pop.y
    z=perturbed["margin"]-original["margin"]
    act=perturbed["act"]-original["act"]
    return dict(**contrast_stats(pop,"ec",z,"margin_gap_change"),
                **contrast_stats(pop,"ec",act,"activity_gap_change"),
                dp_mdd=float((perturbed["p"]-original["p"])[y==1].mean()),
                dp_control=float((perturbed["p"]-original["p"])[y==0].mean()))


def qualify_clocks(pop,t,clock,p):
    """Descriptive within-acquisition-support contrasts on the common clock bins."""
    z=clock[pop.keys(t)]
    # If a person straddles a bin, they are in the mixed group only.
    ans=[]
    for lo,hi in ((0,120.1),(119.6,119.75),(119.9,120.1),(120.1,121.1)):
        mask=pop.avg(((z>=lo)&(z<hi)).astype(float))==1
        y=pop.y[mask]
        auc=roc_auc_score(y,p[mask]) if np.unique(y).size==2 else np.nan
        ans.append(dict(low=lo,high=hi,mdd=y.sum(),control=len(y)-y.sum(),auc=auc))
    return ans


def run(args):
    df,a,q=checked(args)
    root=args.out/"paired"
    dest=args.out/"paired_summary"
    receipt=json.loads((root/"frozen.json").read_text())
    require(receipt["run"]==q["run"] and receipt["checks"]==sha(root/"frozen_checks.csv")
            and receipt["code"]==sha(paired_fit.__file__),"Changed fixed-model outputs")
    checkpoints=pd.read_csv(root/"frozen_checks.csv").set_index(["subset","task","condition"])
    models={k:trained(args,q,k)[0] for k in DURATIONS}
    loc=pd.read_csv(args.out/"private/recordings.csv").set_index("id").loc[df.id]
    rows=[];comparisons=[];within=[];observer=[];drift=[];global_shap=[]
    archive={}
    for split,mode in (("dev","refit"),("test","refit"),("test","frozen")):
        pop=Population(df,split)
        prefix={**pop.metadata,"mode":mode}
        results={}
        for tag in DURATIONS:
            for t in TASKS:
                for c in DETAILED:
                    if mode=="refit":
                        z=pop.read(models[tag],df,t,c)
                    else:
                        file=root/"frozen"/tag/(t+"_"+c+".npz")
                        require(sha(file)==checkpoints.loc[(tag,t,c),"sha"],"Changed frozen results")
                        with np.load(file,allow_pickle=False) as f:
                            z={k:f[k] for k in f.files}
                        require(np.array_equal(z["te"],pop.keys(t)),"Frozen row order changed")
                    row,stat,summary=measure(pop,z,a,tag,t,c)
                    global_shap.append(dict(**prefix,subset=tag,task=t,condition=c,**summary))
                    row.update(mode=mode)
                    rows.append(row)
                    results[tag,t,c]=stat
                    if t!="state":
                        within.extend(dict(**prefix,task=t,condition=c,subset=tag,**z0)
                            for z0 in qualify_clocks(pop,t,loc.jump_s.to_numpy(),stat["p"]))
                    k="_".join([split,mode,tag,t,c])
                    archive[k+"_p"]=stat["p"]
                    archive[k+"_D"]=stat["occ"]
                    if t=="state":
                        archive[k+"_anchor"]=pop.alpha(a[tag+"_oz"].mean(-1))
            print("VERIFIED",split,mode,tag,flush=True)
        for t in TASKS:
            for c in DETAILED:
                for left,right in CONTRASTS:
                    x=results[left,t,c];y=results[right,t,c]
                    comparisons.append(dict(**prefix,task=t,first=c,second=c,left=left,right=right,**diff(pop,x,y)))
                    if mode=="frozen" and right=="baseline" and t!="state":
                        observer.append(dict(**prefix,task=t,condition=c,subset=left,**same_observer(pop,t,y,x)))
            for tag in DURATIONS:
                for first,second in (("g01","ic"),("g01","raw"),("ic","raw"),("g01_c","g01_s")):
                    x=results[tag,t,first];y=results[tag,t,second]
                    comparisons.append(dict(**prefix,task=t,first=first,second=second,left=tag,right=tag,**diff(pop,x,y)))
                if tag!="baseline":
                    x=results[tag,t,"g01"];y=results[tag,t,"ic"]
                    u=results["baseline",t,"g01"];v=results["baseline",t,"ic"]
                    z=est("change_gap_auc",(x["auc"]-y["auc"])-(u["auc"]-v["auc"]),
                           (x["aucs"]-y["aucs"])-(u["aucs"]-v["aucs"]))
                    if t=="state":
                        for k in ["matched","interior"]:
                            z.update(rank_estimate("change_gap_"+k,(x[k][0]-y[k][0])-(u[k][0]-v[k][0]),
                                          (x[k][1]-y[k][1])-(u[k][1]-v[k][1])))
                    drift.append(dict(**prefix,task=t,subset=tag,**z))
    audit=pd.DataFrame(rows)
    orig=audit[(audit.split=="test")&(audit.subset=="baseline")]
    for name in ("auc","share_activity","signed_occ","loss","matched_rho"):
        r=orig.pivot(index=["task","condition"],columns="mode",values=name)
        require(np.allclose(r.frozen,r.refit,atol=1e-6,equal_nan=True),"Baseline metric disagreement "+name)
    # Propagation in microvolts while the exact same input samples were retained.
    spread=[]
    for tag,(t0,t1) in ARMS.items():
        v=a[tag+"_diff"]
        for j,c in enumerate(PRIMARY):
            for w in range(v.shape[-1]):
                values=v[:,j,w]
                spread.append(dict(arm=tag,condition=c,start=t0+w*4,end=t0+(w+1)*4,
                        median=np.median(values),p95=np.quantile(values,.95),p99=np.quantile(values,.99),
                        n=values.size,gt1=int((values>1).sum()),gt10=int((values>10).sum())))
    gates=pd.read_csv(root/"gates.csv")
    agg=gates.groupby(["arm","state","fold"],as_index=False).agg(n=("id","size"),groups=("groups","sum"),
               expected=("expected","sum"),processed=("processed","sum"),below=("below","sum"),
               retried=("retries","sum"),err=("error","max"))
    write_tables(dest,dict(metrics=audit,contrasts=comparisons,change_gaps=drift,support=within,
        fixed_decomposition=observer,propagation=spread,coverage=pd.read_csv(root/"coverage.csv"),gates=agg,
        checks=checkpoints.reset_index(),importance=global_shap))
    np.savez_compressed(root/"measured.npz",**archive)
    as_json(dest/"receipt.json",dict(features=q["inputs"],version=q["run"],code=sha(__file__),
        importance=sha(importance.__file__),fit_module=sha(paired_fit.__file__),
        reference_count=q["verified_reference"],comparison_count=len(comparisons),
        fits=231*(len(DURATIONS)-1),prior_fits=231,frozen=21,clusters=5000,
        individual=sha(root/"measured.npz"),hashes={f.name:sha(f) for f in dest.glob("*.csv")}))
    print("COMPLETE",len(rows),len(comparisons),len(drift))


if __name__=="__main__":
    run(parser().parse_args())
