"""Freeze all 21 paired holdout models, their scaling, and the training-only SHAP backgrounds."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from scripts.icunet_pair.train import completed,path
from scripts.icunet_pair.design import PRIMARY,DETAILED,TASKS,indices,parts,names_for
from scripts.icunet_pair.protocol import CH,NAMES,require,sha,as_json
from scripts.icunet_pair.study import Population,write_tables
from scripts.icunet_pair.attribution import GROUPS,signed_units
from scripts.icunet_pair.temporal_alignment import rank_estimate
from scripts.icunet_pair.statistics import est,Bootstrap
from .inventory import parser
from . import clock_shift,paired_fit,paired_stats
from .paired import BIX
from .clock_shift import CLOCK


def predict(df,pop,task,c,folder,contract,a):
    from xgboost import XGBClassifier
    import shap
    tr,te,bg,y,transfer=indices(df,0,task)
    key=(0,task,c,"full")
    dest=path(folder,key)
    require(completed(dest,contract)["job"]==list(key),"Model receipt mismatch")
    with np.load(dest/"held.npz",allow_pickle=False) as z:
        old={k:z[k] for k in z.files}
    require(np.array_equal(te,pop.keys(task)) and np.array_equal(te,old["te"]) and
            np.array_equal(tr,old["tr"]) and np.array_equal(bg,old["bg"]) and list(old["cols"])==names_for(c),
            "Clock split or feature mismatch")
    original=paired_fit.model_data(a,"baseline",c)
    scaler=StandardScaler().fit(original[tr])
    for src,value in [("mean",scaler.mean_),("scale",scaler.scale_)]:
        require(np.allclose(value,old[src],rtol=1.e-12,atol=1.e-14),"Changed training data")
    clf=XGBClassifier(n_jobs=1,device="cpu")
    clf.load_model(dest/"model.ubj")
    clf.set_params(n_jobs=1,device="cpu")
    booster=clf.get_booster()
    cfg=json.loads(booster.save_config())["learner"]["generic_param"]
    require(cfg["device"]=="cpu" and int(cfg["nthread"])==1 and booster.num_boosted_rounds()==100,
            "Wrong device or model")
    ex=shap.TreeExplainer(clf,data=scaler.transform(original[bg]),model_output="raw",
                          feature_perturbation="interventional")
    out={}
    for tag in ["baseline",*CLOCK]:
        source=paired_fit.model_data(a,tag,c)
        require(np.array_equal(source[tr],original[tr]) and np.array_equal(source[bg],original[bg]),
                "Counterfactual contamination of training subjects")
        x=scaler.transform(source[te])
        p=clf.predict_proba(x)[:,1]
        margin=clf.predict(x,output_margin=True)
        phi=np.asarray(ex.shap_values(x,check_additivity=True),float)
        err=abs(phi.sum(1)+float(ex.expected_value)-margin).max()
        require(err<1e-4 and np.isfinite(phi).all() and np.allclose(expit(margin),p,atol=1e-6),
                "Invalid explanation")
        z=dict(te=te,y=y[te],p=p,margin=margin,phi=phi)
        if transfer is not None:
            z["px"]=clf.predict_proba(scaler.transform(source[transfer]))[:,1]
        if tag=="baseline":
            delta=max(float(abs(z[k]-old[k]).max()) for k in z)
            require(delta<1e-6,"Original model prediction changed")
        out[tag]=(z,dict(task=task,condition=c,subset=tag,model=sha(dest/"model.ubj"),
                         max_error=err,old_error=delta,device=cfg["device"]))
    return out


def within(pop,task,c,early,late):
    """Conditional potential score differences, holding background and estimated amplitude fixed."""
    p=pop.avg(early["p"])
    q=pop.avg(late["p"])
    d=pop.avg(early["phi"]-late["phi"])
    margin=pop.avg(early["margin"]-late["margin"])
    require(abs(d.sum(1)-margin).max()<2e-4,"Clock change does not sum")
    nb=len(parts(c))
    groups={"activity":GROUPS["activity"],"fp":GROUPS["fp_all"],"occ":GROUPS["occ_alpha"]}
    out=[]
    for key,select in [("all",np.ones(pop.n,bool)),("control",pop.y==0),("mdd",pop.y==1)]:
        u=p[select];v=q[select]
        b=Bootstrap(pop.y[select])
        entry=dict(task=task,condition=c,group=key,n=int(select.sum()),early=u.mean(),late=v.mean(),
                   **b.mean("probability",u-v),**b.mean("margin",margin[select]),
                   **b.mean("magnitude",abs(u-v)),n_up=int((u>v).sum()),n_down=int((u<v).sum()),
                   to_mdd=int(((u>=.5)&(v<.5)).sum()),to_control=int(((u<.5)&(v>=.5)).sum()),
                   **b.mean("first_bank",d[select,:333].sum(1)))
        for grp,mask in groups.items():
            entry.update(b.mean(grp,d[select][:,np.tile(mask,nb)].sum(1)))
        out.append(entry)
    return out


def run(args):
    df,pack,hold,v,q=clock_shift.checked(args)
    prior=json.loads((args.prior/"outputs/features/complete.json").read_text())
    ctx={"contract":{"prior_pack":prior["pack_sha"]}}
    folder,contract=paired_fit.trained(args,ctx,"baseline")
    pop=Population(df,"test")
    require(np.array_equal(hold.id,df.id[pop.all]) and len(pop.all)==212,"Identity mismatch")
    a=dict(baseline_X=pack["X"][:,BIX],baseline_occ=pack["occ"][:,BIX],baseline_oz=pack["oz"][:,:,2])
    for tag in CLOCK:
        for key in ("X","occ","oz"):
            new=a["baseline_"+key].copy()
            new[pop.all]=v[tag+"_"+key]
            require(np.array_equal(new[pop.all],v[tag+"_"+key]),"Input dtype/precision changed")
            a[tag+"_"+key]=new
    checks=[];metrics=[];shap=[];moves=[];contrasts=[];diffs=[];observed={}
    for task in TASKS:
        stats={}
        for c in DETAILED:
            estimates=predict(df,pop,task,c,folder,contract,a)
            for tag,(z,r) in estimates.items():
                row,stat,importance=paired_stats.measure(pop,z,a,tag,task,c)
                checks.append(r);metrics.append(row);stats[c,tag]=stat
                shap.append(dict(subset=tag,task=task,condition=c,**importance))
                for name in ("p","margin","phi"):
                    observed["_".join((task,c,tag,name))]=z[name]
            if task!="state":
                moves.extend(within(pop,task,c,estimates["early"][0],estimates["late"][0]))
            for left,right in (("early","late"),("early","baseline"),("late","baseline")):
                contrasts.append(dict(task=task,condition=c,left=left,right=right,
                            **paired_stats.diff(pop,stats[c,left],stats[c,right])))
            print("VERIFIED",task,c,flush=True)
        if task=="state":
            for k in ("matched","interior"):
                baseline,boot=stats["g01","baseline"][k]
                u,b=stats["ic","baseline"][k]
                for tag in ("baseline",*CLOCK):
                    x,xb=stats["g01",tag][k];z,zb=stats["ic",tag][k]
                    diffs.append(dict(subset=tag,anchor=k,ecmad=x,icu=z,
                        **rank_estimate("gap",x-z,xb-zb),
                        **rank_estimate("change",(x-z)-(baseline-u),(xb-zb)-(boot-b))))
    src=args.out/"private/clock"
    dest=args.out/"injections"
    gates=pd.read_csv(src/"gates.csv").groupby(["state","arm"],as_index=False).agg(
        n=("id","size"),groups=("groups","sum"),planned=("expected","sum"),processed=("processed","sum"),
        below=("below","sum"),retries=("retries","sum"),max_reconstruction_error=("error","max"))
    require(len(checks)==63 and gates.groups.eq(gates.planned).all() and
            (gates.processed+gates.below).eq(gates.groups*22//4).all(),"Incomplete clock assay")
    np.savez_compressed(src/"scores.npz",**observed)
    write_tables(dest,dict(metrics=metrics,changes=moves,importance=shap,checks=checks,contrasts=contrasts,
                           gaps=diffs,gates=gates,coverage=pd.read_csv(src/"coverage.csv")))
    as_json(dest/"receipt.json",dict(artifacts=q["files"],code=sha(__file__),contract=contract,
            dependencies={k:sha(m.__file__) for k,m in [("clock",clock_shift),("fit",paired_fit),("stats",paired_stats)]},
            clocks=CLOCK,individual=sha(src/"scores.npz"),frozen=21,n=pop.n,clusters=5000,
            hashes={f.name:sha(f) for f in dest.glob("*.csv")}))
    print("COMPLETE",len(metrics),len(moves))


if __name__=="__main__":
    run(parser().parse_args())
