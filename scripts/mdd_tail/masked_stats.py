"""Fold checks, nested window aggregation and frozen-grid contrasts for the masked study."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.icunet_pair.protocol import CH,NAMES,as_json,sha,order_check,require
from scripts.icunet_pair.study import write_tables
from scripts.icunet_pair.statistics import est
from . import masked, masked_fit as fit, cohort, importance, conditional

DELTA=[("archived","float"),("archived","early"),("archived","middle"),("float","early"),
       ("archived","raw"),("float","raw"),("early","raw")]
FROZEN=[("coarse","fine"),("middle","fine"),("coarse","middle"),("archived","float"),
        ("archived","early"),("archived","centered")]


def clinical(pop):
    return dict(state="ec",split=pop.split,n=pop.n,control=int(sum(pop.y==0)),mdd=int(sum(pop.y==1)))


def load_rows(path,profile,tag,sig,d,index,v,w,y):
    """Accumulate each fold's per-recording scores before averaging across sessions."""
    out={}
    for f in range(1,6):
        key=(profile,f,tag)
        fit.verify(path,key,sig)
        tr,te=v[f]
        ix=index[te]
        count=np.bincount(ix,minlength=len(d))
        with np.load(fit.directory(path,key)/"outputs.npz",allow_pickle=False) as a:
            order_check(a["ch"]);order_check(a["names"],NAMES)
            require(np.array_equal(te,a["te"]) and np.array_equal(tr,a["tr"]) and
                    np.array_equal(fit.fold_weights(w,tr),a["training_weights"]) and
                    np.isclose(a["training_weights"].mean(),1.) and np.array_equal(y[te],a["y"]),
                    "Lost masked model inputs")
            for arm in (fit.EXPOSE if tag=="archived" else (tag,)):
                if arm not in out:
                    out[arm]=dict(count=np.zeros(len(d)),p=np.zeros(len(d)),
                      signed=np.zeros((len(d),333)),mass=np.zeros((len(d),333)),logit=np.zeros(len(d)))
                z=out[arm]
                p=a[arm+"_p"].astype(float);margin=a[arm+"_margin"].astype(float)
                phi=a[arm+"_phi"].astype(float);base=float(a[arm+"_base"])
                require(phi.shape==(len(ix),len(NAMES)) and np.max(abs(phi.sum(1)+base-margin))<1e-4
                        and np.allclose(expit(margin),p,atol=1.e-6),"SHAP verification failed")
                z["count"]+=count
                for k,x in (("p",p),("logit",margin),("signed",phi),("mass",abs(phi))):
                    np.add.at(z[k],ix,x)
    return out


def summarize(d,index,waves,profile,path,sig,v,w,y):
    n=waves["usable"].sum(1)
    target=np.where(d.cv.to_numpy()==0,5,1)*n
    src=d.copy();src["fold"]=src.cv
    rows=[];details=[];checks=[];comparisons=[];perturb=[];scores={}
    # The mask study has no 116-120 s peak. Keep timing for stratification only.
    pops=[cohort.Cohort(src.drop(columns=["jump_s"]),"ec",t) for t in ("dev","test")]
    people={p.split:conditional.table(src.loc[p.index]) for p in pops}
    obj={}
    for tag in fit.TRAIN:
        groups=load_rows(path,profile,tag,sig,d,index,v,w,y)
        for arm,g in groups.items():
            require(np.array_equal(g["count"],target),"Incomplete ensemble")
            for pop in pops:
                p=pop.avg(g["p"][pop.index]/target[pop.index])
                h=pop.avg(g["signed"][pop.index]/target[pop.index,None])
                mass=pop.avg(g["mass"][pop.index]/target[pop.index,None])
                margin=pop.avg(g["logit"][pop.index]/target[pop.index])
                t=pop.empirical(p)
                key=pop.split,tag,arm
                obj[key]=(*t,p,h,margin)
                prefix=dict(**clinical(pop),profile=profile,trained=tag,observed=arm)
                scores["_".join([profile,*key])]=p
                u=people[pop.split]
                require(np.array_equal(u.index,pop.ids),"Missing control subject")
                # The matched subsets have their own denominators. Keep them
                # separate from the complete population in the score table.
                keys = {k:prefix[k] for k in ("state","split","profile","trained","observed")}
                valid,pairs=conditional.diagnosis(u,p,keys)
                require(abs(valid["actual"]-t[0]["auc"])<1.e-10 and valid["n"]==pop.n
                        and valid["mdd"]==prefix["mdd"]
                        and valid["early"]+valid["late"]==prefix["control"],"Direct comparison drift")
                valid["control"]=prefix["control"]
                rows.append({**valid,**t[0]})
                checks.extend(pairs)
                block,_=importance.masses(mass,[arm])
                details.append({**prefix,**block})
    for pop in pops:
        info=dict(profile=profile,**clinical(pop))
        for mode,items in (("refit",DELTA),("fixed",FROZEN)):
            for left,right in items:
                training=lambda k:"archived" if mode=="fixed" else k
                a,b=[obj[pop.split,training(k),k] for k in (left,right)]
                meta=dict(**info,mode=mode,left=left,right=right)
                dp=a[3]-b[3]
                comparisons.append(dict(**meta,**cohort.diff(a[:4],b[:4]),
                   **pop.boot.mean("delta_p",dp),up=int((dp>0).sum()),down=int((dp<0).sum()),
                   flip_up=int(((a[3]>=.5)&(b[3]<.5)).sum()),
                   flip_down=int(((a[3]<.5)&(b[3]>=.5)).sum()),
                   dp_mdd=dp[pop.y==1].mean(),dp_control=dp[pop.y==0].mean()))
                if mode=="fixed":
                    change=a[4]-b[4];delta=a[5]-b[5]
                    require(np.max(abs(change.sum(1)-delta))<2.e-4,"Fixed SHAP sum error")
                    r=dict(**meta,**pop.boot.mean("logit",delta))
                    for name,mask in importance.MASKS.items():
                        r.update(pop.boot.mean(name,change[:,mask].sum(1)))
                    perturb.append(r)
    return dict(metrics=rows,importance=details,matched=checks,contrasts=comparisons,shifts=perturb),scores


def waves(d,u):
    rows=[];exposure=[]
    for group,g in d.groupby([d.cv.eq(0),d.diagnosis,d.jump_s<120.1]):
        test,y,early=group
        idx=g.index
        valid=u["usable"][idx]
        primary=dict(split="test" if test else "dev",label=int(y),early=bool(early),
                     participants=g.pid.nunique(),visits=len(g),previous=int(u["legacy"][idx].sum()),
                     now=int(u["recalculated"][idx].sum()),used=int(valid.sum()),
                     c_step=float(np.median(u["spacing"][idx,1])),
                     c_inner=float(np.median(u["spacing"][idx,2])))
        for j,arm in enumerate(masked.NATIVE):
            rms=u["rms"][idx,j][valid]
            z=dict(**primary,arm=arm,median_rms=float(np.median(rms)))
            if j>=4:
                residual=u["residual"][idx,j-4][valid]
                reference=u["rms"][idx,2][valid]
                z.update(error_rms=np.median(residual),relative_rms=np.median(residual/reference))
            rows.append(z)
        for i,tag in enumerate(["centered",*masked.LEVELS]):
            exposure.append(dict(**primary,arm=tag,over16=int(u["wide"][idx,i].sum())))
    return dict(signal=rows,precision=exposure)


def run(args):
    d,u,q,coverage=masked.checked(args)
    path=args.out/"masked/models"
    subject=args.out/"masked/scores.npz"
    out=args.out/"controls"
    sig=fit.contract(q)
    model=json.loads((path/"sealed.json").read_text())
    require(model["contract"]==sig and [fit.verify(path,k,sig) for k in fit.RUNS]==model["checks"],
            "Missing model checks")
    v,i,w,y=fit.build(d,u)
    tables=defaultdict(list);scores={}
    for profile in fit.SETTINGS:
        t,m=summarize(d,i,u,profile,path,sig,v,w,y)
        for k,z in t.items():
            tables[k].extend(z)
        scores.update(m)
        print("VERIFIED",profile,len(m),flush=True)
    checks=[dict(profile=c["key"][0],fold=c["key"][1],arm=c["key"][2],rounds=c["rounds"],
        threads=c["threads"],err=c["err"],device=c["device"],rows=c["n_train"],test=c["n_eval"],
        model=c["hashes"]["model.ubj"],scores=c["hashes"]["outputs.npz"]) for c in model["checks"]]
    diag=u["diag"]
    np.savez_compressed(subject,**scores)
    write_tables(out,{**tables,**waves(d,u), "coverage":coverage, "checks":checks})
    as_json(out/"receipt.json",dict(computation=sha(__file__),fit=sha(fit.__file__),source=q["sig"],
        predictor_profile=masked.PRED,code=sha(masked.__file__),check=sha(conditional.__file__),
        models=len(checks),trials=len(scores),anchors=masked.LEVELS,values=sha(subject),
        raw_mask_count=int(u["legacy"].sum()),early_mask_count=int(u["recalculated"].sum()),
        matched=int(u["usable"].sum()),recordings=len(d),participants=d.pid.nunique(),
        min_windows=int(u["usable"].sum(1).min()),groups=8*4*len(d),candidates=int(diag[:,0].size),
        below=int((diag[:,0]==1).sum()),unresolved=0,maximum_adc_error=float(u["error"].max()),
        gates=int(u["masks"][:,0,2].sum()),max_additivity=max(k["err"] for k in checks),clusters=5000,
        hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("SEALED",len(scores),int(u["usable"].sum()),len(checks))


if __name__=="__main__":
    run(masked.cli().parse_args())
