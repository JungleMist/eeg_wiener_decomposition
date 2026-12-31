"""Evaluate increment projections and reload the frozen held-out models without fitting trees."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd

from . import features, probe_features
from .attribution import OCC,POST,GROUPS
from .design import DETAILED,PRIMARY,indices,names_for,parts,predictors
from .features import read_pack
from .protocol import CH,NAMES,as_json,order_check,require,sha
from .probe_signals import PROBES
from .quality import check_quality
from .statistics import Bootstrap
from .study import write_tables
from .train import path,digest,check_stage


def reload_model(folder,df,pack,c,task,probe=None,select=None):
    import shap
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler
    sub=path(folder,(0,task,c,"full"))
    with np.load(sub/"held.npz",allow_pickle=False) as data:
        old={k:data[k] for k in data.files}
    tr,te,bg,y,other=indices(df,0,task)
    require(np.array_equal(old["tr"],tr) and np.array_equal(old["te"],te) and
            np.array_equal(old["bg"],bg) and np.array_equal(old["cols"],names_for(c)),
            "Unexpected feature or visit order in frozen model")
    base=predictors(pack,c)
    scaler=StandardScaler().fit(base[tr])
    require(np.allclose(scaler.mean_,old["mean"],rtol=1e-12) and
            np.allclose(scaler.scale_,old["scale"],rtol=1e-12),"Scaling drift")
    model=XGBClassifier(n_jobs=1,device="cpu")
    model.load_model(sub/"model.ubj")
    model.set_params(n_jobs=1,device="cpu")
    prep=json.loads(model.get_booster().save_config())["learner"]["generic_param"]
    require(prep["device"]=="cpu" and int(prep["nthread"])==1,"Model reload must be CPU")
    bg_data=scaler.transform(base[bg])
    te_data=scaler.transform(base[te])
    explainer=shap.TreeExplainer(model,data=bg_data,model_output="raw",
                                 feature_perturbation="interventional")
    def predict(x):
        prob=model.predict_proba(x)[:,1]
        margin=model.predict(x,output_margin=True)
        phi=np.asarray(explainer.shap_values(x,check_additivity=True),float)
        err=np.max(np.abs(phi.sum(1)+float(explainer.expected_value)-margin))
        require(err<1e-4 and phi.shape==x.shape and np.isfinite(phi).all(),"Counterfactual SHAP failure")
        return prob,margin,phi,float(err)
    p,m,v,err=predict(te_data)
    compare=[np.max(abs(a-old[k])) for a,k in [(p,"p"),(m,"margin"),(v,"phi")]]
    require(max(compare)<1e-6,"Frozen holdout reproduction failed")
    report=dict(condition=c,task=task,device=prep["device"],max_prob=float(compare[0]),
           max_margin=float(compare[1]),max_phi=float(compare[2]),base_additivity=err,
           increment_additivity=0.)
    if probe is None:
        return report,None
    require(task=="state","Only perturb state classifier")
    x=np.concatenate([probe[:,PRIMARY.index(b)] for b in parts(c)],axis=1)
    ix=np.searchsorted(te,select)
    require(np.array_equal(te[ix],select) and (df.state.loc[select]=="eo").all(),
            "Incorrect anchor visits")
    q,r,w,e2=predict(scaler.transform(x))
    report["increment_additivity"]=e2
    dv=w-np.repeat(v[ix],8,axis=0)
    res={"delta_logit":r-np.repeat(m[ix],8),"delta_probability":q-np.repeat(p[ix],8),
         "delta_occ":dv[:,np.tile(OCC,len(parts(c)))].sum(1),
         "delta_post":dv[:,np.tile(POST,len(parts(c)))].sum(1),
         "delta_fp":dv[:,np.tile(GROUPS["fp_all"],len(parts(c)))].sum(1),
         "delta_fp_delta":dv[:,np.tile(GROUPS["fp_delta"],len(parts(c)))].sum(1)}
    require(np.max(abs(dv.sum(1)-res["delta_logit"]))<2e-4,"Perturbation contrast not additive")
    return report,res


def describe(pop,signal,kind,values,summary,contrasts):
    z={k:v.reshape(pop.n,4,2).mean(axis=2) for k,v in values.items()}
    for j,p in enumerate(PROBES):
        item=dict(n=pop.n,condition=signal,probe=p)
        for k,v in z.items():
            item.update(pop.mean(k,v[:,j]))
            item[k+"_median"]=np.median(v[:,j])
            item[k+"_positive"]=(v[:,j]>0).mean()
        summary.append(item)
    for left,right in [(0,1),(0,2),(0,3)]:
        r=dict(n=pop.n,condition=signal,kind=kind,left=PROBES[left],right=PROBES[right])
        for k,v in z.items():
            r.update(pop.mean(k,v[:,left]-v[:,right]))
        contrasts.append(r)


def run(args):
    start=time.monotonic()
    root=args.root
    check_quality(root,True)
    df,a,h=read_pack(root)
    folder=root/"outputs/models"
    check_stage(folder,"test",digest(h))
    recs,info,d,stamp,w,names=probe_features.checked(root)
    sub=root/"outputs/probes"
    r=json.loads((sub/"features.json").read_text())
    require(r["stamp"]==stamp and r["sha"]==sha(sub/"features.npz") and
            r["source"]==sha(probe_features.__file__) and r["extractor"]==sha(features.__file__) and
            r["waves"]==sha(sub/"waves.json"),"Increment cache changed")
    with np.load(sub/"features.npz",allow_pickle=False) as f:
        order_check(f["channels"])
        require(tuple(f["banks"])==PRIMARY and np.array_equal(f["files"],names)
                and tuple(f["names"])==NAMES and list(f["ids"])==[rec["id"] for rec in recs],
                "Unexpected increment order")
        x,rr=f["X"],f["response"]
    require(x.shape==(784,5,333) and np.isfinite(x).all() and rr.shape==(784,5,3) and
            np.isfinite(rr).all(),"Corrupt increments")
    select=df.set_index("id").index.get_indexer([rec["id"] for rec in recs])
    require((select>=0).all() and (df.fold[select]==0).all(),"Wrong holdout")
    boot=Bootstrap(df.diagnosis[select])
    checks,project,perturbed,contrasts,between=[],[],[],[],[]
    changed={}
    for j,c in enumerate(PRIMARY):
        describe(boot,c,"signal",{k:rr[:,j,i] for i,k in enumerate(["gain","orthogonal","spread"])},
                 project,contrasts)
    for task in ["state","ec","eo"]:
        for c in DETAILED:
            data=x if task=="state" else None
            check,delta=reload_model(folder,df,a,c,task,data,select)
            checks.append(check)
            if data is not None:
                describe(boot,c,"model",delta,perturbed,contrasts)
                changed[c]=delta
            print("VERIFIED",task,c,check["max_phi"],check["increment_additivity"],flush=True)
    for left,right in [("ic_u","ic_r"),("g01_s","g01_c"),("g01_s","ic_u"),
                       ("g01_c","ic_u"),("g01","ic"),("g01","raw"),("ic","raw")]:
        for j,p in enumerate(PROBES):
            row=dict(n=boot.n,probe=p,left=left,right=right)
            if left in PRIMARY and right in PRIMARY:
                g=rr[:,PRIMARY.index(left),0]-rr[:,PRIMARY.index(right),0]
                row.update(boot.mean("gain",g.reshape(98,4,2).mean(2)[:,j]))
            for name in ["delta_logit","delta_occ","delta_fp"]:
                diff=changed[left][name]-changed[right][name]
                row.update(boot.mean(name,diff.reshape(98,4,2).mean(2)[:,j]))
            between.append(row)
    np.savez_compressed(sub/"subject_delta.npz",**{b+"_"+k:z for b,v in changed.items() for k,z in v.items()})
    outputs=root/"outputs/probe_summary"
    with np.load(sub/"waves_coverage.npz",allow_pickle=False) as a:
        kinds=a["types"].reshape(98,4,2,5,22,30)
        coverage=[]
        for i,p in enumerate(PROBES):
            for j,c in enumerate(PRIMARY):
                t=kinds[:,i,:,j]
                coverage.append(dict(probe=p,condition=c,n=98,records=196,windows=196*30,
                    nonflat=(t==0).sum(),expected=t.size,zero=(t==1).sum(),constant=(t==2).sum(),
                    worst_window=(t==0).sum(2).min(),all_flat=(t>0).all((2,3)).sum(),
                    **dict(zip(CH,(t==0).sum((0,1,3))))))
    write_tables(outputs,dict(probe_signal=project,probe_model=perturbed,probe_contrasts=contrasts,
                              probe_between=between,probe_reload=checks,probe_coverage=coverage))
    receipt=dict(n=98,base=h,analysis=sha(__file__),pack=r,quality={k:v for k,v in w.items() if k!="files"},
                 elapsed=time.monotonic()-start,
                 hashes={p.name:sha(p) for p in outputs.glob("*.csv")})
    as_json(outputs/"probe_receipt.json",receipt)
    print("SEALED incremental controls",len(checks),round(receipt["elapsed"],1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    run(cli.parse_args())
