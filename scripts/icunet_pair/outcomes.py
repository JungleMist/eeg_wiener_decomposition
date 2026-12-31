"""Paired comparisons of frozen predictions, retrained ablations and SHAP profiles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .attribution import OCC,check_order,importance,positive_prob,signed_units
from .design import ABLS,CONDITIONS,DETAILED,PRIMARY,TASKS,parts
from .protocol import ALL,BANKS,require
from .statistics import (Bootstrap,auc_matrix,est,holm,loss,paired_p,pair_score,safe_corr)
from .train import REPS,permuted_labels


def evaluate(pop,df,dest,t,x,signal,tables,run="full",set_name="standard"):
    z=pop.read(dest,df,t,x,run)
    direction=positive_prob(pop,z,t)
    metrics,cost,samples=pop.boot.metrics(direction)
    row=dict(**pop.metadata,task=t,condition=x,run=run,sample=set_name,**metrics)
    res=dict(p=direction,loss=cost,auc=metrics["auc"],samples=samples)
    if t!="state":
        transfer=pop.avg(z["px"])
        other,tc,ts=pop.boot.metrics(transfer)
        row.update(**{"cross_"+k:v for k,v in other.items()},
            **est("cross_delta_auc",other["auc"]-metrics["auc"],ts-samples),
            **pop.boot.mean("cross_delta_loss",tc-cost),
            transfer_r=safe_corr(direction,transfer))
        res.update(transfer=transfer)
    if run=="full" and set_name=="standard":
        res.update(importance(pop,t,x,z,signal,tables))
    elif run=="full":
        v,mags=signed_units(pop,z,t)
        f=v[:,np.tile(OCC,len(parts(x)))].sum(1)
        row.update(first_share=mags[:,:333].sum()/mags.sum(),occ_share=mags[:,np.tile(OCC,len(parts(x)))].sum()/mags.sum(),
                   signed_occ=f.mean() if t=="state" else f[pop.y==1].mean()-f[pop.y==0].mean())
    tables["performance"].append(row)
    return res


def compare(pop,t,left,right,lhs,rhs,basis,tables):
    """Left minus right for AUROC. Positive log loss gain favors the left condition."""
    s=pop.boot
    row=dict(**pop.metadata,task=t,method=left,comparator=right,comparison=basis,
             **s.mean("gain",rhs["loss"]-lhs["loss"]),
             **est("auc_diff",lhs["auc"]-rhs["auc"],lhs["samples"]-rhs["samples"]))
    if t=="state":
        dl,dr=(pair_score(z["p"][:,0]-z["p"][:,1]) for z in (lhs,rhs))
        row.update(s.mean("pair_diff",dl-dr))
        if "signed" in lhs and "signed" in rhs:
            row.update(s.mean("signed_diff",lhs["signed"]-rhs["signed"]))
    tables["comparisons"].append(row)


def ablations(pop,df,dest,t,c,signal,tables,out):
    mods={}
    for run in ABLS if t=="state" else ("no_post_alpha","no_fp"):
        other=evaluate(pop,df,dest,t,c,signal,tables,run)
        compare(pop,t,c,run,out[c],other,"ablation",tables)
        mods[run]=other
    if t=="state":
        for control in ("no_front_alpha","no_post_theta","no_post_beta"):
            # Positive gain means the loss after removing posterior alpha exceeds control removal.
            compare(pop,t,c,control,mods[control],mods["no_post_alpha"],"excess_post_loss",tables)


def main_effects(pop,df,dest,signal,tables):
    models={}
    for t in TASKS:
        print("PREDICTIONS",pop.split,t,flush=True)
        out={}
        for c in CONDITIONS:
            out[c]=evaluate(pop,df,dest,t,c,signal,tables)
        for c in CONDITIONS[1:]:
            compare(pop,t,c,"raw",out[c],out["raw"],"vs_raw",tables)
        for c in BANKS:
            for bank in parts(c):
                compare(pop,t,c,bank,out[c],out[bank],"joint_vs_single",tables)
        for c,d in [("g01","ic"),("g01_c","g01_s"),("ic_u","ic_r"),("g01_s","ic_u"),
                    ("g01_c","ic_u"),("g01_c","ic_r"),("g01_s","ic_r"),("zero","ic"),
                    ("zero_u","ic_u"),("zero_r","ic_r"),("g002","g01"),("g005","g01"),("g1","g01")]:
            compare(pop,t,c,d,out[c],out[d],"paired",tables)
        for c in DETAILED:
            ablations(pop,df,dest,t,c,signal,tables,out)
        for c in ("ic","g01"):
            check_order(pop,t,c,pop.read(dest,df,t,c,"swap"),out[c],tables)
        models[t]=out
    for c in CONDITIONS:
        state,ec,eo=[models[t][c] for t in TASKS]
        compare(pop,"ec_vs_eo",c,c,ec,eo,"diagnosis",tables)
        r=dict(**pop.metadata,condition=c)
        for k,u,v in [("ec_eo",ec,eo),("state_ec",state,ec),("state_eo",state,eo)]:
            a,b=u["profile"],v["profile"]
            r[k+"_rho"]=safe_corr(a,b)
            r[k+"_cosine"]=np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)
            r[k+"_overlap10"]=len(set(np.argsort(-a)[:10])&set(np.argsort(-b)[:10]))
        r["p_ec_eo"]=safe_corr(ec["p"],eo["p"])
        r["margin_ec_eo"]=safe_corr(ec["signed"],eo["signed"])
        tables["concordance"].append(r)
    return models


def primary(pop,signal,models,tables):
    rows=[]
    for c in PRIMARY:
        k=ALL.index(c)
        for name,v in [("direct_db",signal["db"][:,k]),
                       ("signed_occ",models["state"][c]["signed"])]:
            rows.append(dict(**pop.metadata,condition=c,endpoint=name,**pop.boot.mean("effect",v),
                 positive=(v>0).sum(),negative=(v<0).sum(),tied=(v==0).sum(),p=paired_p(v)))
    for row,p in zip(rows,holm([r["p"] for r in rows])):
        row.update(p_holm=p)
        tables["primary"].append(row)


def strata(pop,masks,cutoff,signal,models,tables):
    for k,use in masks.items():
        n=use.sum()
        if n<8:
            tables["strata"].append(dict(split=pop.split,subset=k,n=n,fp_cutoff=cutoff))
            continue
        b=Bootstrap(pop.y[use])
        for c in DETAILED:
            full=models["state"][c]
            p=full["p"][use]
            row=dict(split=pop.split,subset=k,condition=c,n=n,n_mdd=pop.y[use].sum(),
                     fp_cutoff=cutoff,**b.mean("signed",full["signed"][use]),
                     **b.mean("paired",pair_score(p[:,0]-p[:,1])),
                     **b.mean("loss",full["loss"][use]),
                     auc=auc_matrix(p[:,0],p[:,1]).mean())
            if c in PRIMARY:
                delta=signal["db"][use,ALL.index(c)]
                row.update(**b.mean("db",delta),oz_r=safe_corr(delta,signal["oz"][use]))
            tables["strata"].append(row)


def permutation(pop,df,dest,models,tables):
    require(pop.split=="test","Null should use held-out partition")
    null=[]
    for r in range(1,REPS+1):
        if r==1 or r%50==0:
            print("NULL",r,flush=True)
        expected=permuted_labels(df,r)[pop.all]
        for c in DETAILED:
            z=pop.read(dest,df,"state",c,f"perm{r:03d}")
            require(np.array_equal(expected,z["y"]),"Wrong permuted labels")
            p=positive_prob(pop,z,"state")
            s=signed_units(pop,z,"state")[0][:,np.tile(OCC,len(parts(c)))].sum(1)
            null.append(dict(condition=c,repetition=r,auc=auc_matrix(p[:,0],p[:,1]).mean(),
                paired=pair_score(p[:,0]-p[:,1]).mean(),signed_occ=s.mean()))
    table=pd.DataFrame(null)
    tables["null_draws"]=table
    for c,g in table.groupby("condition"):
        m=models["state"][c]
        p=m["p"]
        for k,observed in [("auc",m["auc"]),("paired",pair_score(p[:,0]-p[:,1]).mean()),
                           ("signed_occ",m["signed"].mean())]:
            v=g[k].to_numpy()
            n=(v>=observed).sum()
            tables["null_comparison"].append(dict(condition=c,metric=k,observed=observed,
                 null_mean=v.mean(),null_lo=np.quantile(v,.025),null_hi=np.quantile(v,.975),
                 ge=n,permutations=len(v),empirical_upper=(n+1)/(len(v)+1)))
