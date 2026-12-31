"""Post-hoc same-subject temporal trimming and peak-only control fits on CPU."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .attribution import (OCC,POST,GROUPS,positive_prob,signed_units,contrast_stats,
                          group_contrast)
from .design import DETAILED,TASKS,PRIMARY,parts,indices
from .middle import BIX,PARTS,read_middle
from .protocol import ALL,CH,SEED,as_json,require,sha
from .statistics import Bootstrap,est
from .study import Population,write_tables
from .train import (DATA,run_job,worker_init,completed,digest,check_stage,path)

FOLDS=[*range(1,11),0]
LABELS=("all120","all80","limited120","limited80")


class Group(Population):
    def __init__(self,df,split,limited):
        self.split=split
        self.folds=tuple(range(1,11)) if split=="dev" else (0,)
        d=df[df.fold.isin(self.folds)]
        self.all=d.index.to_numpy()
        self.ec=d.index[d.state=="ec"].to_numpy()
        self.eo=d.index[d.state=="eo"].to_numpy()
        self.v=d.loc[self.ec].reset_index(drop=True)
        require(np.array_equal(df.pair[self.ec].to_numpy(),df.pair[self.eo].to_numpy()) and
                np.array_equal(self.ec+1,self.eo) and np.array_equal(self.all[::2],self.ec),
                "Lost paired state")
        self.ids,self.code=np.unique(self.v.pid,return_inverse=True)
        self.n=len(self.ids)
        self.y=self.avg(self.v.diagnosis).astype(np.int8)
        self.fold=self.avg(self.v.fold).astype(int)
        self.first=~self.v.pid.duplicated().to_numpy()
        self.boot=Bootstrap(self.y)
        self.split_ids={}
        self.metadata=dict(split=split,n=self.n,pairs=len(self.ec))
        expected={"dev":[391,293],"test":[98,71]}
        require(self.n==expected[split][int(limited)],"Changed sensitivity subset")


def fits(rows,x,folder,contract,workers):
    folder.mkdir(exist_ok=True)
    tag=contract["group"]
    splits={(f,t):indices(rows,f,t) for f in FOLDS for t in TASKS}
    keys=[(f,t,c,"full") for f in FOLDS for t in TASKS for c in DETAILED]
    if tag=="all80":
        keys.extend((f,"state",c,m) for f in FOLDS for c in DETAILED for m in ("no_post_alpha","no_fp"))
    DATA.update(dest=folder,contract=contract,splits=splits,a={"X":x})
    start=time.monotonic()
    errors=[]
    print("START",tag,len(keys),flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),
                              initializer=worker_init) as pool:
        for i,(e,cached) in enumerate(pool.map(run_job,keys),1):
            errors.append(e)
            if i%50==0 or i==len(keys):
                print(tag,i,len(keys),round(time.monotonic()-start,1),flush=True)
    for key in keys:
        r=completed(path(folder,key),contract)
        require(r and r["job"]==list(key),"Missing matched comparison")
    receipt=dict(contract=contract,fits=len(keys),max_error=max(errors),seconds=time.monotonic()-start)
    as_json(folder/"sealed.json",receipt)
    return receipt


def peak_models(df,peaks,dest):
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler
    results=[]
    frames=[]
    for f in FOLDS:
        for t in TASKS:
            tr,te,bg,y,other=indices(df,f,t)
            for name,section in PARTS.items():
                xx=peaks[:,:,section].max(-1)
                require(xx.shape==(len(df),len(CH)) and np.isfinite(xx).all(),"Peak layout")
                z=StandardScaler().fit(xx[tr])
                model=XGBClassifier(random_state=SEED,device="cpu",n_jobs=1)
                model.fit(z.transform(xx[tr]),y[tr])
                cfg=json.loads(model.get_booster().save_config())["learner"]["generic_param"]
                require(cfg["device"]=="cpu" and int(cfg["nthread"])==1,"Bad peak-model device")
                pred=model.predict_proba(z.transform(xx[te]))[:,1]
                frames.append(pd.DataFrame(dict(task=t,split="test" if f==0 else "dev",fold=f,
                        te=te,segment=name,label=y[te],p=pred)))
    predictions=pd.concat(frames)
    predictions.to_csv(dest/"peak_predictions.csv",index=False)
    for split in ("dev","test"):
        pop=Group(df,split,False)
        sub=predictions[predictions.split==split]
        for (t,segment),tab in sub.groupby(["task","segment"]):
            z=tab.sort_values("te")
            require(np.array_equal(z.te,pop.keys(t)),"Peak index changed")
            p=pop.reduce(z.p.to_numpy(dtype=float),t)
            m,_,_=pop.boot.metrics(p)
            results.append(dict(**pop.metadata,task=t,segment=segment,**m))
    return results,len(frames)


def summary(group,rows,folder,absolute,collector,personwise):
    for split in ("dev","test"):
        pop=Group(rows,split,group.startswith("limited"))
        boot=pop.boot
        for t in TASKS:
            for c in DETAILED:
                z=pop.read(folder,rows,t,c)
                p=positive_prob(pop,z,t)
                metrics,cost,samples=boot.metrics(p)
                signed,mags=signed_units(pop,z,t)
                count=len(parts(c))
                occ=signed[:,np.tile(OCC,count)].sum(1)
                post=signed[:,np.tile(POST,count)].sum(1)
                fp=signed[:,np.tile(GROUPS["fp_delta"],count)].sum(1)
                weight=mags.mean(0)
                record=dict(**pop.metadata,subset=group,task=t,condition=c,**metrics,
                     share_first=weight[:333].sum()/weight.sum(),
                     share_occ=weight[np.tile(OCC,count)].sum()/weight.sum(),
                     share_post=weight[np.tile(POST,count)].sum()/weight.sum(),
                     **contrast_stats(pop,t,occ,"signed_occ"),**contrast_stats(pop,t,post,"signed_post"),
                     **contrast_stats(pop,t,fp,"signed_fp_delta"))
                if c in PRIMARY:
                    d=pop.alpha(absolute[:,ALL.index(c)])
                    record.update(boot.mean("db",d))
                if t!="state":
                    cross=pop.avg(z["px"])
                    m,_,_=boot.metrics(cross)
                    record["cross_auc"]=m["auc"]
                if group=="all80" and t=="state":
                    for name in ("no_post_alpha","no_fp"):
                        zz=pop.read(folder,rows,t,c,name)
                        pred=positive_prob(pop,zz,t)
                        _,alt,_=boot.metrics(pred)
                        record.update(boot.mean("gain_"+name,alt-cost))
                collector.append(record)
                personwise[group,split,t,c]=dict(ids=pop.ids,y=pop.y,auc=metrics["auc"],
                                  samples=samples,cost=cost,signed=occ)


def main(args):
    started=time.monotonic()
    out=args.root/"outputs"
    df,a,central,keep,peak,rcpt=read_middle(args.root)
    for s in ("dev","test"):
        check_stage(out/"models",s,digest(rcpt["pack"]))
    dest=out/"middle"
    require(sha(dest/"amplitude.csv")==rcpt["windows"] and
            sha(dest/"central_coverage.csv")==rcpt["coverage"],"Unverified peak controls")
    receipts={}
    groups={}
    for name in LABELS:
        limited=name.startswith("limited")
        middle=name.endswith("80")
        m=keep if limited else np.ones(len(df),bool)
        rows=df[m].reset_index(drop=True)
        folder=out/"models" if name=="all120" else dest/name
        if name!="all120":
            contract=dict(**digest(rcpt["pack"]),group=name,central=rcpt["result"],module=sha(__file__))
            x=np.zeros_like(a["X"][m])
            x[:,BIX]=central[m] if middle else a["X"][m][:,BIX]
            require(all(b in PRIMARY for c in DETAILED for b in parts(c)),"Unexpected model bank")
            receipts[name]=fits(rows,x,folder,contract,args.workers)
        windows=slice(5,25) if middle else slice(None)
        groups[name]=(rows,folder,a["occ"][m][:,:,windows].mean(axis=-1))
    measures=[]
    cases={}
    for name,(rows,folder,power) in groups.items():
        summary(name,rows,folder,power,measures,cases)
    contrasts=[]
    for split in ("dev","test"):
        for mid,whole in (("all80","all120"),("limited80","limited120")):
            base=cases[mid,split,"ec","raw"]
            b=Bootstrap(base["y"])
            for task in TASKS:
                for c in DETAILED:
                    u,v=cases[mid,split,task,c],cases[whole,split,task,c]
                    require(np.array_equal(u["ids"],v["ids"]) and np.array_equal(u["y"],v["y"]),
                            "Subject order mismatch")
                    r=dict(split=split,subset=mid,task=task,condition=c,n=len(u["ids"]),
                         **est("delta_auc",u["auc"]-v["auc"],u["samples"]-v["samples"]),
                         **b.mean("delta_loss",u["cost"]-v["cost"]))
                    if task=="state":
                        r.update(b.mean("delta_signed_occ",u["signed"]-v["signed"]))
                    contrasts.append(r)
    amp,n=peak_models(df,peak,dest)
    public=out/"boundary_summary"
    write_tables(public,dict(temporal=measures,temporal_contrasts=contrasts,peak_models=amp))
    for name in ("central_coverage.csv","amplitude.csv"):
        shutil.copyfile(dest/name,public/name)
    receipt=dict(pack=rcpt["pack"],centering=rcpt,stages=receipts,peak_fits=n,
                 total=sum(v["fits"] for v in receipts.values())+n,elapsed=time.monotonic()-started,
                 hashes={p.name:sha(p) for p in public.glob("*.csv")})
    as_json(public/"boundary.json",receipt)
    print("SEALED temporal sensitivity",receipt["total"],round(receipt["elapsed"],1),flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=7)
    args=cli.parse_args()
    with (args.root/"outputs/boundary.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
