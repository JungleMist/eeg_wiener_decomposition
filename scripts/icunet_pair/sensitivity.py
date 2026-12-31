"""Refit frozen primary models using only one visit per person, with nuisance-only probes."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .design import DETAILED, TASKS, indices, predictors
from .features import read_pack
from .protocol import as_json, require, sha, SEED
from .separate import check_audit
from .study import read_formats
from .train import run_job, worker_init, check_stage, digest, DATA


def first_visits(df,a):
    rows=df[~df.duplicated(["pid","state"])].copy()
    require(len(rows)==978 and rows.groupby("pid").pair.nunique().eq(1).all(),
            "First sessions not uniquely paired")
    require(rows[["age","gender"]].notna().all().all(),"Incomplete covariates in first visits")
    return rows.reset_index(drop=True),{"X":a["X"][rows.index]},rows.index.to_numpy()


def nuisance(df,fmt,folder):
    """Never entered as EEG predictors. Quantify possible label associations in acquisition."""
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score, log_loss
    demo=df[["age","gender"]].to_numpy(float)
    visit=fmt[["length","qmedian"]].to_numpy(float)
    require(np.isfinite(demo).all() and np.isfinite(visit).all(),"Non-finite nuisance measures")
    designs={"age_gender":demo,"length_quantization":visit,
             "both":np.hstack([demo,visit]),"length":visit[:,:1]}
    parts=[]
    for f in [*range(1,11),0]:
        for task in TASKS:
            tr,te,bg,y,other=indices(df,f,task)
            for kind,x in designs.items():
                scaler=StandardScaler().fit(x[tr])
                model=XGBClassifier(device="cpu",random_state=SEED,n_jobs=1)
                model.fit(scaler.transform(x[tr]),y[tr])
                cfg=json.loads(model.get_booster().save_config())["learner"]
                require(cfg["generic_param"]["device"]=="cpu","Unexpected device")
                p=model.predict_proba(scaler.transform(x[te]))[:,1]
                parts.append(pd.DataFrame(dict(index=te,y=y[te],p=p,fold=f,task=task,kind=kind,
                                               split="test" if f==0 else "dev")))
    rows=pd.concat(parts)
    rows.to_csv(folder/"metadata_predictions.csv",index=False)
    res=[]
    for (s,t,k),g in rows.groupby(["split","task","kind"]):
        res.append(dict(split=s,task=t,kind=k,rows=len(g),auc=roc_auc_score(g.y,g.p),
                        loss=log_loss(g.y,g.p)))
    pd.DataFrame(res).to_csv(folder/"metadata.csv",index=False)
    return len(parts)


def first_plan():
    return [(f,t,c,"full") for f in [*range(1,11),0] for t in TASKS for c in DETAILED]


def setup(root,df,a,pack):
    folder=root/"outputs/first"
    rows,arr,select=first_visits(df,a)
    contract=dict(**digest(pack),first=sha(__file__),subset="first-paired-visit",
                  audit=sha(root/"outputs/audit/export.json"))
    return folder,contract,rows,arr,select


def main(args):
    start=time.monotonic()
    df,a,pack=read_pack(args.root)
    _,_,stamp,_=check_audit(args.root)
    fmt=read_formats(args.root,df,stamp)
    for stage in ("dev","test"):
        check_stage(args.root/"outputs/models",stage,digest(pack))
    folder,contract,rows,arr,select=setup(args.root,df,a,pack)
    folder.mkdir(exist_ok=True)
    if (folder/"contract.json").is_file():
        require(json.loads((folder/"contract.json").read_text())==contract,"Changed first-visit contract")
    as_json(folder/"contract.json",contract)
    keys=first_plan()
    splits={(f,t):indices(rows,f,t) for f in range(11) for t in TASKS}
    DATA.update(a=arr,dest=folder,splits=splits,contract=contract)
    err=0.
    print("START first visits",len(keys),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=worker_init) as pool:
        for i,(delta,hit) in enumerate(pool.map(run_job,keys),1):
            err=max(delta,err)
            if i%30==0 or i==len(keys):
                print("First",i,len(keys),round(time.monotonic()-start,1),flush=True)
    n=nuisance(rows,fmt.iloc[select].reset_index(drop=True),folder)
    as_json(folder/"first.json",dict(fits=len(keys),metadata_fits=n,max_error=err,
            seconds=time.monotonic()-start,metadata=sha(folder/"metadata.csv"),
            predictions=sha(folder/"metadata_predictions.csv"),contract=contract))
    print("SEALED first visits and controls",len(keys),n,err,flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    with (args.root/"outputs/first.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
