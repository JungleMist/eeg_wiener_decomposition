"""Sensitivity on an entirely retry-free train and held-out population at the primary gate."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd

from .attribution import OCC
from .design import TASKS,DETAILED,PRIMARY,parts,indices
from .features import read_pack
from .protocol import ALL,require,sha,as_json
from .quality import check_quality
from .statistics import Bootstrap,reduce_mean
from .train import DATA,worker_init,completed,check_stage,digest,path,run_job


def strict_cohort(root,df,a):
    repairs=pd.read_csv(root/"outputs/audit/waves_ridge.csv")
    seen=set(df.pid[df.id.isin(repairs.id[repairs.phase.eq(.1)])])
    keep=~df.pid.isin(seen)
    rows=df[keep].reset_index(drop=True)
    require(len(seen)==10 and rows[rows.fold==0].pid.nunique()==97 and
            rows[rows.fold!=0].pid.nunique()==382 and set(rows.pid).isdisjoint(seen),
            "Strict cohort does not match audit")
    return rows,{k:a[k][keep.to_numpy()] for k in ("X","absolute")}


def main(args):
    root=args.root
    qc=check_quality(root,True)
    all_df,a,h=read_pack(root)
    check_stage(root/"outputs/models","test",digest(h))
    df,arr=strict_cohort(root,all_df,a)
    folder=root/"outputs/strict"
    contract=dict(**digest(h),subset="no_retry_g01",script=sha(__file__),audit=qc["repair_sha"])
    splits={(0,t):indices(df,0,t) for t in TASKS}
    keys=[(0,t,c,"full") for t in TASKS for c in DETAILED]
    DATA.update(a=arr,dest=folder,splits=splits,contract=contract)
    print("REFIT strict",len(keys),len(df),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork"),
                             initializer=worker_init) as pool:
        results=list(pool.map(run_job,keys))
    test=df[df.fold.eq(0)&df.state.eq("ec")]
    ids,code=np.unique(test.pid.to_numpy(),return_inverse=True)
    y=test.drop_duplicates("pid").diagnosis.to_numpy()
    require(len(ids)==len(y)==97 and np.array_equal(ids,test.pid.unique()),"Wrong order")
    boot=Bootstrap(y)
    rows=[]
    for key in keys:
        folder2=path(folder,key)
        info=completed(folder2,contract)
        require(info["job"]==list(key),"Unverified model")
        f,t,c,_=key
        with np.load(folder2/"held.npz",allow_pickle=False) as data:
            te=data["te"]
            require(np.array_equal(te,splits[(0,t)][1]),"Wrong subject")
            prob,phi,margin=data["p"],data["phi"],data["margin"]
            require(np.max(abs(margin-phi.sum(1)-data["base"]))<1e-4,"Non-additive strict model")
        x=prob.reshape(-1,2) if t=="state" else prob
        p=reduce_mean(x,code,len(ids))
        perf,loss,samples=boot.metrics(p)
        section=phi[:,np.tile(OCC,len(parts(c)))].sum(1)
        absolute=abs(phi).reshape(len(code),2,-1).mean(1) if t=="state" else abs(phi)
        avg=reduce_mean(absolute,code,len(ids)).mean(0)
        row=dict(task=t,condition=c,training=382,test=97,test_pairs=len(test),
                 first_share=avg[:333].sum()/avg.sum(),**perf)
        if t=="state":
            delta=reduce_mean(section[::2]-section[1::2],code,len(ids))
            row.update(boot.mean("signed_occ",delta))
            if c in PRIMARY:
                z=arr["absolute"][te,ALL.index(c),-2:,2].mean(1)
                d=reduce_mean(10*np.log10(z[::2]/z[1::2]),code,len(ids))
                row.update(boot.mean("db",d))
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/"strict.csv",index=False)
    receipt=dict(contract=contract,fits=len(keys),max_error=max(r[0] for r in results),
                 table=sha(folder/"strict.csv"))
    as_json(folder/"strict.json",receipt)
    print("SEALED strict",len(keys),receipt["max_error"],flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=5)
    args=cli.parse_args()
    with (args.root/"outputs/strict.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
