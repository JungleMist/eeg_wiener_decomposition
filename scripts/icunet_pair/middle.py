"""Matched central 80-second signals and boundary controls, a post-hoc sensitivity experiment."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .design import PRIMARY
from .protocol import CH,ALL,NAMES,STEP,as_json,sha,require,order_check,group_check
from .features import profile
from .periods import read_corrected
from .source import load_eeg
from .separate import check_audit,load_checked

BIX=[ALL.index(b) for b in PRIMARY]
BORDER=5
PARTS={"first":slice(0,1),"last":slice(-1,None),"middle":slice(5,25)}


def one(item):
    root,digest,info,rec,h=item
    inp=root/"outputs/waves"/(rec["id"]+".npz")
    require(sha(inp)==h,"Changed wave "+rec["id"])
    group_check()
    z,_,_=load_checked(inp,rec,digest,info)
    order_check(z["ch"])
    raw,names,idx,n=load_eeg(rec)
    order_check([names[j].lower() for j in idx[:22]],[ch.lower() for ch in CH])
    original=raw[:22].reshape(22,30,-1)
    require(np.isfinite(original).all() and (np.ptp(original,axis=2)>0).all(),"Source failure")
    peak_before=np.abs(original).max((0,2))
    wave=z["signals"][BIX]
    peaks=np.abs(wave[0]).reshape(22,30,STEP).max(-1)
    section=wave[:,:,BORDER*STEP:-BORDER*STEP]
    require(section.shape==(5,22,10000) and np.isfinite(section).all(),"Incorrect middle layout")
    flat=(np.ptp(section.reshape(5,22,20,STEP),axis=-1)==0)
    require(not flat.any(),"Unexpected zero window in central 80 seconds")
    feat=np.stack([profile(x) for x in section])
    require(np.allclose(feat[:,5:198:9],np.var(section.astype(float),-1),rtol=2e-5,atol=1e-25),
            "Activity mismatch in middle window")
    return feat,peak_before,peaks,flat


def summarize(df,old,peak,flat):
    z=peak.max(1)
    rows=[]
    for (s,y),sub in df.groupby(["state","diagnosis"]):
        ix=sub.index.to_numpy()
        for source,table in (("edf",old),("processed",z)):
            for k in range(30):
                v=table[ix,k]
                rows.append(dict(state=s,group=y,source=source,window=k+1,
                        start_sec=4*k,n=len(ix),over200=(v>200).sum(),rate=(v>200).mean(),
                        median_uv=np.median(v),p95_uv=np.quantile(v,.95),max_uv=np.max(v)))
    coverage=[]
    for (s,f),sub in df.groupby(["state","fold"]):
        ix=sub.index.to_numpy()
        for j,b in enumerate(PRIMARY):
            use=~flat[ix,j]
            coverage.append(dict(state=s,fold=f,condition=b,n_people=sub.pid.nunique(),
                n_records=len(ix),windows=len(ix)*20,actual=22,expected=use.size,nonflat=use.sum(),
                worst=use.sum(1).min(),fully_flat=(~use.any((1,2))).sum(),
                **dict(zip(CH,use.sum((0,2))))))
    return pd.DataFrame(rows),pd.DataFrame(coverage)


def read_middle(root):
    df,a,h=read_corrected(root)
    d=root/"outputs/middle"
    rcpt=json.loads((d/"receipt.json").read_text())
    require(rcpt["source"]==sha(__file__) and rcpt["pack"]==h
            and rcpt["result"]==sha(d/"center.npz"),"Unverified middle features")
    with np.load(d/"center.npz",allow_pickle=False) as z:
        order_check(z["ch"])
        require(np.array_equal(df.id,z["ids"]) and tuple(z["names"])==NAMES and
                tuple(z["banks"])==PRIMARY and not z["flat"].any(),"Wrong central montage")
        x,peak=z["X"],z["peaks"]
    require(x.shape==(len(df),5,333) and np.isfinite(x).all() and np.isfinite(peak).all()
            and np.array_equal(peak.max(1)<=200,a["keep"]),"Corrupt middle features")
    keep=pd.Series(a["keep"][:,5:25].all(1)).groupby(df.pair).transform("all").to_numpy()
    require(keep.sum()==790 and df.pid[keep&(df.fold==0)].nunique()==71 and
            df.pid[keep&(df.fold!=0)].nunique()==293,"Unexpected central pair eligibility")
    return df,a,x,keep,peak,rcpt


def run(args):
    t=time.monotonic()
    root=args.root
    df,info,digest,obj=check_audit(root)
    out=root/"outputs"
    w=json.loads((out/"audit/waves.json").read_text())
    v,a,h=read_corrected(root)
    require(np.array_equal(v.id,df.id) and w["digest"]==digest and
            json.loads((out/"quality/quality.json").read_text())["pack_sha"]==h,"Bad frozen material")
    d=out/"middle"
    d.mkdir(exist_ok=True)
    items=[(root,digest,info,rec,w["files"][rec["id"]]) for rec in df.to_dict("records")]
    rows=[]
    print("START 20-100 s",len(df),args.workers,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as p:
        for i,row in enumerate(p.map(one,items,chunksize=2),1):
            rows.append(row)
            if i==1 or i%50==0 or i==len(items):
                print("CENTRAL",i,len(items),round(time.monotonic()-t,1),flush=True)
    x,old,peak,flat=[np.stack(a) for a in zip(*rows)]
    require(np.array_equal(peak.max(1)<=200,a["keep"]),"Clipping mask changed")
    windows,cov=summarize(df,old,peak,flat)
    windows.to_csv(d/"amplitude.csv",index=False)
    cov.to_csv(d/"central_coverage.csv",index=False)
    np.savez(d/"center.tmp.npz",X=x,peaks=peak,old=old,flat=flat,ch=CH,names=NAMES,
             banks=PRIMARY,ids=df.id.to_numpy(str))
    (d/"center.tmp.npz").replace(d/"center.npz")
    as_json(d/"receipt.json",dict(source=sha(__file__),wave=digest,result=sha(d/"center.npz"),
            pack=h,seconds=time.monotonic()-t,nonflat=int((~flat).sum()),total=flat.size,
            windows=sha(d/"amplitude.csv"),coverage=sha(d/"central_coverage.csv")))
    read_middle(root)
    print("SEALED central",x.shape,flat.size,flush=True)


if __name__=="__main__":
    import fcntl
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=5)
    args=cli.parse_args()
    with (args.root/"outputs/middle.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
