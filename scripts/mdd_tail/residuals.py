"""Localize independent high amplitudes and quantify background precision in existing EDFs.

Do not treat subtraction output as artifact-free EEG. No derivative is written to data.
"""
from __future__ import annotations
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH, require, sha, as_json, order_check
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from .inventory import parser, checked_files
from .native import read, source_check, waveform, EEG
from .historical import source
from .steps import F0, FS, BOUND, library, THRESH
from .ordering import bp, down


@lru_cache(maxsize=100)
def full_response(seconds,lag):
    v = (np.arange(-seconds*F0,0)<-int(lag)).astype(float)
    response=down(bp(v,F0))
    require(response.shape==(seconds*FS,) and np.isfinite(response).all(),"Incorrect response")
    return response


def peak(x,a,b):
    lo=int(a*FS)
    u=x[:,lo:int(b*FS)]
    i,j=np.unravel_index(abs(u).argmax(),u.shape)
    high=abs(u)>THRESH
    return dict(peak_uv=u[i,j],lead=CH[i],time=(lo+j)/FS,
                at_peak=int(high[:,j].sum()),n_leads=int(high.any(1).sum()),
                n_simul=int(high.sum(0).max()),duration_ms=int(high.any(0).sum()*4))


def resolution(r):
    """Check global step empirically. Work on observed codes, without guessing hidden digits."""
    v=r.signals[:len(EEG)]
    d=r.digital[:len(EEG)].astype(np.int32)
    step=r.step[0]
    end=int((r.secs-4)*FS)
    early=v[:,10*FS:90*FS]
    du=d[r.picks,10*FS:90*FS]
    require(np.unique(r.step[:26]).size==1 and np.unique(r.location[:26]).size==1
            and np.ptp(early,axis=1).min()>0,"EEG scale changed")
    # Restrict the GCD check to actual voltage changes in the 22-lead interior.
    gcd=np.gcd.reduce(np.abs(np.diff(du,axis=1)).ravel())
    require(gcd>0,"No observed changes")
    span=np.ptp(early)/(2*32767)
    return dict(step_uv=step,step_interior_uv=span,relative_resolution=step/span,
        visible=float(gcd*step),gcd=gcd,
        global_low=int(d.min()),global_high=int(d.max()),
        earlier_rail=(abs(d[:,:end])==32767).any(),
        low_only_eof=d[:,:end].min()>d.min(),high_only_eof=d[:,:end].max()<d.max(),
        near_early_floor=float(np.median(np.std(early,axis=1))/(step/np.sqrt(12))),
        abs_rail_early=int((abs(d[:,:end])==32767).sum()),
        inside_equal=float((np.diff(du,axis=1)==0).mean()))


def inspect(row,beta):
    raw=read(row.path,state=row.state,expect=row.sha,compare=False)
    source_check(raw)
    order_check(raw.names[:26],EEG)
    require(raw.secs==row.seconds and raw.fs==FS,"Inconsistent clock")
    head=resolution(raw)
    key=dict(id=row.id,state=row.state,diagnosis=row.diagnosis,strong=row.strong)
    x=raw.x
    y=x.copy()
    model={}
    if row.strong:
        # Same short-support subtraction as the paired analysis, without fitting new coefficients.
        y[:,-BOUND*FS:]-=beta[:,None]*library()[row.lag_500-1]
        # Independent full-duration approximation tests distance from the boundary.
        z=abs(full_response(row.seconds,row.lag_500))*abs(beta).max()
        model={"max_"+str(end):float(z[:end*FS].max()) for end in (96,100,108,112,116,120)}
        model["first_gt1"]=np.where(z>1.)[0][0]/FS
        model["first_gt10"]=np.where(z>10.)[0][0]/FS
    qc=waveform(y,FS,CH)
    windows=[]
    for tag,v,a,b in [("first",x,0,4),("interior",x,0,100),("mid",x,56,60),("prior",x,108,112),
                      ("before",x,112,116),("cut",x,116,120),("end",x,raw.secs-4,raw.secs),
                      ("before_sub",y,112,116),("cut_sub",y,116,120),("end_sub",y,raw.secs-4,raw.secs)]:
        p=peak(v,a,b)
        if tag in ("before_sub","cut_sub","end_sub","interior"):
            ref={"before_sub":row.pen_after_uv,"cut_sub":row.cut_after_uv,
                 "end_sub":row.eof_after_uv,"interior":row.early_max_uv}[tag]
            require(abs(abs(p["peak_uv"])-ref)<1.e-5,"Residual validation failed")
        windows.append(dict(**key,window=tag,**p))
    return dict(**key,**head,**model,**qc),windows


def run(args):
    ensure_cpu()
    df=source(args)
    rows,_=checked_files(args)
    df["path"]=rows.path
    root=args.out/"private"
    with np.load(root/"localization.npz",allow_pickle=False) as cache:
        order_check(cache["ch"],CH)
        beta=cache["dc"]
        require(np.array_equal(cache["ids"],df.id) and beta.shape==(len(df),22)
                and np.isfinite(beta).all(),"Mispaired coefficients")
    qa=[];part=[]
    for row,b in zip(df.itertuples(),beta,strict=True):
        q,w=inspect(row,b)
        qa.append(q);part.extend(w)
    q=pd.DataFrame(qa)
    v=pd.DataFrame(part)
    out=args.out/"residuals"
    out.mkdir(exist_ok=True)
    q.to_csv(root/"precision.csv",index=False,float_format="%.12g")
    v.to_csv(root/"residual_peaks.csv",index=False,float_format="%.12g")
    counts=[];clocks=[];ranges=[]
    for s in ["ec","eo","both"]:
        u=q if s=="both" else q[q.state==s]
        a=v if s=="both" else v[v.state==s]
        for typ,w in (("all",u),("supported",u[u.strong])):
            for tag,k in a[a.id.isin(w.id)].groupby("window"):
                high=k[abs(k.peak_uv)>200]
                counts.append(dict(state=s,sample=typ,window=tag,n=len(k),
                    median=abs(k.peak_uv).median(),p95=abs(k.peak_uv).quantile(.95),
                    any200=len(high),any1000=(abs(k.peak_uv)>1000).sum(),
                    broad=(k.n_simul>=11).sum(),fp=high.lead.isin(["Fp1","Fp2"]).sum(),
                    posterior=high.lead.isin(["P3","P4","Pz","O1","O2"]).sum(),
                    seconds=high.time.median() if len(high) else None))
            ranges.append(dict(state=s,sample=typ,n=len(w),both_ends=(w.low_only_eof&w.high_only_eof).sum(),
                at_least_one=(w.low_only_eof|w.high_only_eof).sum(),min_code=(w.global_low==-32767).sum(),
                max_code=(w.global_high==32767).sum(),earlier_any=w.earlier_rail.sum(),visible=(w.gcd==1).sum(),
                step=w.step_uv.median(),interior_step=w.step_interior_uv.median(),
                ratio=w.relative_resolution.median(),ratio95=w.relative_resolution.quantile(.95),
                typical_rms_relative=w.near_early_floor.median(),
                repeats=w.inside_equal.median()))
        h=u[u.strong]
        for end in (96,100,108,112,116,120):
            x=h["max_"+str(end)]
            clocks.append(dict(state=s,n=len(h),end=end,median=x.median(),p95=x.quantile(.95),
               p99=x.quantile(.99),maximum=x.max(),gt1=(x>1).sum(),gt10=(x>10).sum(),
               gt50=(x>50).sum(),gt200=(x>200).sum()))
    write_tables(out,dict(peaks=counts,header=ranges,spread=clocks))
    as_json(out/"receipt.json",dict(n=len(q),checked=int(q.valid.sum()),total=int(q.total.sum()),code=sha(__file__),
             source=sha(root/"localization.npz"),private={p:sha(root/p) for p in ["precision.csv","residual_peaks.csv"]},
             hashes={p.name:sha(p) for p in out.glob("*.csv")}))
    print("COMPLETE",len(q),len(v),q.valid.sum())


if __name__=="__main__":
    run(parser().parse_args())
