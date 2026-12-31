"""Does a 250 Hz reset explain the independently timed edge if allowed to move?

Do not select a new clock for the primary 500 Hz model. For alternative
hypotheses, give a local search on the four test leads, an optimistic test.
No group labels are used and the original signal files remain unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.icunet_pair.protocol import CH, as_json, group_check, map_channels, order_check, require, sha
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from . import ordering
from .auxiliary import down
from .inventory import parser
from .native import EEG, read, source_check
from .steps import FS, F0, LOCK

SHIFT=12  # at 500 Hz, so 24 ms
TEST=ordering.AUDIT
N=ordering.N


def choices(seconds,lags):
    """Retain the original length and padding for filtering and FFT."""
    lags=np.array(sorted(set(int(k) for k in lags)),dtype=int)
    require(F0==2*FS and min(lags)>=1 and max(lags)<=F0 and seconds in (120,121),
            "Time base mismatch")
    ticks=np.array(sorted({j for k in lags for j in range(max(1,k-SHIFT),min(F0,k+SHIFT)+1)}))
    samples=np.unique(np.r_[ticks//2,(ticks+1)//2])
    b=[samples[i:i+16] for i in range(0,len(samples),16)]
    filtered=[ordering.bp((np.arange(-seconds*FS,0)[None,:]<-z[:,None]).astype(float), FS)
              [:,-N:].copy() for z in b]
    y=np.vstack(filtered)
    # For virtual half ticks, allow the 250 Hz model a half-height step
    # sample as well as exact full steps. The linear filtering gives the
    # same result as half the sum of the two adjacent step responses.
    k1=np.searchsorted(samples,ticks//2)
    k2=np.searchsorted(samples,(ticks+1)//2)
    interp=(y[k1]+y[k2])*.5
    out=[]; reversed_order=[]
    for i in range(0,len(ticks),16):
        z=ticks[i:i+16,None]
        raw=(np.arange(-seconds*F0,0)[None,:] < -z).astype(float)
        out.append(down(ordering.bp(raw,F0))[:,-N:].copy())
        reversed_order.append(ordering.bp(down(raw),FS)[:,-N:].copy())
    fast=np.vstack(out)
    reverse=np.vstack(reversed_order)
    hard=(np.arange(-N,0)[None,:]*2 < -ticks[:,None]).astype(float)
    require(all(x.shape==(len(ticks),N) and np.isfinite(x).all() for x in (fast,interp,hard,reverse))
            and np.all(np.ptp(fast,axis=-1)>0) and np.all(np.ptp(interp,axis=-1)>0),
            "Invalid bank of timing alternatives")
    return ticks,fast,interp,hard,reverse


def scores(y,x,lag):
    """Fit a separate linear scale per electrode. The clock is common."""
    require(y.shape==(4,N) and x.shape[1]==N and np.isfinite(y).all()
            and (np.ptp(y,axis=-1)>0).all(), "Control sensor absent")
    end=N-int(lag)//2
    center=slice(end-LOCK-1,min(end+LOCK,N))
    dy=np.diff(y[:,center],axis=-1)
    dx=np.diff(x[:,center],axis=-1)
    xy=dx@dy.T
    xx=(dx*dx).sum(axis=1,keepdims=True)
    gain=np.divide(xy,xx,out=np.zeros_like(xy),where=xx>0)
    resid=dy[None,:,:]-dx[:,None,:]*gain[:,:,None]
    denom=np.sum(dy**2)
    require(denom>0,"No detectable central difference")
    q=1.-np.sum(resid**2,axis=(1,2))/denom
    t=np.abs(np.arange(-N,0)*2+lag)
    flank=(t>20)&(t<=50)  # (40,100] ms
    delta=y[None,:,flank]-x[:,None,flank]*gain[:,:,None]
    # Indexing by a boolean after a newaxis can reorder dimensions.
    require(delta.shape==(len(x),4,flank.sum()), "Flank shape drift")
    return q,np.sqrt(np.mean(delta**2,axis=(1,2)))


def free_pair(y,steps,lag):
    """Upper bound on core Q for any interpolation of two consecutive 250 Hz steps.

    This generous challenger even lets the four channels use different,
    possibly signed weights. Its output is not an estimate of a physical time.
    """
    require(steps.shape[0]>=2 and steps.shape[1]==N and y.shape==(4,N)
            and np.isfinite(steps).all(), "Invalid step span")
    end=N-int(lag)//2
    center=slice(end-LOCK-1,min(end+LOCK,N))
    measured=np.diff(y[:,center],axis=1)
    span=np.stack([steps[:-1],steps[1:]],axis=1)
    terms=np.diff(span[:,:,center],axis=2)
    coefficients=measured@np.linalg.pinv(terms,rcond=1.e-12)
    error=measured-coefficients@terms
    q=1.-np.sum(error**2,axis=(1,2))/np.sum(measured**2)
    t=np.abs(np.arange(-N,0)*2+lag)
    flank=(t>20)&(t<=50)
    delta=y[:,flank]-coefficients@span[:,:,flank]
    return q,np.sqrt(np.mean(delta**2,axis=(1,2)))


def evaluate(y,bank,k):
    lags,fast,interp,hard,reverse=bank
    near=abs(lags-k)<=SHIFT
    even=near&(lags%2==0)
    variants=[("blind_500",fast,lags==k),
              ("even_500",fast,even),
              ("direct_250",hard,even),
              ("iir_250",interp,even),
              ("fft_iir250",reverse,near),
              ("iir_250_half",interp,near)]
    out=[]
    for method,x,sel in variants:
        require(sel.any(),"Empty timing grid")
        q,rms=scores(y,x[sel],k)
        win=int(q.argmax())
        out.append(dict(method=method,peak_q=q[win],shift_ms=int((k-lags[sel][win])*2),
                        flank_uv=rms[win],best_flank_uv=rms.min(),choices=int(sel.sum())))
    q,rms=free_pair(y,interp[even],k)
    peak=int(q.argmax())
    require(q[peak]+1.e-8 >= out[3]["peak_q"],"Expanded model failed to include simple response")
    out.append(dict(method="two_taps_250",peak_q=q[peak],shift_ms=np.nan,
                    flank_uv=rms[peak],best_flank_uv=rms.min(),choices=len(q)))
    return out


def match_support(eeg,bdf):
    """Count identical absolute times at the same duration, allowing all files or one per person."""
    hist=[];summary=[]
    for sample,t,s in (("records",eeg,bdf),("first_available",eeg.drop_duplicates(["state","pid"]),
                                         bdf.drop_duplicates("pid"))):
        for state,part in t.groupby("state"):
            c=part.groupby(["seconds","lag_500"]).size()
            ref=s.groupby(["seconds","plateau"]).size()
            total=0
            for (seconds,k),n in c.items():
                m=ref.get((seconds,k),0)
                total+=n*(m>0)
                hist.append(dict(sample=sample,state=state,seconds=seconds,lag=k,target=n,
                                 time_s=seconds-k/F0,bdf=m))
            summary.append(dict(sample=sample,state=state,target=len(part),people=part.pid.nunique(),
                bdf=len(s),at_same_tick=total,proportion=total/len(part)))
    return hist,summary


def run(args):
    ensure_cpu()
    group_check()
    data,anchors=ordering.prepare(args)
    p=args.out/"private"
    previous=json.loads((args.out/"ordering/receipt.json").read_text())
    ref=json.loads((args.out/"bdf.json").read_text())
    require(sha(p/"ordering.csv")==previous["individual"] and sha(p/"bdf_controls.csv")==ref["sha"]
            and set(TEST).isdisjoint(CH) and set(TEST)|set(CH)==set(EEG),"Inconsistent evidence")
    old=pd.read_csv(p/"ordering.csv").query("candidate=='bandpass500_fft'").set_index("id")
    bdf=pd.read_csv(p/"bdf_controls.csv").query("plateau>0 and seconds>=120")
    require(len(bdf)==597 and np.allclose(bdf.seconds-bdf.plateau/F0,bdf.true_step_s),"Invalid BDF onset")
    data=data.sort_values(["state","pid","session"]).reset_index(drop=True)
    hist,support=match_support(data[data.strong],bdf)
    result=[]
    for sec,g in data.groupby("seconds"):
        bank=choices(int(sec),g.lag_500)
        for a in g.itertuples():
            r=read(a.path,state=a.state,expect=a.sha,compare=False)
            source_check(r)
            order_check(r.names[:26],EEG)
            ix=map_channels(r.names,TEST)
            order_check([r.names[i] for i in ix],TEST)
            y=r.signals[ix]
            require(r.secs==sec and r.fs==FS and np.isfinite(y).all()
                    and (np.ptp(y[:,:120*FS].reshape(4,30,4*FS),axis=-1)>0).all(),"Flat source electrode")
            k=int(a.lag_500)
            rows=evaluate(y[:,-N:],bank,k)
            cell=old.loc[a.id]
            require(abs(rows[0]["peak_q"]-cell.core_q)<1.e-9
                    and np.isclose(rows[0]["flank_uv"],cell.flank_rms_uv,rtol=1.e-8),
                    "Reference waveform score changed")
            for detail in rows:
                result.append(dict(id=a.id,state=a.state,pid=a.pid,supported=a.strong,odd=k%2,
                    anchor=rows[0]["peak_q"],reference=rows[0]["flank_uv"],**detail))
        print("VERIFIED",sec,len(g),flush=True)
    rows=pd.DataFrame(result)
    require(len(rows)==7*1064 and rows.id.nunique()==1064,"Incomplete record set")
    d=p/"timing_free.csv"
    rows.to_csv(d,index=False,float_format="%.15g")
    aggregate=[]
    for kind,h in [("all",rows),("strong",rows[rows.supported])]:
        for (state,method,odd),group in h.groupby(["state","method","odd"]):
            aggregate.append(dict(kind=kind,state=state,method=method,odd=odd,n=len(group),
                 subjects=group.pid.nunique(),core_q=group.peak_q.median(),
                 anchor_q=group.anchor.median(),reference_uv=group.reference.median(),
                 ref_core_better=(group.anchor>group.peak_q+1.e-12).sum(),
                 ref_core_tie=(abs(group.anchor-group.peak_q)<=1.e-12).sum(),
                 error_ratio=np.median((1-group.peak_q)/(1-group.anchor)),
                 flank_uv=group.flank_uv.median(),best_flank_uv=group.best_flank_uv.median(),
                 ref_flank_better=(group.reference<group.flank_uv-1.e-9).sum(),
                 ref_vs_best=(group.reference<group.best_flank_uv-1.e-9).sum()))
    pooled=[]
    for label,part in (("all",rows),("strong",rows[rows.supported]),
                       ("odd",rows[rows.supported & (rows.odd==1)])):
        for method,g in part.groupby("method"):
            pooled.append(dict(sample=label,method=method,n=len(g),people=g.pid.nunique(),
                core_q=g.peak_q.median(),flank_uv=g.flank_uv.median(),
                optimistic_flank_uv=g.best_flank_uv.median(),
                ref_core_better=(g.anchor>g.peak_q+1.e-12).sum(),
                ref_core_tie=(abs(g.anchor-g.peak_q)<=1.e-12).sum(),
                ref_flank_better=(g.reference<g.flank_uv-1.e-9).sum(),
                ref_vs_best=(g.reference<g.best_flank_uv-1.e-9).sum()))
    out=args.out/"timebase"
    write_tables(out,dict(observations=aggregate,ticks=hist,support=support,pooled=pooled))
    as_json(out/"receipt.json",dict(sources=anchors["inputs"],code=sha(__file__),
            blind=sha(args.out/"ordering/receipt.json"),bdf=ref["sha"],individual=sha(d),
            rows=len(data),leads=TEST,valid=4*30*len(data),support=int(data.strong.sum()),
            hashes={f.name:sha(f) for f in out.glob("*.csv")}))
    print("VERIFIED",len(data),len(rows),len(aggregate))


if __name__=="__main__":
    run(parser().parse_args())
