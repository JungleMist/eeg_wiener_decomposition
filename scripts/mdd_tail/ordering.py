"""Discriminate filter order on EEG electrodes outside the 22-channel timing fit.

For EC the only timing input is the lag independently inferred from six auxiliary
channels. EO is a spatial holdout using timing obtained from the 22 main leads.
Fit only four local slopes, never a free time shift or per-method time search.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import signal

from scripts.icunet_pair.protocol import CH, require, sha, as_json, order_check, map_channels
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.study import write_tables
from .inventory import parser, checked_files
from .native import read, source_check, EEG
from .steps import F0, FS, BOUND, LOCK
from .auxiliary import down

AUDIT = ("FCz", "P7", "P8", "Oz")
CHOSEN = "bandpass500_fft"
N = FS*BOUND


def bp(x, fs, order=4, fir=False):
    import mne
    kw = dict(method="fir") if fir else dict(method="iir",
          iir_params={"order":order, "ftype":"butter", "output":"sos"})
    return mne.filter.filter_data(x, fs, .5, 45, verbose="ERROR", **kw)


def responses(seconds, lags):
    """Full record lengths match the input to the FFT including automatic padding."""
    require(set(AUDIT).isdisjoint(CH) and (np.asarray(lags)>0).all()
            and (np.asarray(lags)<=F0).all(), "Timing and validation overlap")
    steps = (np.arange(-seconds*F0, 0)[None,:] < -np.asarray(lags)[:,None]).astype(float)
    initial = bp(steps, F0)
    res = down(steps)
    # A causal high-pass filter is in steady state before the DC level drops.
    sos = signal.butter(4, (.5,45),btype="bandpass",fs=F0,output="sos")
    forward = signal.sosfilt(sos, steps-1., axis=-1)
    result = {
        CHOSEN: down(initial),
        "bandpass500_fft_edge": down(initial, pad="edge"),
        "fft_bandpass250": bp(res, FS),
        "drop_bandpass250": bp(steps[:,::2], FS),
        "bandpass500_drop": initial[:,::2],
        "causal500_drop": forward[:,::2],
        "causal500_fft": down(forward),
        "fir500_fft": down(bp(steps,F0,fir=True)),
        "order2_fft": down(bp(steps,F0,order=2)),
        "order6_fft": down(bp(steps,F0,order=6)),
        "fft_after_reset": res,
        "reset_only": steps[:,::2],
    }
    matrix = np.stack([z[:,-N:] for z in result.values()],axis=1)
    # With 1 reset sample at odd index, keeping only even indices loses the
    # entire reset. Its forward-only/decimate prediction is identically zero.
    expect_zero = (np.asarray(lags)[:,None]==1)&np.isin(list(result),
                    ["drop_bandpass250","causal500_drop","reset_only"])[None,:]
    require(matrix.shape==(len(lags),len(result),N) and np.isfinite(matrix).all()
            and np.array_equal(np.ptp(matrix,axis=-1)<1.e-10,expect_zero),
            "Invalid comparison waveforms")
    matrix[expect_zero] = 0.
    return list(result), matrix


def score(y, x, lag):
    """Joint normalized error, units kept identical throughout the candidate set."""
    require(y.shape==(4,N) and np.isfinite(y).all() and (np.ptp(y,axis=1)>0).all(),
            "Validation channels unavailable")
    # Right sample at or just after the candidate physical return to zero.
    stop=N-lag//2
    core = slice(stop-LOCK-1, min(N,stop+LOCK))
    u = np.diff(y[:,core],axis=1)
    v = np.diff(x[:,core],axis=1)
    w = u@v.T
    d = (v*v).sum(1)
    require(np.array_equal(d==0,np.ptp(x,axis=1)==0),"Unidentifiable derivative")
    beta = np.divide(w,d,out=np.zeros_like(w),where=d>0).T
    forecast = x[:,None,:]*beta[:,:,None]
    rel = (np.arange(-N,0)*2+lag)/F0
    before = (rel>=-4)&(rel<-.1)
    after = (rel>=.10)
    flank = (abs(rel)>.04)&(abs(rel)<=.10)
    error = y[None,:,:]-forecast
    energy = lambda z: np.square(z).sum(axis=(-2,-1))
    q = lambda mask: 1-energy(error[...,mask])/max(1.e-20,energy(y[:,mask]))
    qc = 1-energy(u[None,:,:]-v[:,None,:]*beta[:,:,None])/max(1.e-20,energy(u))
    qa = q(after) if after.sum()>=25 else np.full(len(x),np.nan)
    return {"core_q":qc, "before_q":q(before), "flank_q":q(flank), "after_q":qa,
            "before_rms_uv":np.sqrt(np.mean(error[...,before]**2,axis=(1,2))),
            "flank_rms_uv":np.sqrt(np.mean(error[...,flank]**2,axis=(1,2)))}


def prepare(args):
    r,_=checked_files(args)
    base=args.out/"private"
    a=json.loads((args.out/"auxiliary.json").read_text())
    require(sha(base/"auxiliary.csv")==a["test"] and sha(base/"recordings.csv")==a["inputs"],
            "Changed clocks")
    controls=pd.read_csv(base/"auxiliary.csv").query("group=='target'").set_index("id")
    eeg=pd.read_csv(base/"recordings.csv").set_index("id").loc[r.id]
    require(len(controls)==534 and controls.eligible.all() and set(controls.index)==set(r[r.state=="ec"].id)
            and len(r)==1064 and eeg.sha.tolist()==r.sha.tolist(),"Wrong study files")
    data=eeg[["seconds","lag_500","strong"]].reset_index()
    data.loc[data.id.isin(controls.index),"lag_500"]=controls.lag.reindex(
        data.id[data.id.isin(controls.index)]).to_numpy()
    return r.merge(data, on="id", validate="one_to_one"), a


def run(args):
    ensure_cpu()
    data, clocks=prepare(args)
    results=[]
    for sec,h in data.groupby("seconds"):
        lags=sorted(h.lag_500.unique())
        names,templates=responses(int(sec),lags)
        for row in h.itertuples():
            r=read(row.path,state=row.state,expect=row.sha,compare=False)
            source_check(r)
            require(r.secs==sec and r.fs==FS,"Wrong duration")
            order_check(r.names[:26],EEG)
            picks=map_channels(r.names,AUDIT)
            order_check([r.names[p] for p in picks],AUDIT)
            vals=r.signals[picks,:]
            mask=np.ptp(vals[:,:120*FS].reshape(4,30,-1),axis=2)>0
            require(mask.all() and np.isfinite(vals).all(),"Flat control electrode")
            z=score(vals[:,-N:],templates[lags.index(row.lag_500)],row.lag_500)
            for k, name in enumerate(names):
                results.append(dict(id=row.id,state=row.state,supported=row.strong,
                            candidate=name,**{m:arr[k] for m,arr in z.items()}))
        print("CHECKED",sec,len(h),len(lags), flush=True)
    table=pd.DataFrame(results)
    out=args.out/"ordering"
    out.mkdir(exist_ok=True)
    p=args.out/"private/ordering.csv"
    table.to_csv(p,index=False,float_format="%.12g")
    overall=[]
    for state,h in table.groupby("state"):
        for which,v in (("all",h), ("strong",h[h.supported])):
            item=v[v.candidate==CHOSEN].set_index("id")
            # Direction of differences. The reference is fixed, not selected from the table.
            for candidate,u in v.groupby("candidate"):
                u=u.set_index("id").loc[item.index]
                row=dict(state=state,sample=which,candidate=candidate,recordings=len(u),
                         outside_channels=len(AUDIT),valid4=len(u)*len(AUDIT)*30)
                for col in z:
                    row[col]=u[col].median()
                    row[col+"_n"]=u[col].count()
                    row[col+"_p05"]=u[col].quantile(.05)
                    row[col+"_less"]=int((u[col]<item[col]).sum())
                    row[col+"_more"]=int((u[col]>item[col]).sum())
                overall.append(row)
    write_tables(out,dict(comparison=overall))
    as_json(out/"receipt.json",dict(anchors=dict(ec="non-EEG",eo="22 scalp"),
        checks=list(AUDIT),inputs=clocks,reference=CHOSEN,rows=len(table),
        coverage=int(120*len(data)),individual=sha(p),code=sha(__file__),
        hashes={"comparison.csv":sha(out/"comparison.csv")}))
    print("COMPLETE",len(results),len(overall))


if __name__=="__main__":
    run(parser().parse_args())
