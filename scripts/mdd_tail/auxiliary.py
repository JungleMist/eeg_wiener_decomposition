"""Independent clock from the six auxiliary channels, excluded from EEG models.

These six physical channels retain DC. Infer the time without consulting any
scalp electrode. Assess the FFT ringing after the fit region, and test clock
recovery on non-overlapping BDF files that have known terminal codes.
"""
from __future__ import annotations
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.protocol import group_check,order_check,require,sha,as_json
from .native import read,source_check,EXTRA
from .steps import FS,F0,locked_fit,library
from .bridge import plateau
from .inventory import checked_files,parser

TAIL=2*FS


def down(x,pad="reflect_limited"):
    import mne
    return mne.filter.resample(x,up=1,down=2,npad="auto",method="fft",pad=pad,verbose="ERROR")


@lru_cache(maxsize=10)
def offsets(seconds,pad):
    """Unfiltered pre-event level of one, return to physical zero at the specified 2 ms lag."""
    n=round(seconds*F0)
    strips=[]
    for lag in np.array_split(np.arange(1,F0+1),40):
        raw=(np.arange(-n,0)[None,:] < -lag[:,None]).astype(float)
        strips.append(down(raw,pad)[:,-TAIL:].copy())
    return np.vstack(strips)


def fit(y,seconds,lsb):
    """Only the auxiliary channels enter the search. No prior EEG time or clinical group."""
    require(y.shape==(6,seconds*FS) and np.isfinite(y).all() and (np.ptp(y,axis=1)>0).all(),
            "Missing auxiliary channels")
    x=y[:,-TAIL:]
    k=TAIL-FS-6
    j=int(k+1+np.linalg.norm(np.diff(x[:,k:]),axis=0).argmax())
    core=slice(j-7,min(TAIL,j+6))
    dy=np.diff(x[:,core])
    options=offsets(seconds,"reflect_limited")
    allowed=np.where(abs(np.arange(1,F0+1)-2*(TAIL-j))<=16)[0]
    require(len(allowed)>0,"Unsupported auxiliary time")
    dw=np.diff(options[allowed,core],axis=1)
    norm=(dw*dw).sum(1)
    cross=dy@dw.T
    best=int(np.argmax((cross**2).sum(0)/norm))
    idx=allowed[best]
    a=cross[:,best]/norm[best]
    time=seconds-(idx+1)/F0
    pred=a[:,None]*options[idx]
    rmse=lambda v:float(np.sqrt(np.mean(np.square(v))))
    ratio=lambda u,v:float(np.linalg.norm(u)/max(np.linalg.norm(v),1.e-10))
    core_err=ratio(dy-np.diff(pred[:,core]),dy)
    before=np.median(x[:,j-55:j-10],axis=1)
    onset=j+(seconds-2)*FS
    out=dict(lag=int(idx+1),peak_sample=int(onset),aux_clock_s=time,jump_s=onset/FS,
        core=1-core_err**2,offset_max_uv=float(abs(a).max()),pre_abs_uv=float(np.median(abs(before))),
        rel_pre_error=ratio(a-before,before),offset_corr=float(np.corrcoef(before,a)[0,1]),
        offset_median_uv=float(np.median(abs(a))),post_samples=TAIL-j,
        aux_supported=bool(1-core_err**2>.95 and abs(a).max()>200))
    # Predict the residual ringing without seeing post-event samples used for evaluation.
    # The pre-period DC estimate is not used in the estimated level.
    if TAIL-j>=60:
        post=slice(j+10,TAIL)
        v=x[:,post];p=pred[:,post]
        residual=v-p
        edge=a[:,None]*offsets(seconds,"edge")[idx,post]
        other=a[:,None]*library()[idx,-TAIL:][post]
        out.update(n_test=v.shape[1],post_abs_uv=float(np.median(abs(v.mean(1)))),
            post_abs_raw_uv=float(np.median(abs(v))),post_rms_uv=rmse(v),prediction_rms_uv=rmse(residual),
            precision_rms_uv=float(np.sqrt(np.mean(lsb**2)/12)),post_relative=ratio(v.mean(1),before),
            residual_mean_uv=float(np.median(abs(residual.mean(1)))),
            post_q=1-ratio(residual,v)**2,edge_q=1-ratio(v-edge,v)**2,filtered_q=1-ratio(v-other,v)**2)
    return out


def run(args):
    ensure_cpu()
    records,bdf=checked_files(args)
    base=args.out/"private"
    source=json.loads((args.out/"localization.json").read_text())
    require(sha(base/"recordings.csv")==source["recordings.csv"],"Changed EEG clocks")
    ec=records[records.state=="ec"]
    discovery=set(ec.assign(seconds=pd.read_csv(base/"recordings.csv").set_index("id").loc[ec.id,
                               "seconds"].to_numpy()).groupby(["seconds","diagnosis"]).head(2).id)
    table=[];qc=[]
    for kind,rows in (("target",ec.to_dict("records")),("other",bdf)):
        for i,row in enumerate(rows):
            r=read(row["path"],state="ec",expect=row["sha"])
            source_check(r);order_check(r.names[-6:],EXTRA)
            y=r.signals[-6:];u=r.step[-6:]
            nw=r.secs//4
            epochs=y[:,:nw*4*r.fs].reshape(6,nw,4*r.fs)
            mask=np.ptp(epochs,axis=2)>0
            flat=np.ptp(y,axis=1)==0
            zeros=(~mask)&(epochs[:,:,0]==0)
            qc.append(dict(group=kind,id=row["id"],present=6,windows=nw,
                valid=mask.sum(),total=mask.size,zero=zeros.sum(),constant=(~mask&~zeros).sum(),
                flat=" ".join(np.array(EXTRA)[flat]),by_channel=" ".join(map(str,mask.sum(1))),
                by_window=" ".join(map(str,mask.sum(0)))))
            truth={}
            if kind=="other":
                truth["actual"]=plateau(r)["plateau"]
                if flat.any():
                    # Exclude the entire control rather than silently changing the montage.
                    require(flat.sum()==1 and EXTRA[np.where(flat)[0][0]]=="Erbs","Other blank channels")
                    table.append(dict(group=kind,id=row["id"],pid=row["pid"],seconds=r.secs,
                                      discovery=False,**truth,eligible=False))
                    continue
                y=down(y)
            else:
                require(mask.all() and len(np.unique(r.step[:26]))==1 and len(np.unique(r.step[26:30]))==1,
                        "AUX calibration changed")
            a=fit(y,r.secs,u)
            table.append(dict(group=kind,id=row["id"],pid=row["pid"],seconds=r.secs,
                       discovery=row["id"] in discovery,eligible=True,**truth,**a))
            if (i+1)%100==0:
                print("VERIFIED",kind,i+1,flush=True)
    # Join the EEG clock only after all blind estimates have been made.
    df=pd.DataFrame(table)
    eeg=pd.read_csv(base/"recordings.csv")[["id","candidate_s","strong","lag_500","diagnosis","jump_s"]]
    df=df.merge(eeg.rename(columns={"jump_s":"eeg_jump_s"}),on="id",how="left",validate="one_to_one")
    require(len(df)==1135 and df.id.is_unique and len(discovery)==8 and df.lag_500.count()==534,
            "Missing held-out clocks")
    p=base/"auxiliary.csv"
    evidence=base/"aux_coverage.csv"
    pd.DataFrame(qc).to_csv(evidence,index=False)
    require(df.eligible.sum()==1134 and df[df.group=="target"].eligible.all(),"Changed auxiliary coverage")
    df.to_csv(p,index=False,float_format="%.12g")
    as_json(args.out/"auxiliary.json",dict(test=sha(p),inputs=source["recordings.csv"],
         code=sha(__file__),n=len(df),coverage=sha(evidence),observed=EXTRA,discovery=len(discovery)))
    for label,t in df.groupby("group"):
        key="actual" if label=="other" else "lag_500"
        print(label,len(t),t.aux_supported.sum(),(t.lag==t[key]).sum(),t.post_q.count(),
              t[["core","post_q","edge_q","pre_abs_uv","post_abs_uv","prediction_rms_uv"]].median().to_dict())


if __name__=="__main__":
    run(parser().parse_args())
