"""Sample- and channel-level origin analysis. No diagnosis enters the signal model."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH, require,as_json,sha
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from .native import read,source_check
from .steps import (FS,F0,BOUND,THRESH,locked_fit,fit_criteria,fit_all_channels,remove)

WINDOWS={"start":(0,4),"pre":(108,112),"pen":(112,116),"cut":(116,120),
         "eof":(-4,0),"extra":(120,None)}


def time_first(m,start=0):
    return float((start+m.argmax())/FS) if m.any() else np.nan


def segment(x,lo,hi,tag,per,stats,idx):
    if hi is None: hi=x.shape[1]//FS
    if hi==0: lo+=x.shape[1]//FS;hi=x.shape[1]//FS
    y=x[:,lo*FS:hi*FS]
    if not y.size:
        return
    times=abs(y).argmax(1)
    vals=y[np.arange(len(y)),times]
    mask=abs(y)>THRESH
    for j,t in enumerate(times):
        v=per[j]
        v[tag+"_uv"]=float(vals[j])
        v[tag+"_peak_s"]=float(lo+t/FS)
        v[tag+"_first_s"]=time_first(mask[j],lo*FS)
        v[tag+"_n200"]=int(mask[j].sum())
    mask=mask[idx]
    count=mask.sum(0)
    q=idx[int(abs(vals[idx]).argmax())]
    top=abs(vals[idx])
    stats.update({tag+"_max_uv":float(top.max()), tag+"_peak_s":per[q][tag+"_peak_s"],
                  tag+"_peak_ch":per[q]["channel"], tag+"_signed_uv":float(vals[q]),
                  tag+"_affected":int(mask.any(1).sum()),tag+"_simultaneous":int(count.max()),
                  tag+"_over1k":int((top>1000).sum()),tag+"_first_s":time_first(count>0,lo*FS),
                  tag+"_first11_s":time_first(count>=11,lo*FS),
                  tag+"_duration_any_s":float((count>0).sum()/FS),tag+"_duration11_s":float((count>=11).sum()/FS)})


def describe(row):
    r=read(row["path"],state=row["state"],expect=row["sha"])
    source_check(r)
    idx=r.picks
    x=r.x
    out={k:row[k] for k in ("pid","session","id","state","diagnosis","fold","paired","file","sha")}
    out.update(seconds=r.secs,uv_per_count=float(r.step[idx].max()),n_scales=int(len(set(r.step[idx]))),
               md_early_uv=float(np.median(abs(x[:,:100*FS]))),
               early_max_uv=float(abs(x[:,:100*FS]).max()),
               n_early200=int((abs(x[:,:100*FS]).reshape(22,25,-1).max((0,2))>200).sum()),
               n_saturations=int((abs(r.digital[idx].astype(float))==32767).sum()),
               internal_saturations=int((abs(r.digital[idx,:112*FS].astype(float))==32767).sum()),
               phys_resid_max=float(abs(r.signals[idx]-r.location[idx,None]-r.digital[idx]*r.step[idx,None]).max()))
    per=[dict(id=row["id"],channel=name,model=name in CH,role="main" if name in CH else "other_eeg" if i<26 else "aux",
              uv_per_count=r.step[i],n_rail=int((abs(r.digital[i].astype(float))==32767).sum()))
         for i,name in enumerate(r.names)]
    for name,(lo,hi) in WINDOWS.items():
        segment(r.signals,lo,hi,name,per,out,idx)
    # Temporal slope and maximum are properties of samples. Step timing is an estimate.
    fields,coef,dc,pred=locked_fit(x)
    strong=fit_criteria(fields)
    jump=fields["jump_sample_right"]
    peak_idx=int(abs(x[:,jump]-x[:,jump-1]).argmax())
    out.update(**fields,strong=strong,step_s=r.secs-fields["lag_500"]/F0 if strong else np.nan,
               jump_s=jump/FS,jump_ch=CH[peak_idx],candidate_s=r.secs-fields["lag_500"]/F0,
               step_signed_lead=CH[int(abs(coef).argmax())],
               step_pre_signed_uv=float(coef[abs(coef).argmax()]),
               eof_power_frac=float(np.sum(x[:,-4*FS:]**2)/np.sum(x**2)),
               cut_power_frac=float(np.sum(x[:,116*FS:120*FS]**2)/np.sum(x[:,:120*FS]**2)))
    forecast=fit_all_channels(r.signals,fields,dc)
    require(np.allclose(forecast[idx],pred),"Channel fit mismatch")
    clean=remove(x,fields,dc)
    base=r.secs-BOUND
    out["onset_model_s"]=time_first((abs(pred)>THRESH).any(0),base*FS) if strong else np.nan
    out["onset_model11_s"]=time_first((abs(pred)>THRESH).sum(0)>=11,base*FS) if strong else np.nan
    out["n_same_sign"]=int(max((coef>0).sum(),(coef<0).sum()))
    for a,b in [(112,116),(116,120),(r.secs-4,r.secs)]:
        nm="pen" if a==112 else "cut" if a==116 else "eof"
        out[nm+"_after_uv"]=float(abs(clean[:,a*FS:b*FS]).max())
        p=pred[:,max(0,(a-base)*FS):(b-base)*FS]
        out[nm+"_template_max_uv"]=float(abs(p).max()) if strong else np.nan
    if r.secs==120:
        for tag in ("_after_uv","_template_max_uv"):out["eof"+tag]=out["cut"+tag]
    # Descriptive behaviour at all precise ms positions around the cutoff.
    sl=slice((116-base)*FS,(120-base)*FS)
    out["explained_cut"]=float(1-((x[:,116*FS:120*FS]-pred[:,sl])**2).sum()/max(1e-20,(x[:,116*FS:120*FS]**2).sum()))
    if r.secs>120:
        diff=(x[:,120*FS]-x[:,120*FS-1])
        out["cutoff_diff_max_uv"]=float(abs(diff).max())
    vecs=np.diff(r.signals[:,(r.secs-1)*FS-1:],axis=1)
    for j,w in enumerate(per):
        w["max_slope_s"]=float(r.secs-1+abs(vecs[j]).argmax()/FS)
        w["jump_uv"]=float(r.signals[j,jump]-r.signals[j,jump-1])
        if strong:
            w["expected_first_s"]=time_first(abs(forecast[j])>THRESH,base*FS)
            w["implied_offset_uv"]=float(forecast[j]@dc/(dc@dc))
            a=r.signals[j,-4*FS:];b=forecast[j,-4*FS:]
            w["explained_eof"]=float(1-np.sum((a-b)**2)/max(float(a@a),1.e-25))
    for alt in ["fir","iir2","iir6"]:
        a=locked_fit(x,kind=alt)[0]
        out[alt+"_core"]=a["core_score"]
        out[alt+"_before"]=a["explained_before"]
    metrics=abs(x[:,:120*FS]).reshape(22,-1,FS//10).max(-1)
    epoch_max=metrics.reshape(22,30,-1).max((0,2))
    last=np.full((4,9*FS),np.nan,np.float32)
    a=x[:,112*FS:]; n=a.shape[1]
    last[0,:n]=abs(a).max(0)
    last[1,:n]=(abs(a)>THRESH).sum(0)
    last[2,:n]=abs(clean[:,112*FS:]).max(0)
    last[3,:n]=a[peak_idx]
    return out,per,epoch_max,last,metrics[:,-80:],coef


def run(args):
    ensure_cpu()
    rows,_=checked_files(args)
    dest=args.out/"private"
    record=[];channel=[];e=[];curves=[];maps=[];coefs=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for entry,c,u,v,h,coef in pool.map(describe,rows.to_dict("records"),chunksize=4):
            record.append(entry); channel.extend(c);e.append(u);curves.append(v);maps.append(h);coefs.append(coef)
    df=pd.DataFrame(record)
    ch=pd.DataFrame(channel)
    require(len(df)==1064 and len(ch)==534*32+530*26 and ch.model.sum()==1064*22,
            "Lost records/channels")
    df.to_csv(dest/"recordings.csv",index=False,float_format="%.12g")
    ch.to_csv(dest/"channels.csv",index=False,float_format="%.12g")
    np.savez_compressed(dest/"localization.npz",ids=np.array(df.id.tolist()),ch=CH,
                        epoch_max=np.stack(e),curves=np.stack(curves),peak100ms=np.stack(maps),dc=np.stack(coefs))
    as_json(args.out/"localization.json",{f:sha(dest/f) for f in
            ["recordings.csv","channels.csv","localization.npz","preflight.csv"]})
    print(df.groupby(["state","diagnosis","seconds"]).agg(
        n=("id","size"),strong=("strong","sum"),mean_step=("step_s","median"),
        peaks=("cut_max_uv",lambda v:sum(v>200)),resid=("cut_after_uv",lambda v:sum(v>200)),
        explained=("explained_before","median")))


if __name__=="__main__":
    run(parser().parse_args())
