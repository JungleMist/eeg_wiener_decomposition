"""Independent validation at 250 Hz, continuous threshold crossings and half-open intervals."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,require,sha,as_json
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from .native import read,source_check
from .steps import FS
from .historical import source


def stretches(mask):
    """Find [start, stop) intervals including the first and final sample."""
    offset=np.diff(np.r_[False,mask,False].astype(np.int8))
    return np.where(offset==1)[0],np.where(offset==-1)[0]


def process(row):
    raw=read(row["path"],state=row["state"],expect=row["sha"],compare=False)
    source_check(raw)
    start=112*FS
    x=raw.x[:,start:]
    y=abs(x)
    hits=y>200
    count=hits.sum(0)
    leads=np.array(CH)
    out=dict(id=row["id"],state=row["state"],pid=row["pid"],session=row["session"],seconds=raw.secs)
    detail=[]
    for j,c in enumerate(CH):
        for low,high in zip(*stretches(hits[j]),strict=True):
            pk=low+int(y[j,low:high].argmax())
            detail.append((row["id"],c,start+low,start+high,(start+low)/FS,
                           (start+high)/FS,(high-low)*4,(start+pk)/FS,x[j,pk],int(count[pk])))
    for name,a,b in (("cut",4*FS,8*FS),("eof",x.shape[1]-4*FS,x.shape[1])):
        s=slice(a,b)
        low,high=stretches(count[s]>=11)
        long=low[(high-low)>=5]
        peak=np.unravel_index(y[:,s].argmax(),y[:,s].shape)
        ch,pk=peak[0],a+peak[1]
        first=np.where(count[s]>0)[0]
        f=int(first[0]+a) if len(first) else None
        lead=lambda i:" ".join(leads[hits[:,i]])
        prefix=dict(peak_sample=start+pk,peak_s=(start+pk)/FS,peak_channel=CH[ch],peak_uv=x[ch,pk],
            peak_n=int(count[pk]),peak_leads=lead(pk),n_any=int(hits[:,s].any(1).sum()),
            n_broad=int(len(low)),max_n=int(count[s].max()),first_sample=start+f if f is not None else None,
            first_s=(f+start)/FS if f is not None else None,first_leads=lead(f) if f is not None else "",
            broad20_first_s=(start+a+long[0])/FS if len(long) else None,
            broad20_first_leads=lead(a+long[0]) if len(long) else "",
            longest_broad_ms=int((high-low).max()*4) if len(low) else 0)
        for threshold in (100,200,500,1000,2000,5000):
            prefix["max_n_gt"+str(threshold)]=int((y[:,s]>threshold).sum(0).max())
        out.update({name+"_"+k:v for k,v in prefix.items()})
    return out,detail


def run(args):
    ensure_cpu()
    df=source(args)
    m,_=checked_files(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows,detail=zip(*pool.map(process,m.to_dict("records"),chunksize=6))
    frame=pd.DataFrame(rows)
    intervals=pd.DataFrame([v for s in detail for v in s],columns=("id","channel","first_sample",
      "stop_exclusive","start_s","end_exclusive_s","duration_ms","peak_s","peak_uv","n_over200_at_peak"))
    require(np.array_equal(frame.id,df.id) and len(frame)==1064 and (intervals.duration_ms>=4).all() and
            intervals.peak_uv.abs().gt(200).all(),"Mismatched intervals")
    records=[]
    for name in ("cut","eof"):
        g=lambda table,col:table[name+"_"+col]
        for left,right in [("peak_channel","peak_ch"),("peak_s","peak_s"),("first_s","first_s"),
                           ("max_n","simultaneous"),("n_any","affected")]:
            a,b=g(frame,left),g(df,right)
            require(np.array_equal(a,b) if left=="peak_channel" else np.allclose(a,b,equal_nan=True),
                    "Maximum or first sample mismatch "+name+left)
        require(np.max(abs(g(frame,"peak_uv")-g(df,"signed_uv")))<1.e-5,"Physical voltage mismatch")
        for state,indices in df.groupby("state").groups.items():
            for diag in (0,1,"all"):
                use=frame.loc[indices]
                if diag!="all":use=use[df.loc[indices].diagnosis.eq(diag)]
                for threshold in (100,200,500,1000,2000,5000):
                    cnt=g(use,"max_n_gt"+str(threshold))
                    records.append(dict(window=name,state=state,diagnosis=diag,threshold=threshold,
                            n=len(use),any_lead=(cnt>=1).sum(),broad=(cnt>=11).sum(),all_22=(cnt==22).sum(),
                            broad20=int(g(use,"broad20_first_s").count()) if threshold==200 else np.nan))
    for col in ("diagnosis","fold","paired","jump_sample_right","jump_s","jump_ch","strong","step_s",
                "onset_model_s","explained_before","early_max_uv","file","sha"):
        frame[col]=df[col]
    private=args.out/"private";out=args.out/"localization"
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(private/"events.csv",index=False,float_format="%.12g")
    intervals.to_csv(private/"excursions.csv",index=False,float_format="%.12g")
    pd.DataFrame(records).to_csv(out/"thresholds.csv",index=False,float_format="%.12g")
    as_json(out/"events.json",dict(n=len(frame),intervals=len(intervals),code=sha(__file__),
          source=sha(private/"recordings.csv"),events=sha(private/"events.csv"),
          detail=sha(private/"excursions.csv"),thresholds=sha(out/"thresholds.csv")))
    print("VERIFIED",len(frame),len(intervals))
    print(pd.DataFrame(records).query("diagnosis=='all' and threshold in (200,1000)").to_string(index=False))


if __name__=="__main__":
    run(parser().parse_args())
