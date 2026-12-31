"""Model-independent test for ongoing EEG after the observed edge.

Do local fluctuations continue through a level shift? A paired BDF experiment
applies exactly the same edge, once with and once without ongoing AC activity.
No fitted step template is used in the primary EDF test.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,require,sha,as_json
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from .native import read,source_check,waveform
from .bridge import plateau
from .steps import FS,F0,process

W=40
design=np.polynomial.legendre.legvander(np.linspace(-1.,1.,W),3)
residual=np.eye(W)-design@np.linalg.pinv(design)


def change(x,j,step):
    """Each 160 ms segment excludes the edge's central ±80 ms."""
    require(x.shape[0]==22 and 60<=j<=x.shape[1]-60,"Outside available recording")
    a=np.std(x[:,j-60:j-20]@residual,axis=1)
    b=np.std(x[:,j+20:j+60]@residual,axis=1)
    floor=np.broadcast_to(step,(22,))/np.sqrt(12.)*np.sqrt((W-4.)/W)
    positive=a>1.e-8
    require(positive.sum()>=11,"No measured pre-edge fluctuations")
    ratios=b[positive]/a[positive]
    return dict(before_uv=float(np.median(a)),after_uv=float(np.median(b)),
        ratio=float(np.median(ratios)),pre_norm=float(np.median(a/floor)),
        post_norm=float(np.median(b/floor)),n_drop10=int((ratios<.1).sum()),
        n_used=int(positive.sum()),n_sensitive=int((a>=5*floor).sum()))


def events(row):
    raw=read(row["path"],state=row["state"],expect=row["sha"])
    source_check(raw)
    x=raw.x
    out=dict(id=row["id"],pid=row["pid"],state=row["state"],diagnosis=row["diagnosis"],
             seconds=raw.secs,group="target",strong=row["strong"],fold=row["fold"])
    v=x[:,-(FS+6):]
    edge=x.shape[1]-v.shape[1]+1+np.linalg.norm(np.diff(v),axis=0).argmax()
    require(edge==row["jump_sample_right"],"Changed edge")
    if edge>x.shape[1]-60:
        return [dict(**out,eligible=False)]
    return [dict(**out,eligible=True,**change(x,edge,raw.step[raw.picks])),
            dict(**{**out,"group":"sham"},eligible=True,**change(x,edge-5*FS,raw.step[raw.picks]))]


def controls(row):
    raw=read(row["path"],expect=row["sha"])
    source_check(raw)
    info=plateau(raw)
    z=info["plateau"]
    if not z or z<128:
        return []
    # 16 s of uninterrupted matched BDF activity, terminating 2 s before EOF.
    # The offset jump at the first modified sample is identical in both trials.
    before=raw.x[:,-18*F0:-2*F0].copy()
    require(np.ptp(before,axis=-1).min()>0,"Missing control signal")
    zero=before.copy();zero[:,-z:]=0
    live=before.copy();live[:,-z:]-=before[:,[-z]]
    require(np.array_equal(live[:,:-z+1],zero[:,:-z+1]),"Unequal initial discontinuity")
    y=process(np.vstack([zero,live])).reshape(2,22,-1)
    # Use one common simulated 16-bit range per control pair, explicitly not
    # a second EDF export. The actual round-trip test is in bridge.py.
    low=float(y.min());step=float(np.ptp(y)/65534)
    quantized=np.rint((y-low)/step)*step+low
    j=quantized.shape[-1]-int(round(z/2))
    grp=[]
    for name,v in zip(("plateau","ongoing"),quantized,strict=True):
        waveform(v,FS,CH)
        grp.append(dict(id=row["id"],pid=row["pid"],group=name,eligible=True,lag=z,
                        **change(v,j,step)))
    return grp


def run(args):
    ensure_cpu()
    records,bdf=checked_files(args)
    d=args.out/"private"
    require(sha(d/"recordings.csv")==json.loads((args.out/"localization.json").read_text())["recordings.csv"],
            "Unknown clock audit")
    rec=pd.read_csv(d/"recordings.csv").set_index("id").loc[records.id]
    for k in ("strong","jump_sample_right"):
        records[k]=rec[k].to_numpy()
    with ProcessPoolExecutor(max_workers=args.workers) as p:
        data=[r for entry in p.map(events,records.to_dict("records"),chunksize=6) for r in entry]
        data.extend(r for entry in p.map(controls,bdf,chunksize=3) for r in entry)
    df=pd.DataFrame(data)
    require(df[df.group=="target"].id.nunique()==1064 and not df.duplicated(["id","group"]).any(),
            "Missing or repeated target")
    df.to_csv(d/"cessation.csv",index=False,float_format="%.12g")
    as_json(args.out/"cessation.json",dict(source=sha(d/"recordings.csv"),rows=len(df),
             data=sha(d/"cessation.csv"),code=sha(__file__)))
    print(df[df.eligible].groupby("group").agg(n=("id","size"),before=("before_uv","median"),
        after=("after_uv","median"),ratio=("ratio","median"),floor=("post_norm","median"),
        loss=("ratio",lambda a:sum(a<.1))).to_string())


if __name__=="__main__":
    run(parser().parse_args())
