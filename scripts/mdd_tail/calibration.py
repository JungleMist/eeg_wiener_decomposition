"""Check whether the BDF plateau is already reflected in its physical range.

An export-only quantization model cannot create a new full-scale voltage step
when all input samples are continuous. Check this empirically and keep the
plausible firmware/cutting/conversion explanations open.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from scripts.icunet_pair.protocol import CH,require,as_json,sha
from scripts.icunet_pair.source import ensure_cpu
from .inventory import parser,checked_files
from .native import read,source_check
from .bridge import plateau
from .steps import FS,F0,process


def bdf(row):
    r=read(row["path"],state="ec",expect=row["sha"])
    source_check(r)
    z=plateau(r)
    lag=z["plateau"]
    x=r.x
    pre=x[:,:-lag] if lag else x
    u=r.picks
    lo=r.location[u]-8388608*r.step[u]
    hi=r.location[u]+8388607*r.step[u]
    def fit(y):
        span=np.ptp(y,axis=1)
        return np.maximum(abs(y.min(1)-.01*span-lo),abs(y.max(1)+.01*span-hi))/(hi-lo)
    full=fit(x);before=fit(pre)
    stationary=np.ptp(x,axis=1)==0
    require(not stationary.any(),"Unexpected flat BDF scalp channel")
    end_is_extreme=((x[:,-1]<pre.min(1))|(x[:,-1]>pre.max(1))) if lag else np.zeros(22,bool)
    # A different test of the endpoint. The offset reaches toward a physical
    # zero even though the last digital codes generally are far from zero.
    out=dict(id=row["id"],pid=row["pid"],plateau=lag,seconds=r.secs,far=int((abs(r.digital[u,-1])>8000000).sum()),
        n_extreme=int(end_is_extreme.sum()),n_clipped=int(((r.digital[u]==-8388608)|(r.digital[u]==8388607)).sum()),
        full_fit=int((full<1.e-4).sum()),before_fit=int((before<1.e-4).sum()),max_full_error=float(full.max()),
        dc_early_uv=np.median(abs(x[:,0])),dc_end_uv=np.median(abs(x[:,-1])),
        native_jump_uv=float(abs(x[:,-lag-1]-x[:,-1]).max()) if lag else None,
        not_zero_time=(r.digital[u,0]!=r.digital[u,-1]).sum())
    if lag:
        fix=x.copy();fix[:,-lag:]=x[:,[-lag-1]]
        obs=process(np.concatenate([x,fix])).reshape(2,22,-1)
        d=abs(obs[0]-obs[1]).max(0)
        edge=(x.shape[1]-lag)/F0
        for sec in (1,2,3,4,5,6,7,8,10,12,16,20):
            out["atleast_"+str(sec)+"s"]=float(d[:int((edge-sec)*FS)].max())
        for t in (1,5,10,50,100,200):
            ids=np.flatnonzero(d>t)
            out["first"+str(t)+"_before_s"]=float(edge-ids[0]/FS) if len(ids) else None
        if r.secs>=120:
            for sec in (100,108,112,116,120):
                out["until_"+str(sec)]=float(d[:sec*FS].max())
    return out


def run(args):
    ensure_cpu()
    _,records=checked_files(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df=pd.DataFrame(pool.map(bdf,records,chunksize=4))
    path=args.out/"private/calibration.csv"
    df.to_csv(path,index=False,float_format="%.12g")
    earlier=pd.read_csv(args.out/"private/bdf_controls.csv")
    require(np.array_equal(earlier.id,df.id) and np.array_equal(earlier.plateau,df.plateau),
            "Plateau identity changed")
    as_json(args.out/"calibration.json",dict(code=sha(__file__),sha=sha(path),n=len(df)))
    q=df[df.plateau>0]
    print(len(q),q[["far","n_extreme","full_fit","before_fit","n_clipped"]].sum().to_dict())
    print(q.filter(regex="^until_").quantile([.5,.95,1.]).round(5).to_string())


if __name__=="__main__":
    run(parser().parse_args())
