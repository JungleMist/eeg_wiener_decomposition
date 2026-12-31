"""Test EDF export metadata, paired signal identity and possible repeated visits."""
from __future__ import annotations
import hashlib
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .separate import check_audit
from .source import load_eeg
from .protocol import require, as_json, sha


def edf_check(rec):
    x,src,indices,n=load_eeg(rec)
    with Path(rec["path"]).open("rb") as f:
        header=f.read(256)
        count=int(header[252:256])
        body=f.read(count*256)
    def field(offset,size,i):
        a=offset*count+size*i
        return body[a:a+size].decode("latin1").strip()
    unit,rate,filters,res=[],[],[],[]
    for i in indices[:22]:
        require(src[i].casefold()==field(0,16,i).casefold(),"EDF source channel mismatch")
        unit.append(field(96,8,i))
        rate.append(int(field(216,8,i))/float(header[244:252]))
        filters.append(field(136,80,i))
        res.append((float(field(112,8,i))-float(field(104,8,i)))/
                   (float(field(128,8,i))-float(field(120,8,i))))
    require(set(rate)=={250} and set(unit)=={"uV"} and np.min(res)>0,
            "Format changed "+rec["id"])
    raw=np.ascontiguousarray(x[:22],dtype="<f8")
    rnd=np.round(raw,2).astype("<f4")
    sig=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    return dict(id=rec["id"],exact=sig(raw),rounded=sig(rnd),first20=sig(rnd[:,:5000]),
                filter="|".join(sorted(set(filters))),unit=unit[0],srate=rate[0],length=n,
                qmedian=np.median(res),qmax=np.max(res),qmin=np.min(res))


def main(args):
    df,info,digest,_=check_audit(args.root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        z=pd.DataFrame(pool.map(edf_check,df.to_dict("records"),chunksize=4))
    tab=df[["id","pid","fold","pair","state","diagnosis"]].merge(z,on="id",validate="one_to_one")
    require(len(tab)==len(df),"Missing source audit")
    out=args.root/"outputs/audit"
    tab.to_csv(out/"export.csv",index=False)
    numbers={}
    for k in ("exact","rounded","first20"):
        g=tab.groupby(k)
        numbers[k]=dict(n_extra=len(df)-len(g),cross_person=int(g.pid.nunique().gt(1).sum()),
                        cross_state=int(g.state.nunique().gt(1).sum()),mixed_fold=int(g.fold.nunique().gt(1).sum()))
    by_state=tab.groupby(["state","diagnosis","filter","unit","srate","length"]).agg(
        records=("pid","size"),q_median_uv=("qmedian","median"),q_min_uv=("qmin","min"),
        q_max_uv=("qmax","max")).reset_index()
    print(numbers,by_state.to_string(index=False),flush=True)
    status=dict(digest=digest,sha=sha(out/"export.csv"),duplicates=numbers,
                formats=by_state.to_dict("records"))
    as_json(out/"export.json",status)
    require(not any(v["cross_person"] or v["cross_state"] for v in numbers.values()),
            "Duplicate waveforms across subjects or states")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path.cwd())
    cli.add_argument("--workers",type=int,default=3)
    main(cli.parse_args())
