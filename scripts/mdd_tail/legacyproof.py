"""Replay both the recorded diagnostic arrays and the two EDF quantizers."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
from scripts.icunet_pair.source import ensure_cpu
from scripts.icunet_pair.protocol import CH,group_check,require,sha,as_json
from .archive import paths,diagnostic,PHASES
from .inventory import parser,checked_files
from .legacy_wave import generate,explain_quantization,assess,FS
from .native import read,source_check


def source(rec):
    import mne
    f=Path(rec["path"])
    r=read(f,state=rec["state"],expect=rec["sha"])
    source_check(r)
    extras=tuple(c for c in r.names if c not in CH)
    cfg=group_check(r.names,passthrough=extras)
    require(cfg["targets"]==22 and cfg["resolved"]==4 and len(extras)==len(r.names)-22,
            "Historical partition drift")
    with mne.io.read_raw_edf(f,verbose="ERROR") as h:
        x=h.get_data(picks=list(CH),stop=30000)
    require(np.max(abs(x*1e6-r.x[:,:30000]))<1e-6,"Ordered source differs")
    return r,x


def confirm(rec,x,diag,previous,expected=None):
    f=Path(rec["path"])
    report=[];decoded=[];steps=[]
    for j,g in enumerate(PHASES):
        fm,fs,fc=paths(f,g,rec["state"])
        d=diagnostic(fm,f.stem,g)
        dd=np.max(abs(d-diag[j]),axis=(1,2))
        require(dd[0]==dd[3]==dd[4]==0 and dd[1]<1e-8 and dd[2]<1e-4,
                f"Diagnostic disagreement {rec['id']} {g}: {dd}")
        s,c=[read(p,state=rec["state"],component=True,compare=expected is None) for p in (fs,fc)]
        if expected is not None:
            e=expected[g]
            require(e["meta_sha"]==sha(fm) and e["spec_sha"]==s.sha and e["coh_sha"]==c.sha,
                    "Component file drift")
        errc=float(abs(c.x-previous[j]*1e6).max()/max(c.step))
        errs=float(abs(s.x-(x-previous[j])*1e6).max()/max(s.step))
        require(max(errc,errs)<=.501,"Native reconstruction outside quantization cell "+
                f"{rec['id']} {g}: {errc},{errs}")
        decoded.append(c.x);steps.append(max(c.step))
        report.append(dict(id=rec["id"],state=rec["state"],phase=g,fold=rec["fold"],
             original_s_lsb_error=errs,original_c_lsb_error=errc,score_error=dd[1],max_h_error=dd[2],
             channels=len(c.picks),targets=22,planned=40,executed=40,unstable=int((d[0]==2).sum()),
             meta_sha=sha(fm),spec_sha=s.sha,coh_sha=c.sha))
    issues=explain_quantization(previous*1e6,np.stack(decoded),diag,steps)
    return report,[dict(id=rec["id"],state=rec["state"],fold=rec["fold"],**q) for q in issues]


def work(job):
    rec,expected=job
    r,x=source(rec)
    _,base,y,diag,retries,prior=next(generate(x))
    reports,issues=confirm(rec,x,diag,prior,expected)
    _,mask=assess(base,y,diag,retries,FS)
    return reports,issues,len(retries),int(mask.sum())


def run(args):
    ensure_cpu()
    rows,_=checked_files(args)
    p=args.out/"private"
    audit=json.loads((args.out/"archive.json").read_text())
    require(audit["files"]["archive"]==sha(p/"archive.csv"),"Changed archive")
    keys=pd.read_csv(p/"archive.csv")
    idx={key:sub.set_index("phase")[["spec_sha","coh_sha","meta_sha"]].to_dict("index")
         for key,sub in keys.groupby("id")}
    jobs=[(r,idx[r["id"]]) for r in rows.to_dict("records")]
    log=[];flat=[];retries=0;neutral=0
    t=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(a,b,k,n) in enumerate(pool.map(work,jobs,chunksize=2)):
            log.extend(a);flat.extend(b);retries+=k;neutral+=n
            if i==0 or (i+1)%50==0:
                print("VERIFIED",i+1,len(flat),round(monotonic()-t,1),flush=True)
    df=pd.DataFrame(log);q=pd.DataFrame(flat)
    require(len(df)==1064*4 and len(q)==len(pd.read_csv(p/"flat.csv").query("phase!='g3.1'")),
            "Incomplete paired audit")
    df.to_csv(p/"replay.csv",index=False)
    q.to_csv(p/"flat_classified.csv",index=False)
    receipt=dict(n=len(df),status_matched=len(df)*220,groups=int(df.executed.sum()),
                 s_error=float(df.original_s_lsb_error.max()),c_error=float(df.original_c_lsb_error.max()),
                 phase_flat=q.reason.value_counts().to_dict(),actual_zero=neutral,retried=retries,
                 h_error=float(df.max_h_error.max()),history=sha(p/"archive.csv"),
                 audit=sha(p/"replay.csv"),flat=sha(p/"flat_classified.csv"))
    as_json(args.out/"replay.json",receipt)
    print(receipt)


if __name__=="__main__":
    run(parser().parse_args())
